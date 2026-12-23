r"""Dual-path watertight building reconstruction:
  - Arch mode (True SIGGRAPH 2022 upgraded with Manifold3D + O(N) Depth Carving):
      Stage 1: Exact 3-view (X, Y, Z) silhouette extraction (0/90/45 deg regularized +
               exact architectural plane-snapped) -> Manifold3D 3-way Boolean Intersection
               (Visual Hull with razor-sharp walls, exact 45 deg chamfers, ZERO slab seams!).
      Stage 2: Excess 3D cavity extraction (VisualHull \ DepthCarvedVolume) -> morphological
               noise removal -> exact plane-snapped 3D carving primitives -> Manifold3D
               Boolean Subtraction (carves terraces, overhangs, under-canopies, alcoves).
      Stage 3: Watertight Coplanar Region Merging + mapbox_earcut minimal triangulation
               (collapses every flat facade/roof to the theoretical minimum triangle count
               with ZERO T-junctions and ZERO spiky artifacts).
  - Hybrid mode (SIGGRAPH 2023 inspired, auto-dispatched for domed/sloped landmarks):
      Depth-carved SDF + Marching Cubes + O(1)-proxy tangent-plane surface flowing.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import cv2
import manifold3d as m3d
import mapbox_earcut as earcut
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from .io_utils import compute_face_normals_and_areas
from .raster_carve import CarvedVolume


@dataclass
class ReconstructedMesh:
    vertices: np.ndarray  # (V, 3) float64 in canonical space
    faces: np.ndarray  # (F, 3) int64
    manifold: m3d.Manifold | None
    method_used: str  # "arch" or "hybrid"
    n_tiers: int = 0  # number of carved cavities (arch) or 0 (hybrid)


# ---------------------------------------------------------------------------
# Stage 3: Watertight Coplanar Face Merging + Minimal Earcut Re-triangulation
# ---------------------------------------------------------------------------

def merge_coplanar_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    angle_tol_deg: float = 1.5,
    plane_tol: float = 5e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge coplanar adjacent faces into minimal clean triangulations without T-junctions.

    Preserves 100% watertight 2-manifoldness:
      - Only removes a boundary vertex of a coplanar region if that vertex is strictly
        collinear AND belongs to NO other non-coplanar boundary corner (i.e., it is shared
        by at most 2 distinct coplanar regions!).
    """
    if len(faces) < 4:
        return verts, faces

    normals, areas = compute_face_normals_and_areas(verts, faces)
    valid_f = areas > 1e-11
    if not np.all(valid_f):
        faces = faces[valid_f]
        normals = normals[valid_f]
        areas = areas[valid_f]
    if len(faces) < 4:
        return verts, faces

    n_f = len(faces)
    cos_tol = float(np.cos(np.deg2rad(angle_tol_deg)))

    # Build directed half-edge -> face map for adjacency
    edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi in range(n_f):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_to_faces[key].append(fi)

    adj: list[list[int]] = [[] for _ in range(n_f)]
    for flist in edge_to_faces.values():
        if len(flist) == 2:
            f0, f1 = flist
            adj[f0].append(f1)
            adj[f1].append(f0)

    # Region growing of coplanar connected components
    region_id = np.full(n_f, -1, dtype=np.int32)
    regions: list[list[int]] = []
    region_normals: list[np.ndarray] = []

    # Seed largest faces first for rock-solid plane normals
    seed_order = np.argsort(areas)[::-1]
    for seed in seed_order:
        s = int(seed)
        if region_id[s] != -1:
            continue
        rid = len(regions)
        n_ref = normals[s]
        p_ref = verts[faces[s, 0]]
        d_ref = float(np.dot(n_ref, p_ref))

        stack = [s]
        region_id[s] = rid
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb in adj[u]:
                if region_id[nb] != -1:
                    continue
                if float(np.dot(normals[nb], n_ref)) < cos_tol:
                    continue
                # Check all 3 vertices of nb lie on the seed plane
                pts = verts[faces[nb]]
                if float(np.max(np.abs(pts @ n_ref - d_ref))) <= plane_tol:
                    region_id[nb] = rid
                    stack.append(nb)

        # Area-weighted average normal of the region
        w_n = np.sum(normals[comp] * areas[comp, None], axis=0)
        wn_len = float(np.linalg.norm(w_n))
        region_normals.append(w_n / wn_len if wn_len > 1e-12 else n_ref)
        regions.append(comp)

    # Track how many distinct planar regions touch each vertex:
    # A vertex touching >= 3 regions is a true 3D corner and MUST be kept to avoid T-junctions!
    vert_regions: list[set[int]] = [set() for _ in range(len(verts))]
    for rid, comp in enumerate(regions):
        for fi in comp:
            vert_regions[int(faces[fi, 0])].add(rid)
            vert_regions[int(faces[fi, 1])].add(rid)
            vert_regions[int(faces[fi, 2])].add(rid)
    corner_verts = {vi for vi, rs in enumerate(vert_regions) if len(rs) >= 3}

    new_faces: list[tuple[int, int, int]] = []

    for rid, comp in enumerate(regions):
        if len(comp) == 1:
            f = faces[comp[0]]
            new_faces.append((int(f[0]), int(f[1]), int(f[2])))
            continue

        # Collect directed boundary half-edges of this region (cancel internal opposite pairs)
        he_set: set[tuple[int, int]] = set()
        for fi in comp:
            a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                if (v, u) in he_set:
                    he_set.remove((v, u))
                else:
                    he_set.add((u, v))

        if not he_set:
            continue

        # Build outgoing adjacency to trace closed boundary loops
        out_map: dict[int, list[int]] = defaultdict(list)
        for u, v in he_set:
            out_map[u].append(v)

        # If any vertex has multiple outgoing boundary edges (pinched bow-tie), keep original faces
        if any(len(vs) != 1 for vs in out_map.values()):
            for fi in comp:
                f = faces[fi]
                new_faces.append((int(f[0]), int(f[1]), int(f[2])))
            continue

        # Trace simple loops
        visited_e: set[tuple[int, int]] = set()
        loops: list[list[int]] = []
        for u0, v0 in list(he_set):
            if (u0, v0) in visited_e:
                continue
            loop: list[int] = [u0]
            curr, nxt = u0, v0
            ok = True
            while True:
                visited_e.add((curr, nxt))
                if nxt == u0:
                    break
                if len(loop) > len(he_set) + 2:
                    ok = False
                    break
                loop.append(nxt)
                curr = nxt
                nxt = out_map[curr][0]
            if ok and len(loop) >= 3:
                loops.append(loop)

        if not loops:
            for fi in comp:
                f = faces[fi]
                new_faces.append((int(f[0]), int(f[1]), int(f[2])))
            continue

        # Build orthonormal 2D basis (u_ax, v_ax) on this plane with u_ax x v_ax = n_reg
        n_reg = region_normals[rid]
        ref = np.array([1.0, 0.0, 0.0]) if abs(n_reg[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(n_reg, ref)
        u_ax /= float(np.linalg.norm(u_ax))
        v_ax = np.cross(n_reg, u_ax)

        # Simplify strictly collinear non-corner vertices along each loop
        simp_loops: list[tuple[list[int], np.ndarray, float]] = []
        for loop in loops:
            pts3 = verts[loop]
            pts2 = np.column_stack([pts3 @ u_ax, pts3 @ v_ax])
            m = len(loop)
            kept_idx: list[int] = []
            for i in range(m):
                vi = loop[i]
                if vi in corner_verts:
                    kept_idx.append(i)
                    continue
                p_prev = pts2[(i - 1) % m]
                p_curr = pts2[i]
                p_next = pts2[(i + 1) % m]
                d1 = p_curr - p_prev
                d2 = p_next - p_curr
                l1 = float(np.hypot(d1[0], d1[1]))
                l2 = float(np.hypot(d2[0], d2[1]))
                if l1 < 1e-10 or l2 < 1e-10:
                    continue
                cross = abs(d1[0] * d2[1] - d1[1] * d2[0]) / (l1 * l2)
                dot = (d1[0] * d2[0] + d1[1] * d2[1]) / (l1 * l2)
                if cross > 0.005 or dot < 0.0:
                    kept_idx.append(i)
            if len(kept_idx) < 3:
                kept_idx = list(range(m))
            k_loop = [loop[i] for i in kept_idx]
            k_pts2 = pts2[kept_idx]
            area2 = _signed_area_2d(k_pts2)
            simp_loops.append((k_loop, k_pts2, area2))

        # Separate outer loops (area > 0) and hole loops (area < 0)
        outers = [lp for lp in simp_loops if lp[2] > 0]
        holes = [lp for lp in simp_loops if lp[2] < 0]

        if len(outers) != 1:
            # Rare multi-outer disconnected planar region: fall back safely to original faces
            for fi in comp:
                f = faces[fi]
                new_faces.append((int(f[0]), int(f[1]), int(f[2])))
            continue

        # Triangulate outer + holes with C++ mapbox_earcut
        all_loops = [outers[0]] + holes
        ring_vids: list[int] = []
        ring_coords: list[np.ndarray] = []
        ring_ends: list[int] = []
        for k_loop, k_pts2, _ in all_loops:
            ring_vids.extend(k_loop)
            ring_coords.append(k_pts2)
            ring_ends.append(len(ring_vids))

        coords_2d = np.vstack(ring_coords).astype(np.float64)
        ends_u32 = np.asarray(ring_ends, dtype=np.uint32)
        try:
            tri_idx = earcut.triangulate_float64(coords_2d, ends_u32)
            if len(tri_idx) >= 3 and len(tri_idx) % 3 == 0:
                tris = tri_idx.reshape(-1, 3)
                for t in tris:
                    v0, v1, v2 = ring_vids[int(t[0])], ring_vids[int(t[1])], ring_vids[int(t[2])]
                    if v0 != v1 and v1 != v2 and v2 != v0:
                        new_faces.append((v0, v1, v2))
            else:
                for fi in comp:
                    f = faces[fi]
                    new_faces.append((int(f[0]), int(f[1]), int(f[2])))
        except Exception:
            for fi in comp:
                f = faces[fi]
                new_faces.append((int(f[0]), int(f[1]), int(f[2])))

    if not new_faces:
        return verts, faces

    f_arr = np.asarray(new_faces, dtype=np.int64)
    # Compact unused vertices
    used_v, inv = np.unique(f_arr, return_inverse=True)
    out_v = verts[used_v]
    out_f = inv.reshape(-1, 3).astype(np.int64)
    return out_v, out_f


# ---------------------------------------------------------------------------
# Helpers: 1D Architectural Plane Discovery & 0/45/90 Polygon Regularization
# ---------------------------------------------------------------------------

def _signed_area_2d(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _find_dominant_1d_planes(
    coords: np.ndarray,
    weights: np.ndarray,
    c_min: float,
    c_max: float,
    min_gap: float,
    min_rel_weight: float = 0.004,
) -> np.ndarray:
    """Cluster area-weighted 1D plane coordinates (exact architectural X, Y, Z planes)."""
    if coords.size == 0 or c_max - c_min < 1e-6:
        return np.array([], dtype=np.float64)

    n_bins = max(64, int(np.ceil((c_max - c_min) / max(min_gap * 0.25, 1e-4))))
    n_bins = min(n_bins, 2048)
    hist, edges = np.histogram(coords, bins=n_bins, range=(c_min, c_max), weights=weights)
    total = float(hist.sum())
    if total <= 1e-12:
        return np.array([], dtype=np.float64)

    centers = 0.5 * (edges[:-1] + edges[1:])
    strong = np.flatnonzero(hist >= total * min_rel_weight)
    if strong.size == 0:
        return np.array([], dtype=np.float64)

    order = strong[np.argsort(hist[strong])[::-1]]
    peaks: list[float] = []
    for idx in order:
        c = float(centers[idx])
        if all(abs(c - p) >= min_gap for p in peaks):
            near = np.abs(coords - c) <= 0.5 * min_gap
            if np.any(near):
                w_near = weights[near]
                c_ref = float(np.sum(coords[near] * w_near) / (np.sum(w_near) + 1e-12))
                peaks.append(c_ref)
            else:
                peaks.append(c)

    return np.sort(np.asarray(peaks, dtype=np.float64))


def _extract_arch_planes(
    verts_canon: np.ndarray,
    faces: np.ndarray,
    min_gap: float,
    cached_normals_areas: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact dominant X, Y, Z architectural plane coordinates from the source mesh."""
    if cached_normals_areas is not None:
        sample_faces, normals, areas = cached_normals_areas
    else:
        if len(faces) > 200_000:
            rng = np.random.default_rng(42)
            sample_faces = faces[rng.integers(0, len(faces), size=160_000)]
        else:
            sample_faces = faces
        normals, areas = compute_face_normals_and_areas(verts_canon, sample_faces)

    vmin = verts_canon.min(axis=0)
    vmax = verts_canon.max(axis=0)

    planes: list[np.ndarray] = []
    for axis in (0, 1, 2):
        mask = np.abs(normals[:, axis]) > 0.94
        if np.any(mask):
            p = _find_dominant_1d_planes(
                verts_canon[sample_faces[mask], axis].mean(axis=1),
                areas[mask],
                float(vmin[axis]),
                float(vmax[axis]),
                min_gap=min_gap,
                min_rel_weight=0.005,
            )
            p = np.unique(np.concatenate([p, [vmin[axis], vmax[axis]]]))
        else:
            p = np.array([vmin[axis], vmax[axis]], dtype=np.float64)
        planes.append(p)

    return planes[0], planes[1], planes[2]


def _regularize_polygon_0_45_90(
    pts: np.ndarray,
    u_planes: np.ndarray,
    v_planes: np.ndarray,
    snap_tol: float,
    min_edge_len: float,
    allow_45: bool = True,
) -> np.ndarray:
    """Regularize a 2D architectural silhouette polygon with crisp 0/90 (and optional 45 deg) edges.

    Crucially avoids staircasing/breaking 45-degree chamfers while locking axis-aligned
    edges strictly onto the exact architectural planes of the input mesh.
    """
    if len(pts) < 3:
        return pts

    # Step 1: Classify every edge as H (0 deg), V (90 deg), D45 (+-45 deg), or free
    # and fit clean supporting lines, then intersect adjacent lines!
    # Line-intersection regularization eliminates corner spikes & micro-jogs completely!
    tol_hv = np.deg2rad(11.0)
    tol_45 = np.deg2rad(10.0)

    # First collapse tiny micro-edges (< min_edge_len)
    work = pts.astype(np.float64).copy()
    cleaned: list[np.ndarray] = []
    for p in work:
        if not cleaned or np.hypot(*(p - cleaned[-1])) >= min_edge_len:
            cleaned.append(p)
    if len(cleaned) >= 2 and np.hypot(*(cleaned[0] - cleaned[-1])) < min_edge_len:
        cleaned.pop()
    if len(cleaned) < 3:
        return pts
    work = np.asarray(cleaned, dtype=np.float64)

    # Build supporting line (nx, ny, d) for each edge with nx*x + ny*y = d
    n = len(work)
    lines: list[tuple[float, float, float, str]] = []
    for i in range(n):
        p0 = work[i]
        p1 = work[(i + 1) % n]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        elen = float(np.hypot(dx, dy))
        if elen < 1e-9:
            continue
        ang = float(np.arctan2(dy, dx))
        # Normalize angle to [0, pi)
        ang_mod = ang % np.pi
        mid = 0.5 * (p0 + p1)

        if ang_mod < tol_hv or (np.pi - ang_mod) < tol_hv:
            # Horizontal edge (constant v = y)
            v_val = float(mid[1])
            if v_planes.size > 0:
                di = np.abs(v_planes - v_val)
                bi = int(np.argmin(di))
                if di[bi] <= snap_tol:
                    v_val = float(v_planes[bi])
            lines.append((0.0, 1.0, v_val, "H"))
        elif abs(ang_mod - 0.5 * np.pi) < tol_hv:
            # Vertical edge (constant u = x)
            u_val = float(mid[0])
            if u_planes.size > 0:
                di = np.abs(u_planes - u_val)
                bi = int(np.argmin(di))
                if di[bi] <= snap_tol:
                    u_val = float(u_planes[bi])
            lines.append((1.0, 0.0, u_val, "V"))
        elif allow_45 and abs(ang_mod - 0.25 * np.pi) < tol_45:
            # +45 deg edge: normal (-s, s) where s = 1/sqrt(2)
            s = 0.7071067811865475
            d_val = float(-s * mid[0] + s * mid[1])
            lines.append((-s, s, d_val, "D+"))
        elif allow_45 and abs(ang_mod - 0.75 * np.pi) < tol_45:
            # -45 deg edge: normal (s, s)
            s = 0.7071067811865475
            d_val = float(s * mid[0] + s * mid[1])
            lines.append((s, s, d_val, "D-"))
        else:
            nx = -dy / elen
            ny = dx / elen
            d_val = float(nx * mid[0] + ny * mid[1])
            lines.append((nx, ny, d_val, "F"))

    if len(lines) < 3:
        return work

    # Merge consecutive parallel/coincident lines (same orientation & close offset)
    merged: list[tuple[float, float, float, str]] = []
    for ln in lines:
        if merged:
            prev = merged[-1]
            dot = abs(prev[0] * ln[0] + prev[1] * ln[1])
            if dot > 0.995:
                # Same line direction: check signed offset alignment
                sign = 1.0 if (prev[0] * ln[0] + prev[1] * ln[1]) >= 0 else -1.0
                if abs(prev[2] - sign * ln[2]) <= snap_tol * 1.2:
                    # Keep the plane-snapped offset (average if both free)
                    merged[-1] = (prev[0], prev[1], 0.5 * (prev[2] + sign * ln[2]), prev[3])
                    continue
        merged.append(ln)
    if len(merged) >= 2:
        prev, ln = merged[-1], merged[0]
        dot = abs(prev[0] * ln[0] + prev[1] * ln[1])
        if dot > 0.995:
            sign = 1.0 if (prev[0] * ln[0] + prev[1] * ln[1]) >= 0 else -1.0
            if abs(prev[2] - sign * ln[2]) <= snap_tol * 1.2:
                merged[0] = (ln[0], ln[1], 0.5 * (ln[2] + sign * prev[2]), ln[3])
                merged.pop()

    if len(merged) < 3:
        return work

    # Intersect each consecutive pair of lines to produce exact crisp corners!
    corners: list[np.ndarray] = []
    m = len(merged)
    for i in range(m):
        a1, b1, c1, _ = merged[(i - 1) % m]
        a2, b2, c2, _ = merged[i]
        det = a1 * b2 - a2 * b1
        if abs(det) < 0.08:
            # Nearly parallel consecutive edges (step-jog) -> fall back safely
            return work
        x = (c1 * b2 - c2 * b1) / det
        y = (a1 * c2 - a2 * c1) / det
        corners.append(np.array([x, y], dtype=np.float64))

    out = np.asarray(corners, dtype=np.float64)
    # Sanity check: reject degenerate explosion (if any corner shot outside expanded bbox)
    bmin = work.min(axis=0) - snap_tol * 4.0
    bmax = work.max(axis=0) + snap_tol * 4.0
    if np.any(out < bmin) or np.any(out > bmax):
        return work

    # Collapse any tiny post-intersection edge
    final: list[np.ndarray] = []
    for p in out:
        if not final or np.hypot(*(p - final[-1])) >= min_edge_len * 0.5:
            final.append(p)
    if len(final) >= 2 and np.hypot(*(final[0] - final[-1])) < min_edge_len * 0.5:
        final.pop()
    return np.asarray(final, dtype=np.float64) if len(final) >= 3 else work


def _mask_to_clean_contours(
    mask_hw: np.ndarray,
    u_origin: float,
    v_origin: float,
    pixel_size: float,
    u_planes: np.ndarray,
    v_planes: np.ndarray,
    eps_world: float,
    snap_tol: float,
    min_area: float,
    allow_45: bool = True,
) -> list[np.ndarray]:
    """Extract clean regularized CCW outer & CW hole contours from a (H=v, W=u) binary mask."""
    img = (mask_hw.astype(np.uint8)) * 255
    # Mild morphological close removes 1-px noise spikes on silhouettes
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, k3)

    contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return []

    hier = hierarchy[0]
    eps_px = max(0.9, eps_world / pixel_size)
    out: list[np.ndarray] = []

    for idx, cnt in enumerate(contours):
        if len(cnt) < 3:
            continue
        is_hole = hier[idx][3] != -1
        approx = cv2.approxPolyDP(cnt, epsilon=eps_px, closed=True)
        if len(approx) < 3:
            continue

        pts = approx[:, 0, :].astype(np.float64)
        world = np.empty_like(pts)
        world[:, 0] = u_origin + (pts[:, 0] + 0.5) * pixel_size
        world[:, 1] = v_origin + (pts[:, 1] + 0.5) * pixel_size

        world = _regularize_polygon_0_45_90(
            world,
            u_planes=u_planes,
            v_planes=v_planes,
            snap_tol=snap_tol,
            min_edge_len=eps_world * 0.8,
            allow_45=allow_45,
        )
        if len(world) < 3:
            continue

        area = _signed_area_2d(world)
        if abs(area) < min_area:
            continue

        if (not is_hole and area < 0) or (is_hole and area > 0):
            world = world[::-1].copy()
        out.append(world)

    return out


# ---------------------------------------------------------------------------
# Stage 1 + Stage 2: Exact Visual Hull Intersection + Clean Cavity Carving
# ---------------------------------------------------------------------------

def _extrude_silhouette_along_axis(
    contours_uv: list[np.ndarray],
    axis: int,
    lo: float,
    hi: float,
) -> m3d.Manifold | None:
    """Extrude a 2D CrossSection along canonical X (0), Y (1), or Z (2) spanning [lo, hi].

    Matches raster_carve axis conventions:
      - axis=2 (Z): u=X, v=Y, extrude along +Z
      - axis=1 (Y): u=X, v=Z, extrude along +Y
      - axis=0 (X): u=Y, v=Z, extrude along +X
    """
    if not contours_uv or hi <= lo + 1e-6:
        return None
    try:
        cs = m3d.CrossSection(contours_uv)
        if cs.is_empty():
            return None
        depth = float(hi - lo)
        m = cs.extrude(depth)
    except Exception:
        return None

    if axis == 2:
        # (u=X, v=Y, w=Z) -> translate Z by lo
        return m.translate((0.0, 0.0, lo))
    elif axis == 1:
        # Local (u=X, v=Z, w=extrusion in [0, depth]) -> World (X=u, Y=w+lo, Z=v)
        # Note: det([[1,0,0],[0,0,1],[0,1,0]]) = -1, so reflect w -> (depth - w) to keep det = +1!
        mat = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, hi],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        return m.transform(mat)
    else:
        # Local (u=Y, v=Z, w=extrusion in [0, depth]) -> World (X=w+lo, Y=u, Z=v)
        # det([[0,0,1],[1,0,0],[0,1,0]]) = +1!
        mat = np.array(
            [
                [0.0, 0.0, 1.0, lo],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        return m.transform(mat)


def _build_visual_hull_and_cavities(
    verts_canon: np.ndarray,
    faces: np.ndarray,
    vol: CarvedVolume,
    detail_scale: float = 1.0,
    cached_normals_areas: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[m3d.Manifold | None, list[tuple[float, m3d.Manifold]]]:
    """Build Stage 1 Visual Hull (3-way Boolean Intersection) and Stage 2 Cavity Primitives.

    Returns:
      visual_hull: Clean watertight Manifold3D Visual Hull
      cavities: List of (volume_score, carving_manifold) sorted largest-first so callers
                can progressively carve top-K cavities for multi-level LODs!
    """
    vs = vol.voxel_size
    vmin = verts_canon.min(axis=0)
    vmax = verts_canon.max(axis=0)
    pad = 0.08  # generous extrusion margin

    x_planes, y_planes, z_planes = _extract_arch_planes(
        verts_canon,
        faces,
        min_gap=max(vs * 1.5, 0.010 * detail_scale),
        cached_normals_areas=cached_normals_areas,
    )

    eps_world = max(vs * 1.5, 0.010 * detail_scale)
    snap_tol = max(vs * 2.2, 0.016 * detail_scale)
    min_area = (max(vs * 3.0, 0.018 * detail_scale)) ** 2

    # Clean orthographic silhouettes from the carved volume (already sealed & ground-closed!)
    occ = vol.occupancy
    # Z-view (XY footprint): occ.any(axis=2) has shape (nx, ny) -> transpose to (H=ny, W=nx)
    sil_z = occ.any(axis=2).T
    # Y-view (XZ profile): occ.any(axis=1) has shape (nx, nz) -> transpose to (H=nz, W=nx)
    sil_y = occ.any(axis=1).T
    # X-view (YZ profile): occ.any(axis=0) has shape (ny, nz) -> transpose to (H=nz, W=ny)
    sil_x = occ.any(axis=0).T

    # Top view allows 45-degree chamfers; side elevations are strictly 0/90 (or mild sloped)
    cnt_z = _mask_to_clean_contours(
        sil_z, vol.origin[0], vol.origin[1], vs, x_planes, y_planes, eps_world, snap_tol, min_area, allow_45=True
    )
    cnt_y = _mask_to_clean_contours(
        sil_y, vol.origin[0], vol.origin[2], vs, x_planes, z_planes, eps_world, snap_tol, min_area, allow_45=False
    )
    cnt_x = _mask_to_clean_contours(
        sil_x, vol.origin[1], vol.origin[2], vs, y_planes, z_planes, eps_world, snap_tol, min_area, allow_45=False
    )

    ext_list: list[m3d.Manifold] = []
    mz = _extrude_silhouette_along_axis(cnt_z, 2, float(vmin[2]) - pad, float(vmax[2]) + pad)
    my = _extrude_silhouette_along_axis(cnt_y, 1, float(vmin[1]) - pad, float(vmax[1]) + pad)
    mx = _extrude_silhouette_along_axis(cnt_x, 0, float(vmin[0]) - pad, float(vmax[0]) + pad)
    for m in (mz, my, mx):
        if m is not None and not m.is_empty():
            ext_list.append(m)

    if not ext_list:
        return None, []

    visual_hull = (
        ext_list[0]
        if len(ext_list) == 1
        else m3d.Manifold.batch_boolean(ext_list, m3d.OpType.Intersect)
    )
    if visual_hull.is_empty():
        return None, []

    # ---- Stage 2: Extract Clean Macro 3D Negative Cavities (VisualHull \ CarvedVolume) ----
    # In voxel space, the Visual Hull occupancy is simply the 3-way broadcast intersection of
    # the 3 axis projections: sil_z_xy & sil_y_xz & sil_x_yz!
    vh_occ = (
        occ.any(axis=2)[:, :, None]
        & occ.any(axis=1)[:, None, :]
        & occ.any(axis=0)[None, :, :]
    )
    excess = vh_occ & (~occ)

    # Morphological opening (radius=2 voxels) completely eliminates thin surface/chamfer jitter
    # while keeping genuine architectural cavities (terraces, under-canopies, recessed wings)!
    open_r = 2 if detail_scale <= 1.3 else 3
    struct = ndimage.generate_binary_structure(3, 1)
    struct = ndimage.iterate_structure(struct, open_r)
    excess_clean = ndimage.binary_opening(excess, structure=struct)

    # Restore cavity thickness cleanly back to original boundary (dilate intersected with excess)
    excess_clean = ndimage.binary_dilation(excess_clean, structure=struct) & excess

    labeled, n_comp = ndimage.label(excess_clean)
    if n_comp == 0:
        return visual_hull, []

    total_occ_vox = max(1, int(occ.sum()))
    min_cavity_vox = max(40, int(total_occ_vox * (0.0025 * detail_scale)))

    # Measure sizes and bounding boxes of all candidate cavities
    slices = ndimage.find_objects(labeled)
    cavities: list[tuple[float, m3d.Manifold]] = []
    ox, oy, oz = vol.origin
    nx_g, ny_g, nz_g = occ.shape

    def _snap_val(val: float, planes: np.ndarray, tol: float) -> float:
        if planes.size == 0:
            return val
        di = np.abs(planes - val)
        bi = int(np.argmin(di))
        return float(planes[bi]) if di[bi] <= tol else val

    for cid in range(1, n_comp + 1):
        sl = slices[cid - 1]
        if sl is None:
            continue
        sub = labeled[sl] == cid
        vox_cnt = int(sub.sum())
        if vox_cnt < min_cavity_vox:
            continue

        sx, sy, sz = sl
        bx0, bx1 = sx.start, sx.stop
        by0, by1 = sy.start, sy.stop
        bz0, bz1 = sz.start, sz.stop

        # World bbox of this cavity
        x0 = ox + bx0 * vs
        x1 = ox + bx1 * vs
        y0 = oy + by0 * vs
        y1 = oy + by1 * vs
        z0 = oz + bz0 * vs
        z1 = oz + bz1 * vs

        # Snap cavity bounds strictly onto the building's real architectural planes!
        x0 = _snap_val(x0, x_planes, snap_tol * 1.25)
        x1 = _snap_val(x1, x_planes, snap_tol * 1.25)
        y0 = _snap_val(y0, y_planes, snap_tol * 1.25)
        y1 = _snap_val(y1, y_planes, snap_tol * 1.25)
        z0 = _snap_val(z0, z_planes, snap_tol * 1.25)
        z1 = _snap_val(z1, z_planes, snap_tol * 1.25)

        if x1 - x0 < vs * 2.0 or y1 - y0 < vs * 2.0 or z1 - z0 < vs * 2.0:
            continue

        # Expand outward slightly on faces touching the building's exterior boundary so
        # Boolean subtraction cuts cleanly through the outer skin with zero paper-thin walls!
        ext_pad = 0.02
        if x0 <= vmin[0] + snap_tol:
            x0 -= ext_pad
        if x1 >= vmax[0] - snap_tol:
            x1 += ext_pad
        if y0 <= vmin[1] + snap_tol:
            y0 -= ext_pad
        if y1 >= vmax[1] - snap_tol:
            y1 += ext_pad
        if z0 <= vmin[2] + snap_tol:
            z0 -= ext_pad
        if z1 >= vmax[2] - snap_tol:
            z1 += ext_pad

        # Check how well a single axis-aligned box approximates this cavity
        box_vox = sub.size
        box_fill = vox_cnt / max(1, box_vox)

        prim: m3d.Manifold | None = None
        if box_fill >= 0.72:
            # Clean exact architectural carving box!
            prim = m3d.Manifold.cube((x1 - x0, y1 - y0, z1 - z0), center=False).translate(
                (x0, y0, z0)
            )
        else:
            # Non-rectangular cavity (e.g. L-shaped courtyard or stepped side recess):
            # Pick the best extrusion axis (highest extruded fill ratio!) and fit a clean 2D prism.
            fill_z = vox_cnt / max(1, int(sub.any(axis=2).sum()) * sub.shape[2])
            fill_y = vox_cnt / max(1, int(sub.any(axis=1).sum()) * sub.shape[1])
            fill_x = vox_cnt / max(1, int(sub.any(axis=0).sum()) * sub.shape[0])

            best_ax = int(np.argmax([fill_x, fill_y, fill_z]))
            cav_eps = max(vs * 1.6, 0.012 * detail_scale)
            cav_min_a = (vs * 2.5) ** 2

            if best_ax == 2:
                # Pad 1 voxel around mask so cv2.findContours closes cleanly
                m2d = np.pad(sub.any(axis=2).T, 1, mode="constant", constant_values=False)
                cnts = _mask_to_clean_contours(
                    m2d,
                    ox + (bx0 - 1) * vs,
                    oy + (by0 - 1) * vs,
                    vs,
                    x_planes,
                    y_planes,
                    cav_eps,
                    snap_tol * 1.2,
                    cav_min_a,
                    allow_45=True,
                )
                # Expand outer contour by ext_pad where touching exterior? Keep exact & clean
                prim = _extrude_silhouette_along_axis(cnts, 2, z0, z1)
            elif best_ax == 1:
                m2d = np.pad(sub.any(axis=1).T, 1, mode="constant", constant_values=False)
                cnts = _mask_to_clean_contours(
                    m2d,
                    ox + (bx0 - 1) * vs,
                    oz + (bz0 - 1) * vs,
                    vs,
                    x_planes,
                    z_planes,
                    cav_eps,
                    snap_tol * 1.2,
                    cav_min_a,
                    allow_45=False,
                )
                prim = _extrude_silhouette_along_axis(cnts, 1, y0, y1)
            else:
                m2d = np.pad(sub.any(axis=0).T, 1, mode="constant", constant_values=False)
                cnts = _mask_to_clean_contours(
                    m2d,
                    oy + (by0 - 1) * vs,
                    oz + (bz0 - 1) * vs,
                    vs,
                    y_planes,
                    z_planes,
                    cav_eps,
                    snap_tol * 1.2,
                    cav_min_a,
                    allow_45=False,
                )
                prim = _extrude_silhouette_along_axis(cnts, 0, x0, x1)

            if prim is None or prim.is_empty():
                prim = m3d.Manifold.cube((x1 - x0, y1 - y0, z1 - z0), center=False).translate(
                    (x0, y0, z0)
                )

        if prim is not None and not prim.is_empty():
            cavities.append((float(vox_cnt) / float(total_occ_vox), prim))

    cavities.sort(key=lambda pair: pair[0], reverse=True)
    return visual_hull, cavities


def _manifold_to_clean_mesh(
    man: m3d.Manifold,
    min_island_ratio: float = 0.004,
    coplanar_merge: bool = True,
) -> tuple[np.ndarray, np.ndarray, m3d.Manifold]:
    """Filter tiny disconnected islands, simplify tiny slivers, and merge coplanar faces."""
    man = man.simplify(2e-4)
    parts = man.decompose()
    if len(parts) > 1:
        vols = [float(p.volume()) for p in parts]
        total_v = sum(vols) + 1e-12
        kept = [p for p, v in zip(parts, vols) if v / total_v >= min_island_ratio]
        if not kept:
            kept = [parts[int(np.argmax(vols))]]
        man = kept[0] if len(kept) == 1 else m3d.Manifold.batch_boolean(kept, m3d.OpType.Add)

    mesh = man.to_mesh()
    out_v = np.asarray(mesh.vert_properties[:, :3], dtype=np.float64)
    out_f = np.asarray(mesh.tri_verts, dtype=np.int64)
    if coplanar_merge and len(out_f) >= 4:
        out_v, out_f = merge_coplanar_faces(out_v, out_f, angle_tol_deg=1.5, plane_tol=6e-4)
    return out_v, out_f, man


def generate_arch_hierarchy(
    verts_canon: np.ndarray,
    faces: np.ndarray,
    vol: CarvedVolume,
    cached_normals_areas: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, m3d.Manifold, str]]:
    """Generate a clean progressive architectural hierarchy:
      - Full Visual Hull minus all cavities (crisp high-detail LOD)
      - Visual Hull minus top-K cavities (progressive structural abstraction)
      - Pure Visual Hull at multiple silhouette detail scales (ultra-low-poly HLOD)
    """
    results: list[tuple[np.ndarray, np.ndarray, m3d.Manifold, str]] = []

    for scale_idx, d_scale in enumerate((1.0, 1.8, 3.0)):
        vh, cavities = _build_visual_hull_and_cavities(
            verts_canon,
            faces,
            vol,
            detail_scale=d_scale,
            cached_normals_areas=cached_normals_areas,
        )
        if vh is None or vh.is_empty():
            continue

        # Pure Visual Hull (0 carvings) -> cleanest possible silhouette envelope
        v0, f0, m0 = _manifold_to_clean_mesh(vh, min_island_ratio=0.005 * d_scale)
        results.append((v0, f0, m0, f"vh_s{d_scale:.1f}"))

        # Progressive carving sequence: subtract top-1, top-2, ..., all cavities!
        if cavities:
            # Choose representative carving counts to avoid redundant booleans
            n_c = len(cavities)
            if scale_idx == 0:
                k_list = sorted({1, min(2, n_c), min(4, n_c), n_c})
            else:
                k_list = sorted({1, min(2, n_c), n_c})

            cur_m = vh
            prev_k = 0
            for k in k_list:
                batch = [c[1] for c in cavities[prev_k:k]]
                if not batch:
                    continue
                try:
                    cur_m = m3d.Manifold.batch_boolean([cur_m] + batch, m3d.OpType.Subtract)
                except Exception:
                    break
                prev_k = k
                if cur_m.is_empty():
                    break
                vk, fk, mk = _manifold_to_clean_mesh(cur_m, min_island_ratio=0.004 * d_scale)
                results.append((vk, fk, mk, f"vh_s{d_scale:.1f}_c{k}"))

    return results


def reconstruct_architectural(
    verts_canon: np.ndarray,
    faces: np.ndarray,
    vol: CarvedVolume,
    detail_scale: float = 1.0,
    cached_normals_areas: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> ReconstructedMesh:
    """Reconstruct crisp architectural mesh via Stage 1 Visual Hull + Stage 2 Cavity Carving + Stage 3 Coplanar Merge."""
    vh, cavities = _build_visual_hull_and_cavities(
        verts_canon,
        faces,
        vol,
        detail_scale=detail_scale,
        cached_normals_areas=cached_normals_areas,
    )
    if vh is None or vh.is_empty():
        return reconstruct_hybrid_sdf(verts_canon, faces, vol)

    carved = vh
    n_used = 0
    if cavities:
        try:
            cand = m3d.Manifold.batch_boolean(
                [vh] + [c[1] for c in cavities], m3d.OpType.Subtract
            )
            if not cand.is_empty():
                carved = cand
                n_used = len(cavities)
        except Exception:
            pass

    out_v, out_f, clean_m = _manifold_to_clean_mesh(
        carved, min_island_ratio=0.004 * detail_scale, coplanar_merge=True
    )
    return ReconstructedMesh(
        vertices=out_v,
        faces=out_f,
        manifold=clean_m,
        method_used="arch",
        n_tiers=n_used,
    )


# ---------------------------------------------------------------------------
# Path B: Feature-Preserving Hybrid SDF + Surface Flowing (General / Sloped)
# ---------------------------------------------------------------------------

def _sample_surface_points_normals(
    verts: np.ndarray, faces: np.ndarray, n_samples: int = 45_000
) -> tuple[np.ndarray, np.ndarray]:
    """O(N) area-weighted stratified surface sampling (makes flowing O(1) vs polycount!)."""
    if len(faces) > 200_000:
        rng0 = np.random.default_rng(42)
        faces = faces[rng0.integers(0, len(faces), size=160_000)]

    normals, areas = compute_face_normals_and_areas(verts, faces)
    total = float(areas.sum())
    if total <= 1e-12:
        return verts[:n_samples].copy(), np.tile([0.0, 0.0, 1.0], (min(len(verts), n_samples), 1))

    rng = np.random.default_rng(123)
    probs = areas / total
    tri_idx = rng.choice(len(faces), size=n_samples, replace=True, p=probs)

    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    t_v = verts[faces[tri_idx]]
    pts = w0[:, None] * t_v[:, 0] + w1[:, None] * t_v[:, 1] + w2[:, None] * t_v[:, 2]
    nrm = normals[tri_idx]
    return pts, nrm


def reconstruct_hybrid_sdf(
    verts_canon: np.ndarray,
    faces: np.ndarray,
    vol: CarvedVolume,
    flow_iters: int = 4,
) -> ReconstructedMesh:
    """Watertight SDF isosurface + planar-snapped surface flowing for sloped/curved buildings.

    Key upgrade over plain Marching Cubes + QEM:
      - Vertices near flat architectural walls/roofs are snapped strictly onto the input's
        exact X/Y/Z architectural planes (zero voxel ripple on flat walls!).
      - Vertices on curved/sloped surfaces (domes, cones, arches, pitched roofs) flow
        smoothly onto local tangent planes.
      - Consequently, Manifold3D's plane-preserving watertight simplification collapses
        flat walls to 2 triangles immediately while dedicating the full triangle budget
        to preserving domes, towers, spires, and curved roofs — 100% watertight!
    """
    occ = vol.occupancy
    dist_out = ndimage.distance_transform_edt(~occ).astype(np.float32)
    dist_in = ndimage.distance_transform_edt(occ).astype(np.float32)
    sdf = dist_out - dist_in
    # Lighter smoothing preserves sharp spire tips & box corners
    sdf = ndimage.gaussian_filter(sdf, sigma=0.55)

    mc_v, mc_f, _, _ = measure.marching_cubes(sdf, level=0.0, spacing=(vol.voxel_size,) * 3)
    mc_v = mc_v.astype(np.float64) + vol.origin[None, :] + 0.5 * vol.voxel_size
    mc_f = mc_f.astype(np.int64)

    v0 = mc_v[mc_f[:, 0]]
    v1 = mc_v[mc_f[:, 1]]
    v2 = mc_v[mc_f[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
    if signed_vol < 0:
        mc_f = mc_f[:, [0, 2, 1]]

    # Extract exact architectural X/Y/Z planes for crisp flat walls on mixed buildings
    x_planes, y_planes, z_planes = _extract_arch_planes(
        verts_canon, faces, min_gap=max(vol.voxel_size * 1.5, 0.01)
    )
    snap_tol = vol.voxel_size * 1.6

    if flow_iters > 0:
        src_pts, src_nrm = _sample_surface_points_normals(verts_canon, faces, n_samples=50_000)
        tree = cKDTree(src_pts)
        max_step = vol.voxel_size * 1.5

        for it in range(flow_iters):
            dists, nn = tree.query(mc_v, workers=-1)
            p_near = src_pts[nn]
            n_near = src_nrm[nn]
            delta = p_near - mc_v
            proj_dist = np.einsum("ij,ij->i", delta, n_near)

            # On curved/sloped surfaces, blend tangent-plane + direct surface pull;
            # on flat axis-aligned faces, pull strongly onto the plane!
            abs_n = np.abs(n_near)
            is_flat = (abs_n[:, 0] > 0.96) | (abs_n[:, 1] > 0.96) | (abs_n[:, 2] > 0.96)
            tan_w = np.where(is_flat, 0.85, 0.60)[:, None]
            step = tan_w * (proj_dist[:, None] * n_near) + (1.0 - tan_w) * delta
            step_len = np.linalg.norm(step, axis=1, keepdims=True)
            clip = np.minimum(1.0, max_step / np.maximum(step_len, 1e-12))
            weight = 0.80 if it < flow_iters - 1 else 0.65
            mc_v = mc_v + weight * step * clip

        # Final exact planar snap for vertices lying on flat architectural walls/roofs/floors
        # (Use k=5 nearest source normals to ensure sharp corners snap along ALL incident flat axes!)
        _, nn_k = tree.query(mc_v, k=5, workers=-1)
        n_k = np.abs(src_nrm[nn_k])  # (V, 5, 3)
        for ax, planes in ((0, x_planes), (1, y_planes), (2, z_planes)):
            if planes.size == 0:
                continue
            # Vertex touches a flat plane along `ax` if >= 2 of its 5 nearest surface samples have |n_ax| > 0.96
            on_ax_plane = np.sum(n_k[:, :, ax] > 0.96, axis=1) >= 2
            if not np.any(on_ax_plane):
                continue
            vals = mc_v[on_ax_plane, ax]
            d_mat = np.abs(vals[:, None] - planes[None, :])
            best_i = np.argmin(d_mat, axis=1)
            best_d = d_mat[np.arange(len(vals)), best_i]
            hit = best_d <= snap_tol
            idx_v = np.flatnonzero(on_ax_plane)[hit]
            mc_v[idx_v, ax] = planes[best_i[hit]]

    # Wrap in Manifold3D -> gentle plane-preserving simplification immediately collapses
    # flat walls to minimal quads while keeping curved domes/spires crisp & 100% watertight!
    man: m3d.Manifold | None = None
    try:
        mesh_in = m3d.Mesh(
            vert_properties=mc_v.astype(np.float32),
            tri_verts=mc_f.astype(np.uint32),
        )
        mesh_in.merge()
        cand = m3d.Manifold(mesh_in)
        if not cand.is_empty() and cand.num_tri() > 0:
            # First collapse flat-wall triangulation with tight tolerance (keeps curves high-res!)
            man = cand.simplify(vol.voxel_size * 0.45)
            out_m = man.to_mesh()
            mc_v = np.asarray(out_m.vert_properties[:, :3], dtype=np.float64)
            mc_f = np.asarray(out_m.tri_verts, dtype=np.int64)
            mc_v, mc_f = merge_coplanar_faces(mc_v, mc_f, angle_tol_deg=1.5, plane_tol=8e-4)
    except Exception:
        man = None

    return ReconstructedMesh(
        vertices=mc_v,
        faces=mc_f,
        manifold=man,
        method_used="hybrid",
        n_tiers=0,
    )


def reconstruct_base_mesh(
    verts_canon: np.ndarray,
    faces: np.ndarray,
    vol: CarvedVolume,
    planar_area_ratio: float,
    sloped_area_ratio: float = 0.0,
    mode: str = "auto",
) -> ReconstructedMesh:
    """Dispatch optimal reconstruction path based on geometry or explicit user mode."""
    m = mode.lower()
    if m == "auto":
        m = "arch" if (planar_area_ratio >= 0.78 and sloped_area_ratio < 0.10) else "hybrid"
    if m == "arch":
        return reconstruct_architectural(verts_canon, faces, vol, detail_scale=1.0)
    elif m in ("hybrid", "general", "sdf"):
        return reconstruct_hybrid_sdf(verts_canon, faces, vol)
    else:
        raise ValueError(f"Unknown reconstruction mode: {mode}")
