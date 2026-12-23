"""Multi-level LOD generation, watertight simplification, Pareto front extraction, and metrics."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import fast_simplification
import manifold3d as m3d
import numpy as np
from scipy.spatial import cKDTree

from .io_utils import compute_face_normals_and_areas
from .raster_carve import CarvedVolume, render_6view_silhouettes
from .reconstruct import ReconstructedMesh, generate_arch_hierarchy, merge_coplanar_faces


@dataclass
class LODMetrics:
    n_verts: int
    n_faces: int
    compression_ratio: float
    is_watertight: bool
    is_manifold: bool
    chamfer_pct: float  # Symmetric Chamfer distance (% of bbox diagonal)
    hausdorff95_pct: float  # 95th-percentile bidirectional Hausdorff (% of diag)
    hausdorff99_pct: float  # 99th-percentile bidirectional Hausdorff (% of diag)
    silhouette_iou: float  # Mean 6-view orthographic silhouette IoU [0, 1]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LODCandidate:
    name: str
    vertices_canon: np.ndarray
    faces: np.ndarray
    metrics: LODMetrics
    method: str


def check_topology(faces: np.ndarray) -> tuple[bool, bool]:
    """Exact edge-incidence check for 2-manifoldness and watertightness in O(F)."""
    if len(faces) == 0:
        return False, False
    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    edges = np.vstack([e0, e1, e2])
    edges_sorted = np.sort(edges, axis=1)
    # Encode undirected edge as single int64 key
    max_v = int(edges_sorted.max()) + 1
    keys = edges_sorted[:, 0].astype(np.int64) * max_v + edges_sorted[:, 1].astype(np.int64)
    _, counts = np.unique(keys, return_counts=True)
    is_manifold = bool(np.all(counts <= 2))
    is_watertight = bool(np.all(counts == 2))
    return is_watertight, is_manifold


def _sample_points_for_eval(
    verts: np.ndarray, faces: np.ndarray, n_samples: int = 25_000
) -> np.ndarray:
    """Fast area-weighted point sampling for O(1)-vs-polycount geometric error evaluation."""
    if len(faces) == 0:
        return np.zeros((1, 3), dtype=np.float64)
    _, areas = compute_face_normals_and_areas(verts, faces)
    total = float(areas.sum())
    if total <= 1e-12:
        return verts[: min(len(verts), n_samples)].copy()
    rng = np.random.default_rng(7)
    tri_idx = rng.choice(len(faces), size=n_samples, replace=True, p=areas / total)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    tv = verts[faces[tri_idx]]
    return (
        (1.0 - r1)[:, None] * tv[:, 0]
        + (r1 * (1.0 - r2))[:, None] * tv[:, 1]
        + (r1 * r2)[:, None] * tv[:, 2]
    )


class ReferenceEvaluator:
    """Precomputes O(1) spatial & 6-view visual reference once per input mesh."""

    def __init__(
        self,
        src_verts_canon: np.ndarray,
        src_faces: np.ndarray,
        vol: CarvedVolume | None = None,
        n_eval_samples: int = 20_000,
        sil_res: int = 192,
    ) -> None:
        self.src_n_faces = int(len(src_faces))
        self.bmin = src_verts_canon.min(axis=0)
        self.bmax = src_verts_canon.max(axis=0)
        self.diag = float(max(np.linalg.norm(self.bmax - self.bmin), 1e-6))
        self.sil_res = sil_res

        # Subsample face pool for O(1) sampling speed on 1M+ triangle meshes (random avoids aliasing)
        if len(src_faces) > 200_000:
            rng = np.random.default_rng(42)
            s_faces = src_faces[rng.integers(0, len(src_faces), size=160_000)]
        else:
            s_faces = src_faces
        self.src_pts = _sample_points_for_eval(src_verts_canon, s_faces, n_samples=n_eval_samples)
        self.src_tree = cKDTree(self.src_pts)

        # Reuse CarvedVolume's exact orthographic silhouettes when available!
        # Saves 6 full rasterizations of 1M+ triangles (~3.5 seconds on 1.4M tris!)
        if vol is not None:
            self.vol_origin = vol.origin
            self.vol_vs = vol.voxel_size
            self.vol_shape = vol.occupancy.shape
            self.src_silhouettes = vol.silhouettes
        else:
            self.vol_origin = None
            self.vol_vs = 0.0
            self.vol_shape = (0, 0, 0)
            self.src_silhouettes = render_6view_silhouettes(
                src_verts_canon, src_faces, self.bmin, self.bmax, resolution=sil_res
            )

    def _render_candidate_silhouettes(
        self, verts_canon: np.ndarray, faces: np.ndarray
    ) -> dict[str, np.ndarray]:
        if self.vol_origin is not None:
            from .raster_carve import _rasterize_ortho_pair

            nx, ny, nz = self.vol_shape
            v32 = np.ascontiguousarray(verts_canon, dtype=np.float32)
            o = self.vol_origin
            vs = self.vol_vs
            _, _, sx = _rasterize_ortho_pair(
                v32, faces, 1, 2, 0, o[1], o[2], vs, ny, nz, silhouette_only=True
            )
            _, _, sy = _rasterize_ortho_pair(
                v32, faces, 0, 2, 1, o[0], o[2], vs, nx, nz, silhouette_only=True
            )
            _, _, sz = _rasterize_ortho_pair(
                v32, faces, 0, 1, 2, o[0], o[1], vs, nx, ny, silhouette_only=True
            )
            return {"+X": sx, "-X": sx, "+Y": sy, "-Y": sy, "+Z": sz, "-Z": sz}
        return render_6view_silhouettes(
            verts_canon, faces, self.bmin, self.bmax, resolution=self.sil_res
        )

    def evaluate(self, verts_canon: np.ndarray, faces: np.ndarray) -> LODMetrics:
        watertight, manifold = check_topology(faces)
        dst_pts = _sample_points_for_eval(verts_canon, faces, n_samples=len(self.src_pts))
        dst_tree = cKDTree(dst_pts)

        d_src_to_dst, _ = dst_tree.query(self.src_pts, workers=-1)
        d_dst_to_src, _ = self.src_tree.query(dst_pts, workers=-1)

        chamfer = 0.5 * (float(d_src_to_dst.mean()) + float(d_dst_to_src.mean()))
        h95 = max(
            float(np.percentile(d_src_to_dst, 95)),
            float(np.percentile(d_dst_to_src, 95)),
        )
        h99 = max(
            float(np.percentile(d_src_to_dst, 99)),
            float(np.percentile(d_dst_to_src, 99)),
        )

        # 6-view silhouette IoU
        dst_sils = self._render_candidate_silhouettes(verts_canon, faces)
        ious: list[float] = []
        for k, ref_s in self.src_silhouettes.items():
            cand_s = dst_sils[k]
            inter = int(np.count_nonzero(ref_s & cand_s))
            union = int(np.count_nonzero(ref_s | cand_s))
            ious.append(inter / union if union > 0 else 1.0)

        return LODMetrics(
            n_verts=int(len(verts_canon)),
            n_faces=int(len(faces)),
            compression_ratio=self.src_n_faces / max(1, len(faces)),
            is_watertight=watertight,
            is_manifold=manifold,
            chamfer_pct=100.0 * chamfer / self.diag,
            hausdorff95_pct=100.0 * h95 / self.diag,
            hausdorff99_pct=100.0 * h99 / self.diag,
            silhouette_iou=float(np.mean(ious)),
        )


def _simplify_manifold_to_target(
    man: m3d.Manifold, target_tris: int, allow_qem_fallback: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Binary-search Manifold3D's plane-preserving watertight simplification tolerance."""
    cur_tris = man.num_tri()
    if cur_tris <= target_tris:
        m = man.to_mesh()
        return (
            np.asarray(m.vert_properties[:, :3], dtype=np.float64),
            np.asarray(m.tri_verts, dtype=np.int64),
        )

    # Logarithmic search over tolerance gives far better control near small architectural tolerances
    lo, hi = np.log(1e-4), np.log(0.25)
    best_m = man
    best_diff = abs(cur_tris - target_tris)

    for _ in range(12):
        mid = 0.5 * (lo + hi)
        cand = man.simplify(float(np.exp(mid)))
        nt = cand.num_tri()
        if nt < 16:
            hi = mid
            continue
        diff = abs(nt - target_tris)
        if diff < best_diff or (nt <= target_tris and best_m.num_tri() > target_tris):
            best_m = cand
            best_diff = diff
        if nt > target_tris:
            lo = mid
        else:
            hi = mid

    mesh = best_m.to_mesh()
    v = np.asarray(mesh.vert_properties[:, :3], dtype=np.float64)
    f = np.asarray(mesh.tri_verts, dtype=np.int64)

    if allow_qem_fallback and len(f) > int(target_tris * 1.25) and target_tris >= 24:
        qv, qf = _simplify_qem(v, f, target_tris)
        if len(qf) >= 12:
            return qv, qf
    return v, f


def _simplify_qem(
    verts: np.ndarray, faces: np.ndarray, target_tris: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fast C++ Quadric Error Metrics simplification via fast_simplification."""
    cur = len(faces)
    if cur <= target_tris or target_tris < 12:
        return verts, faces
    ratio = float(np.clip(1.0 - (target_tris / float(cur)), 0.01, 0.995))
    out_v, out_f = fast_simplification.simplify(
        verts.astype(np.float32),
        faces.astype(np.int32),
        target_reduction=ratio,
        agg=7,
    )
    # Remove any degenerate zero-area faces
    if len(out_f) > 0:
        _, areas = compute_face_normals_and_areas(out_v.astype(np.float64), out_f)
        good = areas > 1e-10
        out_f = out_f[good]
    return out_v.astype(np.float64), out_f.astype(np.int64)


def generate_lod_pyramid_from_manifolds(
    snapshots: list[tuple[m3d.Manifold, str]],
    evaluator: ReferenceEvaluator,
    targets: list[int],
) -> list[LODCandidate]:
    """Generate Pareto-optimal multi-level LOD pyramid from SIGGRAPH-2022 Manifold snapshots
    using exact Watertight Link-Condition QEM Edge-Collapse (SIGGRAPH 2022 Sec. 3.3 & 4)."""
    from .qem_watertight import watertight_qem_sequence
    from .reconstruct import _manifold_to_clean_mesh

    targets_sorted = sorted({max(24, int(t)) for t in targets}, reverse=True)
    pool: list[tuple[np.ndarray, np.ndarray, str]] = []

    # Start from the fully carved watertight mesh M_c -> coplanar merge -> exact watertight QEM sequence!
    final_man, final_tag = snapshots[-1]
    vf, ff, final_clean = _manifold_to_clean_mesh(final_man, min_island_ratio=0.002, coplanar_merge=True)
    pool.append((vf, ff, final_tag))

    min_t = max(20, min(targets_sorted) - 10)
    # Run exact plane-locking watertight QEM edge-collapse (keeps every wall strictly planar!)
    qem_seq = watertight_qem_sequence(vf, ff, min_faces=min_t, snapshot_targets=targets_sorted)
    for qv, qf in qem_seq:
        mv, mf = merge_coplanar_faces(qv, qf, angle_tol_deg=1.5, plane_tol=8e-4)
        pool.append((mv, mf, f"{final_tag}+wqem"))

    # Also include earlier carved snapshots (s22_carve*) + their watertight QEM sequences
    for man, tag in snapshots[:-1]:
        if "carve" not in tag:
            continue
        v, f, _ = _manifold_to_clean_mesh(man, min_island_ratio=0.002, coplanar_merge=True)
        pool.append((v, f, tag))
        for qv, qf in watertight_qem_sequence(v, f, min_faces=min_t, snapshot_targets=targets_sorted):
            mv, mf = merge_coplanar_faces(qv, qf, angle_tol_deg=1.5, plane_tol=8e-4)
            pool.append((mv, mf, f"{tag}+wqem"))

    evaluated: list[LODCandidate] = []
    seen_keys: set[tuple[int, int]] = set()
    for v, f, meth in pool:
        if len(f) < 12:
            continue
        key = (len(v), len(f))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        metrics = evaluator.evaluate(v, f)
        evaluated.append(
            LODCandidate(name="", vertices_canon=v, faces=f, metrics=metrics, method=meth)
        )

    # Extract Pareto front
    pareto: list[LODCandidate] = []
    for c in evaluated:
        dominated = False
        for o in evaluated:
            if o is c:
                continue
            o_wt = 1 if o.metrics.is_watertight else 0
            c_wt = 1 if c.metrics.is_watertight else 0
            if (
                o.metrics.n_faces <= c.metrics.n_faces
                and o_wt >= c_wt
                and o.metrics.silhouette_iou >= c.metrics.silhouette_iou - 0.002
                and o.metrics.chamfer_pct <= c.metrics.chamfer_pct + 0.04
                and (
                    o.metrics.n_faces < c.metrics.n_faces
                    or o.metrics.silhouette_iou > c.metrics.silhouette_iou + 0.002
                )
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(c)

    search_set = pareto if len(pareto) >= len(targets_sorted) else evaluated

    selected: list[LODCandidate] = []
    used_ids: set[int] = set()
    for idx, tgt in enumerate(targets_sorted, start=1):
        best_c: LODCandidate | None = None
        best_score = float("inf")
        for c in search_set:
            if id(c) in used_ids:
                continue
            rel_diff = abs(c.metrics.n_faces - tgt) / max(float(tgt), 1.0)
            over_pen = 0.45 * max(0.0, (c.metrics.n_faces - tgt * 1.15) / max(float(tgt), 1.0))
            vis_pen = 2.5 * (1.0 - c.metrics.silhouette_iou)
            geom_pen = 0.90 * c.metrics.chamfer_pct
            wt_pen = 0.0 if c.metrics.is_watertight else 0.50
            score = rel_diff + over_pen + vis_pen + geom_pen + wt_pen
            if score < best_score:
                best_score = score
                best_c = c
        if best_c is not None:
            used_ids.add(id(best_c))
            selected.append(
                LODCandidate(
                    name=f"LOD{idx}",
                    vertices_canon=best_c.vertices_canon,
                    faces=best_c.faces,
                    metrics=best_c.metrics,
                    method=best_c.method,
                )
            )

    selected.sort(key=lambda c: c.metrics.n_faces, reverse=True)
    for i, c in enumerate(selected, start=1):
        c.name = f"LOD{i}"
    return selected


def generate_lod_pyramid(
    src_verts_canon: np.ndarray,
    src_faces: np.ndarray,
    vol: CarvedVolume,
    base: ReconstructedMesh,
    evaluator: ReferenceEvaluator,
    targets: list[int],
    mode: str = "auto",
) -> list[LODCandidate]:
    """Generate a multi-level LOD pyramid + Pareto-optimal selection for requested targets."""
    # Sort targets descending (LOD1 = highest detail -> LODk = lowest detail)
    targets_sorted = sorted({max(24, int(t)) for t in targets}, reverse=True)

    # Build a rich candidate pool combining architectural detail scales + Manifold3D/QEM simplification
    pool: list[tuple[np.ndarray, np.ndarray, str]] = [
        (base.vertices, base.faces, f"{base.method_used}_base")
    ]

    if base.method_used == "arch":
        # Compute normals/areas ONCE on a capped face sample and share across hierarchy!
        if len(src_faces) > 200_000:
            rng = np.random.default_rng(42)
            s_faces = src_faces[rng.integers(0, len(src_faces), size=160_000)]
        else:
            s_faces = src_faces
        n_c, a_c = compute_face_normals_and_areas(src_verts_canon, s_faces)
        cached = (s_faces, n_c, a_c)

        # Generate true SIGGRAPH-2022 progressive architectural hierarchy:
        # Visual Hull + top-K plane-snapped cavity carvings + watertight coplanar merge!
        arch_cands = generate_arch_hierarchy(
            src_verts_canon, src_faces, vol, cached_normals_areas=cached
        )
        for av, af, aman, aname in arch_cands:
            pool.append((av, af, aname))
            for t in targets_sorted:
                if len(af) > int(t * 1.15) and aman is not None:
                    sv, sf = _simplify_manifold_to_target(aman, t)
                    sv, sf = merge_coplanar_faces(sv, sf)
                    pool.append((sv, sf, f"{aname}+msimp"))
    else:
        # Hybrid mode: prioritize watertight Manifold3D + coplanar merge first!
        # Coplanar merge collapses flat architectural walls down to 2 tris so the full
        # budget preserves curved domes, towers, and spires cleanly!
        for t in targets_sorted:
            if base.manifold is not None and base.manifold.num_tri() > t:
                # Try strict watertight Manifold simplification + coplanar merge
                # Request slightly more pre-merge tris since coplanar merge trims flat walls further!
                for pre_scale in (1.0, 1.45):
                    sv, sf = _simplify_manifold_to_target(
                        base.manifold, int(t * pre_scale), allow_qem_fallback=False
                    )
                    mv, mf = merge_coplanar_faces(sv, sf, angle_tol_deg=1.8, plane_tol=1.2e-3)
                    pool.append((mv, mf, "hybrid+msimp"))
            if len(base.faces) > t:
                qv, qf = _simplify_qem(base.vertices, base.faces, t)
                qv, qf = merge_coplanar_faces(qv, qf, angle_tol_deg=1.8, plane_tol=1.2e-3)
                pool.append((qv, qf, "hybrid+qem"))

    # Deduplicate candidates with identical face counts (keeping first or evaluating all unique)
    evaluated: list[LODCandidate] = []
    seen_keys: set[tuple[int, int]] = set()
    for v, f, meth in pool:
        if len(f) < 12:
            continue
        key = (len(v), len(f))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        metrics = evaluator.evaluate(v, f)
        evaluated.append(
            LODCandidate(
                name="",
                vertices_canon=v,
                faces=f,
                metrics=metrics,
                method=meth,
            )
        )

    # Extract Pareto-optimal candidates (prefer watertight, high IoU, low Chamfer, low faces)
    pareto: list[LODCandidate] = []
    for c in evaluated:
        dominated = False
        for o in evaluated:
            if o is c:
                continue
            # o dominates c if o has <= faces, >= watertight, >= IoU-0.002, <= chamfer+0.05
            o_wt = 1 if o.metrics.is_watertight else 0
            c_wt = 1 if c.metrics.is_watertight else 0
            if (
                o.metrics.n_faces <= c.metrics.n_faces
                and o_wt >= c_wt
                and o.metrics.silhouette_iou >= c.metrics.silhouette_iou - 0.002
                and o.metrics.chamfer_pct <= c.metrics.chamfer_pct + 0.05
                and (
                    o.metrics.n_faces < c.metrics.n_faces
                    or o.metrics.silhouette_iou > c.metrics.silhouette_iou + 0.002
                )
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(c)

    search_set = pareto if len(pareto) >= len(targets_sorted) else evaluated

    # Pick the best candidate for each requested target budget (strictly monotone decreasing)
    selected: list[LODCandidate] = []
    used_ids: set[int] = set()
    for idx, tgt in enumerate(targets_sorted, start=1):
        best_c: LODCandidate | None = None
        best_score = float("inf")
        for c in search_set:
            if id(c) in used_ids:
                continue
            # Score balances proximity to target budget + visual IoU + 3D Chamfer (cavity fidelity) + watertightness
            rel_diff = abs(c.metrics.n_faces - tgt) / max(float(tgt), 1.0)
            over_pen = 0.45 * max(0.0, (c.metrics.n_faces - tgt * 1.15) / max(float(tgt), 1.0))
            vis_pen = 2.5 * (1.0 - c.metrics.silhouette_iou)
            geom_pen = 0.90 * c.metrics.chamfer_pct
            wt_pen = 0.0 if c.metrics.is_watertight else 0.45
            score = rel_diff + over_pen + vis_pen + geom_pen + wt_pen
            if score < best_score:
                best_score = score
                best_c = c

        if best_c is not None:
            used_ids.add(id(best_c))
            selected.append(
                LODCandidate(
                    name=f"LOD{idx}",
                    vertices_canon=best_c.vertices_canon,
                    faces=best_c.faces,
                    metrics=best_c.metrics,
                    method=best_c.method,
                )
            )

    # Sort final selected LODs by face count descending and re-label LOD1..LODk
    selected.sort(key=lambda c: c.metrics.n_faces, reverse=True)
    for i, c in enumerate(selected, start=1):
        c.name = f"LOD{i}"
    return selected
