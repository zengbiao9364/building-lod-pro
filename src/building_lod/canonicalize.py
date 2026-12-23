"""Canonical frame alignment: auto up-axis detection, dominant facade azimuth OBB, and geometry classification."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .io_utils import compute_face_normals_and_areas


@dataclass
class CanonicalTransform:
    """Maps original world coordinates <-> canonical Z-up normalized frame.

    In canonical frame:
      - Z is ALWAYS the vertical up-axis, starting at z = 0.0
      - X and Y are aligned with the building's dominant horizontal wall orientations
      - Center in XY is (0, 0)
      - Scale factor maps max bounding-box extent to 1.0
    """

    orig_up_axis: int  # 1 (Y-up) or 2 (Z-up)
    yaw_rad: float  # rotation around Z in canonical space
    center_xy: np.ndarray  # (2,) in rotated Z-up frame
    min_z: float
    scale: float
    extents_canon: np.ndarray  # (3,) normalized extents in canonical frame (max=1.0)
    planar_area_ratio: float  # fraction of area aligned with canonical X/Y/Z
    sloped_area_ratio: float  # fraction of area on sloped/curved surfaces

    def to_canonical(self, verts: np.ndarray) -> np.ndarray:
        v = _to_z_up(verts, self.orig_up_axis)
        v = _rotate_z(v, self.yaw_rad)
        out = np.empty_like(v, dtype=np.float64)
        out[:, 0] = (v[:, 0] - self.center_xy[0]) / self.scale
        out[:, 1] = (v[:, 1] - self.center_xy[1]) / self.scale
        out[:, 2] = (v[:, 2] - self.min_z) / self.scale
        return out

    def from_canonical(self, verts: np.ndarray) -> np.ndarray:
        v = np.empty_like(verts, dtype=np.float64)
        v[:, 0] = verts[:, 0] * self.scale + self.center_xy[0]
        v[:, 1] = verts[:, 1] * self.scale + self.center_xy[1]
        v[:, 2] = verts[:, 2] * self.scale + self.min_z
        v = _rotate_z(v, -self.yaw_rad)
        return _from_z_up(v, self.orig_up_axis)


def _to_z_up(verts: np.ndarray, orig_up_axis: int) -> np.ndarray:
    """Convert Y-up (right-handed: X right, Y up, Z front) -> Z-up (X right, Y=-Z, Z=Y)."""
    if orig_up_axis == 2:
        return verts.astype(np.float64, copy=True)
    out = np.empty_like(verts, dtype=np.float64)
    out[:, 0] = verts[:, 0]
    out[:, 1] = -verts[:, 2]
    out[:, 2] = verts[:, 1]
    return out


def _from_z_up(verts: np.ndarray, orig_up_axis: int) -> np.ndarray:
    """Exact inverse of _to_z_up."""
    if orig_up_axis == 2:
        return verts.astype(np.float64, copy=True)
    out = np.empty_like(verts, dtype=np.float64)
    out[:, 0] = verts[:, 0]
    out[:, 1] = verts[:, 2]
    out[:, 2] = -verts[:, 1]
    return out


def _rotate_z(verts: np.ndarray, angle_rad: float) -> np.ndarray:
    if abs(angle_rad) < 1e-9:
        return verts
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    out = verts.copy()
    out[:, 0] = c * verts[:, 0] - s * verts[:, 1]
    out[:, 1] = s * verts[:, 0] + c * verts[:, 1]
    return out


def detect_up_axis(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
    areas: np.ndarray | None = None,
) -> int:
    """Detect Y-up (1) vs Z-up (2) based on horizontal roof/floor area and vertical footprint."""
    if normals is None or areas is None:
        normals, areas = compute_face_normals_and_areas(verts, faces)
    total_area = float(areas.sum()) + 1e-12

    # Score based on upward-facing (+axis) area (roofs/floors usually have strong +up normals)
    y_pos = float(areas[normals[:, 1] > 0.92].sum()) / total_area
    z_pos = float(areas[normals[:, 2] > 0.92].sum()) / total_area
    y_both = float(areas[np.abs(normals[:, 1]) > 0.92].sum()) / total_area
    z_both = float(areas[np.abs(normals[:, 2]) > 0.92].sum()) / total_area

    # In Y-up buildings (Maya/OBJ/UE exports), Y has strong horizontal area and min(Y) is near 0
    y_min = abs(float(verts[:, 1].min()))
    z_min = abs(float(verts[:, 2].min()))
    ext = verts.max(axis=0) - verts.min(axis=0) + 1e-9
    y_base_bonus = 0.08 if (y_min / ext[1] < 0.08 and z_min / ext[2] > 0.2) else 0.0
    z_base_bonus = 0.08 if (z_min / ext[2] < 0.08 and y_min / ext[1] > 0.2) else 0.0

    score_y = y_pos * 1.2 + y_both * 0.5 + y_base_bonus
    score_z = z_pos * 1.2 + z_both * 0.5 + z_base_bonus
    return 1 if score_y >= score_z else 2


def compute_canonical_transform(
    verts: np.ndarray,
    faces: np.ndarray,
    up_axis: str = "auto",
    align_yaw: bool = True,
) -> tuple[np.ndarray, CanonicalTransform]:
    """Compute canonical Z-up normalized coordinates and building geometry metrics."""
    # For ultra-high-poly meshes (> 250K faces), compute orientation histograms on a
    # deterministic random subsample (avoids periodic aliasing on subdivided/instanced meshes!).
    if len(faces) > 250_000:
        rng = np.random.default_rng(42)
        sample_faces = faces[rng.integers(0, len(faces), size=180_000)]
    else:
        sample_faces = faces

    if up_axis == "auto":
        n_raw, a_raw = compute_face_normals_and_areas(verts, sample_faces)
        orig_up = detect_up_axis(verts, sample_faces, normals=n_raw, areas=a_raw)
    elif up_axis.lower() == "y":
        orig_up = 1
        n_raw, a_raw = None, None
    elif up_axis.lower() == "z":
        orig_up = 2
        n_raw, a_raw = None, None
    else:
        raise ValueError(f"Invalid up_axis: {up_axis}")

    v_zup = _to_z_up(verts, orig_up)
    if n_raw is not None and a_raw is not None:
        normals = _to_z_up(n_raw, orig_up)
        areas = a_raw
    else:
        normals, areas = compute_face_normals_and_areas(v_zup, sample_faces)
    total_area = float(areas.sum()) + 1e-12

    # Dominant horizontal wall orientation via area-weighted azimuth histogram mod 90 deg
    yaw_rad = 0.0
    if align_yaw:
        vert_mask = np.abs(normals[:, 2]) < 0.25  # vertical-ish walls
        if np.any(vert_mask):
            vn = normals[vert_mask]
            va = areas[vert_mask]
            angles = np.arctan2(vn[:, 1], vn[:, 0])  # [-pi, pi]
            # Fold modulo pi/2 (90 degrees) since orthogonal facades align at 0/90/180/270
            folded = np.mod(angles, 0.5 * np.pi)
            n_bins = 360  # 0.25-degree resolution
            hist, edges = np.histogram(folded, bins=n_bins, range=(0.0, 0.5 * np.pi), weights=va)
            # Smooth histogram slightly (circular kernel) to avoid binning jitter
            kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
            padded = np.concatenate([hist[-2:], hist, hist[:2]])
            smooth = np.convolve(padded, kernel, mode="valid")
            best_bin = int(np.argmax(smooth))
            dom_angle = 0.5 * (edges[best_bin] + edges[best_bin + 1])
            # Rotate by -dom_angle so dominant wall normal aligns with X/Y axes
            if abs(dom_angle) > np.deg2rad(1.0) and abs(dom_angle - 0.5 * np.pi) > np.deg2rad(1.0):
                yaw_rad = -float(dom_angle)

    v_rot = _rotate_z(v_zup, yaw_rad)
    n_rot = _rotate_z(normals, yaw_rad)

    vmin = v_rot.min(axis=0)
    vmax = v_rot.max(axis=0)
    ext = vmax - vmin
    scale = float(max(ext.max(), 1e-6))
    center_xy = 0.5 * (vmin[:2] + vmax[:2])
    min_z = float(vmin[2])

    # Classify surface alignment in canonical frame
    ax = np.abs(n_rot[:, 0]) > 0.96
    ay = np.abs(n_rot[:, 1]) > 0.96
    az = np.abs(n_rot[:, 2]) > 0.96
    planar_mask = ax | ay | az
    sloped_mask = (~planar_mask) & (np.abs(n_rot[:, 2]) >= 0.12)

    planar_ratio = float(areas[planar_mask].sum()) / total_area
    sloped_ratio = float(areas[sloped_mask].sum()) / total_area

    tf = CanonicalTransform(
        orig_up_axis=orig_up,
        yaw_rad=yaw_rad,
        center_xy=center_xy,
        min_z=min_z,
        scale=scale,
        extents_canon=ext / scale,
        planar_area_ratio=planar_ratio,
        sloped_area_ratio=sloped_ratio,
    )
    v_canon = tf.to_canonical(verts)
    return v_canon, tf
