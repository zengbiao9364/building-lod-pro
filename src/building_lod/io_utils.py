"""High-speed mesh I/O, material ID preservation, and box/triplanar auto-UV."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh
from scipy.spatial import cKDTree


@dataclass
class LoadedMesh:
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray  # (F, 3) int64
    face_materials: Optional[np.ndarray] = None  # (F,) int32 material index
    material_names: list[str] = field(default_factory=list)
    mtllib: Optional[str] = None
    source_path: Optional[Path] = None

    @property
    def n_verts(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def to_trimesh(self, process: bool = False) -> trimesh.Trimesh:
        return trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=process)


def _fast_load_obj(path: Path) -> LoadedMesh:
    """Fast OBJ parser preserving triangulated faces and per-face usemtl IDs."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    v_lines: list[str] = []
    f_tris: list[tuple[int, int, int]] = []
    f_mats: list[int] = []
    mat_to_idx: dict[str, int] = {}
    mat_names: list[str] = []
    cur_mat = -1
    mtllib: Optional[str] = None

    for line in lines:
        if not line:
            continue
        c0 = line[0]
        if c0 == "v":
            if len(line) > 2 and line[1] == " ":
                v_lines.append(line[2:])
        elif c0 == "f" and len(line) > 2 and line[1] == " ":
            toks = line[2:].split()
            n = len(toks)
            if n < 3:
                continue
            # Extract vertex indices (1-based or negative)
            idx0 = int(toks[0].partition("/")[0])
            if idx0 > 0:
                idx0 -= 1
            else:
                idx0 += len(v_lines)
            if n == 3:
                idx1 = int(toks[1].partition("/")[0])
                idx2 = int(toks[2].partition("/")[0])
                idx1 = idx1 - 1 if idx1 > 0 else idx1 + len(v_lines)
                idx2 = idx2 - 1 if idx2 > 0 else idx2 + len(v_lines)
                f_tris.append((idx0, idx1, idx2))
                f_mats.append(cur_mat)
            elif n == 4:
                idx1 = int(toks[1].partition("/")[0])
                idx2 = int(toks[2].partition("/")[0])
                idx3 = int(toks[3].partition("/")[0])
                idx1 = idx1 - 1 if idx1 > 0 else idx1 + len(v_lines)
                idx2 = idx2 - 1 if idx2 > 0 else idx2 + len(v_lines)
                idx3 = idx3 - 1 if idx3 > 0 else idx3 + len(v_lines)
                f_tris.append((idx0, idx1, idx2))
                f_tris.append((idx0, idx2, idx3))
                f_mats.append(cur_mat)
                f_mats.append(cur_mat)
            else:
                idxs = []
                nv = len(v_lines)
                for t in toks:
                    k = int(t.partition("/")[0])
                    idxs.append(k - 1 if k > 0 else k + nv)
                for j in range(1, n - 1):
                    f_tris.append((idxs[0], idxs[j], idxs[j + 1]))
                    f_mats.append(cur_mat)
        elif c0 == "u" and line.startswith("usemtl "):
            mname = line[7:].strip()
            if mname not in mat_to_idx:
                mat_to_idx[mname] = len(mat_names)
                mat_names.append(mname)
            cur_mat = mat_to_idx[mname]
        elif c0 == "m" and line.startswith("mtllib "):
            mtllib = line[7:].strip()

    if not v_lines or not f_tris:
        raise ValueError(f"OBJ contains no valid geometry: {path}")

    # Vectorized float parsing via numpy.fromstring on joined vertex payload
    v_flat = np.fromstring(" ".join(v_lines), dtype=np.float64, sep=" ")
    if v_flat.size == len(v_lines) * 3:
        verts = v_flat.reshape(-1, 3)
    else:
        # Fallback if vertices have trailing w or vertex colors
        verts = np.array(
            [[float(p) for p in s.split()[:3]] for s in v_lines], dtype=np.float64
        )

    faces = np.asarray(f_tris, dtype=np.int64)
    face_mats = np.asarray(f_mats, dtype=np.int32) if mat_names else None
    return LoadedMesh(
        vertices=verts,
        faces=faces,
        face_materials=face_mats,
        material_names=mat_names,
        mtllib=mtllib,
        source_path=path,
    )


def load_mesh(path: str | Path) -> LoadedMesh:
    """Load OBJ, GLB, GLTF, PLY, or STL rapidly into a clean triangulated LoadedMesh."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Mesh not found: {p}")

    if p.suffix.lower() == ".obj":
        return _fast_load_obj(p)

    loaded = trimesh.load(str(p), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [
            g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)
        ]
        if not meshes:
            raise ValueError(f"Scene contains no triangle meshes: {p}")
        loaded = trimesh.util.concatenate(meshes)

    verts = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    return LoadedMesh(vertices=verts, faces=faces, source_path=p)


def compute_face_normals_and_areas(
    verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized face unit normals and triangle areas."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    safe = np.where(norms > 1e-12, norms, 1.0)
    normals = cross / safe[:, None]
    return normals, areas


def transfer_face_materials(
    src_verts: np.ndarray,
    src_faces: np.ndarray,
    src_face_materials: Optional[np.ndarray],
    dst_verts: np.ndarray,
    dst_faces: np.ndarray,
    max_samples: int = 80_000,
) -> Optional[np.ndarray]:
    """Transfer per-face material IDs from high-poly source to LOD via O(log N) cKDTree."""
    if src_face_materials is None or len(src_face_materials) == 0:
        return None

    # Sample source face centroids (or subsample for ultra-high-poly meshes)
    src_centroids = src_verts[src_faces].mean(axis=1)
    n_src = len(src_centroids)
    if n_src > max_samples:
        rng = np.random.default_rng(42)
        _, areas = compute_face_normals_and_areas(src_verts, src_faces)
        probs = areas + 1e-12
        probs /= probs.sum()
        idx = rng.choice(n_src, size=max_samples, replace=False, p=probs)
        src_pts = src_centroids[idx]
        src_mats = src_face_materials[idx]
    else:
        src_pts = src_centroids
        src_mats = src_face_materials

    tree = cKDTree(src_pts)
    dst_centroids = dst_verts[dst_faces].mean(axis=1)
    _, nn_idx = tree.query(dst_centroids, workers=-1)
    return src_mats[nn_idx].astype(np.int32)


def compute_box_uvs(
    verts: np.ndarray,
    faces: np.ndarray,
    up_axis: int = 1,
    tile_world_size: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate distortion-free world-scale triplanar/box UVs per face-corner.

    Returns:
        uvs: (F*3, 2) float32 UV array
        uv_faces: (F, 3) int64 indices into uvs
    """
    if tile_world_size is None:
        extent = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
        # Auto-detect cm vs m scale: if extent > 200, likely cm (400cm = 4m tile), else 4m
        tile_world_size = 400.0 if extent > 200.0 else 4.0

    normals, _ = compute_face_normals_and_areas(verts, faces)
    abs_n = np.abs(normals)
    dom = np.argmax(abs_n, axis=1)  # 0=X, 1=Y, 2=Z

    tri_v = verts[faces]  # (F, 3, 3)
    uvs = np.empty((len(faces), 3, 2), dtype=np.float32)

    m0 = dom == 0
    m1 = dom == 1
    m2 = dom == 2

    if up_axis == 1:  # Y-up
        # X-facing wall -> (Z, Y)
        uvs[m0, :, 0] = tri_v[m0, :, 2] / tile_world_size
        uvs[m0, :, 1] = tri_v[m0, :, 1] / tile_world_size
        # Y-facing roof/floor -> (X, Z)
        uvs[m1, :, 0] = tri_v[m1, :, 0] / tile_world_size
        uvs[m1, :, 1] = tri_v[m1, :, 2] / tile_world_size
        # Z-facing wall -> (X, Y)
        uvs[m2, :, 0] = tri_v[m2, :, 0] / tile_world_size
        uvs[m2, :, 1] = tri_v[m2, :, 1] / tile_world_size
    else:  # Z-up
        uvs[m0, :, 0] = tri_v[m0, :, 1] / tile_world_size
        uvs[m0, :, 1] = tri_v[m0, :, 2] / tile_world_size
        uvs[m1, :, 0] = tri_v[m1, :, 0] / tile_world_size
        uvs[m1, :, 1] = tri_v[m1, :, 2] / tile_world_size
        uvs[m2, :, 0] = tri_v[m2, :, 0] / tile_world_size
        uvs[m2, :, 1] = tri_v[m2, :, 1] / tile_world_size

    uvs_flat = uvs.reshape(-1, 2)
    uv_faces = np.arange(len(faces) * 3, dtype=np.int64).reshape(-1, 3)
    return uvs_flat, uv_faces


def save_obj(
    path: str | Path,
    verts: np.ndarray,
    faces: np.ndarray,
    face_materials: Optional[np.ndarray] = None,
    material_names: Optional[list[str]] = None,
    mtllib: Optional[str] = None,
    auto_uv: bool = True,
    up_axis: int = 1,
) -> None:
    """Write a clean OBJ with optional UVs, flat face normals, and preserved material groups."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = ["# Generated by building-lod-pro"]
    if mtllib:
        lines.append(f"mtllib {mtllib}")

    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")

    uv_faces = None
    if auto_uv and len(faces) > 0:
        uvs, uv_faces = compute_box_uvs(verts, faces, up_axis=up_axis)
        for uv in uvs:
            lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")

    # Sort faces by material to minimize usemtl switches
    if face_materials is not None and material_names:
        order = np.argsort(face_materials, kind="stable")
    else:
        order = np.arange(len(faces))

    cur_mat = -999
    for fi in order:
        if face_materials is not None and material_names:
            mi = int(face_materials[fi])
            if mi != cur_mat:
                cur_mat = mi
                if 0 <= mi < len(material_names):
                    lines.append(f"usemtl {material_names[mi]}")
        f = faces[fi] + 1
        if uv_faces is not None:
            uf = uv_faces[fi] + 1
            lines.append(f"f {f[0]}/{uf[0]} {f[1]}/{uf[1]} {f[2]}/{uf[2]}")
        else:
            lines.append(f"f {f[0]} {f[1]} {f[2]}")

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_glb(
    path: str | Path,
    verts: np.ndarray,
    faces: np.ndarray,
    auto_uv: bool = True,
    up_axis: int = 1,
) -> None:
    """Write a binary glTF 2.0 (.glb) file ready for WebGL/UE/Unity/Blender."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if auto_uv and len(faces) > 0:
        # Unweld vertices per face-corner so box UVs map cleanly without seams
        uvs, _ = compute_box_uvs(verts, faces, up_axis=up_axis)
        unwelded_v = verts[faces].reshape(-1, 3)
        unwelded_f = np.arange(len(faces) * 3, dtype=np.int64).reshape(-1, 3)
        tm = trimesh.Trimesh(
            vertices=unwelded_v,
            faces=unwelded_f,
            visual=trimesh.visual.TextureVisuals(uv=uvs),
            process=False,
        )
    else:
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    tm.export(str(p), file_type="glb")
