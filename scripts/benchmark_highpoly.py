"""High-poly scalability benchmark (5.5K -> 88K -> 352K -> 1.4M triangles)."""

from pathlib import Path
import numpy as np
import trimesh

from building_lod.cli import process_single_model
from building_lod.io_utils import load_mesh


def subdivide_once(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized midpoint subdivision (4x faces per iteration)."""
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    m01 = 0.5 * (v0 + v1)
    m12 = 0.5 * (v1 + v2)
    m20 = 0.5 * (v2 + v0)
    nv, nf = len(v), len(f)
    new_v = np.vstack([v, m01, m12, m20])
    i01 = np.arange(nv, nv + nf, dtype=np.int64)
    i12 = np.arange(nv + nf, nv + 2 * nf, dtype=np.int64)
    i20 = np.arange(nv + 2 * nf, nv + 3 * nf, dtype=np.int64)
    new_f = np.vstack(
        [
            np.stack([f[:, 0], i01, i20], axis=1),
            np.stack([f[:, 1], i12, i01], axis=1),
            np.stack([f[:, 2], i20, i12], axis=1),
            np.stack([i01, i12, i20], axis=1),
        ]
    )
    return new_v, new_f


def main() -> None:
    m = load_mesh(r"D:\Lowpoly\bin\building_model_sample.obj")
    bench_dir = Path("output/bench_inputs")
    bench_dir.mkdir(parents=True, exist_ok=True)

    cur_v, cur_f = m.vertices.copy(), m.faces.copy()
    print(f"{'Input Tris':>11} | {'Total':>8} | {'Load':>6} {'Canon':>6} {'Carve':>6} {'Recon':>6} {'LOD':>6} | {'LOD1':>5} {'IoU':>7} {'WT':>5}")
    print("-" * 92)

    for step in range(5):
        if step in (0, 2, 3, 4):
            tag = f"{len(cur_f)//1000}k"
            glb_p = bench_dir / f"building_{tag}.glb"
            trimesh.Trimesh(vertices=cur_v, faces=cur_f, process=False).export(str(glb_p))
            rep = process_single_model(
                glb_p,
                Path("output/bench_out"),
                mode="auto",
                targets=[400, 180, 80],
                resolution=192,
                make_preview=False,
            )
            t = rep["timings_ms"]
            l1 = rep["lods"][0]
            print(
                f"{len(cur_f):>11,d} | {t['core_pipeline_ms']:6.0f}ms | "
                f"{t['load_ms']:5.0f}m {t['canonicalize_ms']:5.0f}m "
                f"{t['carve_ms']:5.0f}m {t['reconstruct_ms']:5.0f}m "
                f"{t['lod_pareto_ms']:5.0f}m | "
                f"{l1['n_faces']:5d} {l1['silhouette_iou']*100:6.2f}% {str(l1['is_watertight']):>5}"
            )
        if step < 4:
            cur_v, cur_f = subdivide_once(cur_v, cur_f)


if __name__ == "__main__":
    main()
