"""Test suite for rotated (non-axis-aligned) buildings and domed/pitched landmarks."""

from pathlib import Path
import numpy as np
import trimesh

from building_lod.cli import process_single_model
from building_lod.io_utils import load_mesh


def make_rotated_sample(out_path: Path, deg: float = 33.0) -> Path:
    m = load_mesh(r"D:\Lowpoly\bin\building_model_sample.obj")
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    # Rotate around Y-up axis
    v = m.vertices.copy()
    rx = c * v[:, 0] - s * v[:, 2]
    rz = s * v[:, 0] + c * v[:, 2]
    v[:, 0], v[:, 2] = rx, rz
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=v, faces=m.faces, process=False).export(str(out_path))
    return out_path


def make_domed_hall(out_path: Path) -> Path:
    """Create a multi-part domed & pitched-roof exhibition hall (~12K tris)."""
    base = trimesh.creation.box(extents=[24.0, 14.0, 6.0])
    base.apply_translation([0, 0, 3.0])

    wing = trimesh.creation.box(extents=[10.0, 20.0, 4.5])
    wing.apply_translation([4.0, 0, 2.25])

    dome = trimesh.creation.icosphere(subdivisions=4, radius=5.5)
    dome.apply_scale([1.15, 1.0, 0.85])
    dome.apply_translation([-2.0, 0.0, 6.0])

    tower = trimesh.creation.cylinder(radius=2.2, height=11.0, sections=48)
    tower.apply_translation([9.0, 6.5, 5.5])

    spire = trimesh.creation.cone(radius=2.4, height=4.0, sections=48)
    spire.apply_translation([9.0, 6.5, 11.0])

    mesh = trimesh.util.concatenate([base, wing, dome, tower, spire])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_path))
    return out_path


def main() -> None:
    inp_dir = Path("output/complex_inputs")
    rot_p = make_rotated_sample(inp_dir / "rotated_33deg_building.glb", deg=33.0)
    dome_p = make_domed_hall(inp_dir / "domed_hall.glb")

    for p, tgts in [(rot_p, [400, 180, 80]), (dome_p, [800, 350, 160])]:
        rep = process_single_model(
            p,
            Path("output/complex_out"),
            mode="auto",
            targets=tgts,
            resolution=192,
            make_preview=True,
        )
        t = rep["timings_ms"]
        print(
            f"\n[{p.name}] {rep['input_faces']:,} tris -> mode={rep['reconstruction_mode']} "
            f"| up={rep['detected_up_axis']} | yaw_fix={rep['yaw_aligned_deg']}deg "
            f"| planar={rep['planar_area_ratio']*100:.1f}% | core={t['core_pipeline_ms']:.0f}ms"
        )
        for lod in rep["lods"]:
            print(
                f"  {lod['name']:4s} ({lod['method']:16s}): {lod['n_faces']:5d} tris "
                f"({lod['compression_ratio']:5.1f}x) | WT={str(lod['is_watertight']):5s} | "
                f"IoU={lod['silhouette_iou']*100:5.2f}% | Ch={lod['chamfer_pct']:.3f}%"
            )


if __name__ == "__main__":
    main()
