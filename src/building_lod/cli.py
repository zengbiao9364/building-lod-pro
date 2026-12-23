"""Command-line interface and single/batch pipeline orchestration for building-lod-pro."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from .canonicalize import compute_canonical_transform
from .io_utils import load_mesh, save_glb, save_obj, transfer_face_materials
from .preview import save_comparison_sheet
from .raster_carve import build_carved_volume
from .reconstruct import _extract_arch_planes, reconstruct_base_mesh
from .siggraph22_engine import run_siggraph22_pipeline
from .simplify_pareto import (
    ReferenceEvaluator,
    generate_lod_pyramid,
    generate_lod_pyramid_from_manifolds,
)

SUPPORTED_EXTS = {".obj", ".glb", ".gltf", ".ply", ".stl"}


def process_single_model(
    input_path: Path,
    output_dir: Path,
    mode: str = "auto",
    targets: list[int] | None = None,
    resolution: int = 192,
    use_diagonals: bool = True,
    formats: list[str] | None = None,
    transfer_materials: bool = True,
    auto_uv: bool = True,
    up_axis: str = "auto",
    make_preview: bool = True,
) -> dict:
    """Run full LOD generation pipeline on one building model and return timing/quality report."""
    t_total_0 = time.perf_counter()
    timings: dict[str, float] = {}

    # 1. Fast Load
    t0 = time.perf_counter()
    loaded = load_mesh(input_path)
    timings["load_ms"] = (time.perf_counter() - t0) * 1000.0

    # 2. Canonicalize (auto Y/Z up + dominant facade azimuth alignment)
    t0 = time.perf_counter()
    verts_canon, tf = compute_canonical_transform(
        loaded.vertices, loaded.faces, up_axis=up_axis, align_yaw=True
    )
    timings["canonicalize_ms"] = (time.perf_counter() - t0) * 1000.0

    if not targets:
        src_f = loaded.n_faces
        if src_f >= 2000:
            targets = [300, 150, 70]
        else:
            targets = [max(48, src_f // 3), max(36, src_f // 6), max(24, src_f // 12)]

    # 3 & 4 & 5: Dispatch engine:
    #   - "auto" / "s22" (default): Faithful SIGGRAPH 2022 Alg 1 (Multi-View Greedy Visual Hull)
    #     + Alg 2 (Half-Space Plane Carving) + Stage 3 (Watertight Coplanar Merge), accelerated
    #     with Manifold3D & O(N) rasterization (handles BOTH boxy & domed/spired buildings cleanly!).
    #   - "arch": Voxel-carved Visual Hull + 3D Cavity Carving
    #   - "hybrid": Depth-carved SDF + Planar-Snapped Surface Flowing (for purely organic shapes)
    use_s22 = mode.lower() in ("auto", "s22")
    recon_mode_label = "s22"

    if use_s22:
        t0 = time.perf_counter()
        xp, yp, zp = _extract_arch_planes(verts_canon, loaded.faces, min_gap=0.01)
        snaps, _ = run_siggraph22_pipeline(
            verts_canon,
            loaded.faces,
            xp,
            yp,
            zp,
            silhouette_res=max(192, resolution),
        )
        timings["carve_ms"] = (time.perf_counter() - t0) * 1000.0
        timings["reconstruct_ms"] = 0.0

        t0 = time.perf_counter()
        evaluator = ReferenceEvaluator(verts_canon, loaded.faces, sil_res=192)
        lods = generate_lod_pyramid_from_manifolds(snaps, evaluator, targets=targets)
        timings["lod_pareto_ms"] = (time.perf_counter() - t0) * 1000.0
    else:
        # Legacy/Specialized Voxel-Carved paths ("arch" or "hybrid")
        t0 = time.perf_counter()
        vol = build_carved_volume(
            verts_canon,
            loaded.faces,
            resolution=resolution,
            use_diagonals=use_diagonals,
            closing_radius=1,
        )
        timings["carve_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        base = reconstruct_base_mesh(
            verts_canon,
            loaded.faces,
            vol,
            planar_area_ratio=tf.planar_area_ratio,
            sloped_area_ratio=tf.sloped_area_ratio,
            mode=mode,
        )
        recon_mode_label = base.method_used
        timings["reconstruct_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        evaluator = ReferenceEvaluator(verts_canon, loaded.faces, vol=vol)
        lods = generate_lod_pyramid(
            verts_canon, loaded.faces, vol, base, evaluator, targets=targets, mode=mode
        )
        timings["lod_pareto_ms"] = (time.perf_counter() - t0) * 1000.0

    # 6. Export OBJ / GLB + Material Transfer + Box Auto-UV
    t0 = time.perf_counter()
    model_out = output_dir / input_path.stem
    model_out.mkdir(parents=True, exist_ok=True)
    export_fmts = [f.lower().strip(".") for f in (formats or ["obj", "glb"])]

    lod_reports: list[dict] = []
    preview_entries: list[dict] = [
        {
            "title": f"Original ({input_path.stem})",
            "subtitle": f"{loaded.n_faces:,} tris | planar {tf.planar_area_ratio*100:.0f}%",
            "verts_canon": verts_canon,
            "faces": loaded.faces,
            "wireframe": False,
        }
    ]

    for lod in lods:
        verts_world = tf.from_canonical(lod.vertices_canon)
        dst_mats = None
        if transfer_materials and loaded.face_materials is not None:
            dst_mats = transfer_face_materials(
                loaded.vertices,
                loaded.faces,
                loaded.face_materials,
                verts_world,
                lod.faces,
            )

        out_files: list[str] = []
        if "obj" in export_fmts:
            obj_path = model_out / f"{input_path.stem}_{lod.name}.obj"
            save_obj(
                obj_path,
                verts_world,
                lod.faces,
                face_materials=dst_mats,
                material_names=loaded.material_names,
                mtllib=loaded.mtllib,
                auto_uv=auto_uv,
                up_axis=tf.orig_up_axis,
            )
            out_files.append(str(obj_path))
        if "glb" in export_fmts:
            glb_path = model_out / f"{input_path.stem}_{lod.name}.glb"
            save_glb(
                glb_path,
                verts_world,
                lod.faces,
                auto_uv=auto_uv,
                up_axis=tf.orig_up_axis,
            )
            out_files.append(str(glb_path))

        m = lod.metrics
        lod_reports.append(
            {
                "name": lod.name,
                "method": lod.method,
                "files": out_files,
                **m.to_dict(),
            }
        )
        preview_entries.append(
            {
                "title": f"{lod.name} ({m.n_faces:,} tris | {m.compression_ratio:.1f}x)",
                "subtitle": (
                    f"IoU {m.silhouette_iou*100:.1f}% | Ch {m.chamfer_pct:.2f}% | "
                    f"{'WT' if m.is_watertight else 'OPEN'}"
                ),
                "verts_canon": lod.vertices_canon,
                "faces": lod.faces,
                "wireframe": m.n_faces <= 2500,
            }
        )

    timings["export_ms"] = (time.perf_counter() - t0) * 1000.0

    # 7. Optional Visual QA Comparison Sheet
    preview_path: str | None = None
    if make_preview:
        t0 = time.perf_counter()
        pp = model_out / f"{input_path.stem}_preview.png"
        save_comparison_sheet(pp, preview_entries)
        preview_path = str(pp)
        timings["preview_ms"] = (time.perf_counter() - t0) * 1000.0

    timings["total_ms"] = (time.perf_counter() - t_total_0) * 1000.0
    timings["core_pipeline_ms"] = (
        timings["load_ms"]
        + timings["canonicalize_ms"]
        + timings["carve_ms"]
        + timings["reconstruct_ms"]
        + timings["lod_pareto_ms"]
        + timings["export_ms"]
    )

    report = {
        "input": str(input_path),
        "input_verts": loaded.n_verts,
        "input_faces": loaded.n_faces,
        "detected_up_axis": "Y" if tf.orig_up_axis == 1 else "Z",
        "yaw_aligned_deg": round(float(tf.yaw_rad * 180.0 / 3.1415926535), 2),
        "planar_area_ratio": round(tf.planar_area_ratio, 4),
        "sloped_area_ratio": round(tf.sloped_area_ratio, 4),
        "reconstruction_mode": recon_mode_label,
        "resolution": resolution,
        "lods": lod_reports,
        "preview": preview_path,
        "timings_ms": {k: round(v, 2) for k, v in timings.items()},
    }

    (model_out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def _worker_star(kwargs: dict) -> dict:
    return process_single_model(**kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="building-lod",
        description="High-speed watertight Building LOD generator (Manifold3D + O(N) Depth Carving).",
    )
    p.add_argument("-i", "--input", required=True, help="Input mesh file or directory of meshes")
    p.add_argument("-o", "--output", required=True, help="Output directory")
    p.add_argument(
        "--mode",
        choices=["auto", "s22", "arch", "hybrid"],
        default="auto",
        help="Reconstruction strategy: auto/s22 (SIGGRAPH 2022 + Manifold3D), arch, hybrid (default: auto)",
    )
    p.add_argument(
        "--targets",
        default="800,350,140",
        help="Comma-separated target triangle counts for LOD1,LOD2,... (default: 800,350,140)",
    )
    p.add_argument(
        "--resolution",
        type=int,
        default=192,
        help="Voxel carving grid resolution along max axis (default: 192)",
    )
    p.add_argument(
        "--no-diagonals",
        action="store_true",
        help="Disable 45-degree diagonal carving views (slightly faster for pure box buildings)",
    )
    p.add_argument(
        "--formats",
        default="obj,glb",
        help="Comma-separated export formats: obj,glb (default: obj,glb)",
    )
    p.add_argument("--no-materials", action="store_true", help="Disable material ID transfer")
    p.add_argument("--no-uv", action="store_true", help="Disable box auto-UV generation")
    p.add_argument(
        "--up-axis",
        choices=["auto", "y", "z"],
        default="auto",
        help="Input up-axis (default: auto)",
    )
    p.add_argument("--no-preview", action="store_true", help="Skip preview PNG generation")
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes for batch directory mode (default: 1)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    in_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [int(x.strip()) for x in args.targets.split(",") if x.strip()]
    formats = [x.strip() for x in args.formats.split(",") if x.strip()]

    if in_path.is_dir():
        files = sorted(
            p for p in in_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        )
    else:
        files = [in_path]

    if not files:
        print(f"No supported meshes found in: {in_path}")
        return 1

    jobs = [
        dict(
            input_path=f,
            output_dir=out_dir,
            mode=args.mode,
            targets=targets,
            resolution=args.resolution,
            use_diagonals=not args.no_diagonals,
            formats=formats,
            transfer_materials=not args.no_materials,
            auto_uv=not args.no_uv,
            up_axis=args.up_axis,
            make_preview=not args.no_preview,
        )
        for f in files
    ]

    reports: list[dict] = []
    if len(jobs) > 1 and args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rep in ex.map(_worker_star, jobs):
                reports.append(rep)
    else:
        for job in jobs:
            reports.append(process_single_model(**job))

    for rep in reports:
        t = rep["timings_ms"]
        print(
            f"\n[{Path(rep['input']).name}] {rep['input_faces']:,} tris -> "
            f"mode={rep['reconstruction_mode']} | up={rep['detected_up_axis']} | "
            f"core={t['core_pipeline_ms']:.0f}ms (carve={t['carve_ms']:.0f}ms, "
            f"recon={t['reconstruct_ms']:.0f}ms, lod={t['lod_pareto_ms']:.0f}ms)"
        )
        for lod in rep["lods"]:
            print(
                f"  {lod['name']:4s} ({lod['method']:16s}): {lod['n_faces']:5d} tris "
                f"({lod['compression_ratio']:5.1f}x) | WT={str(lod['is_watertight']):5s} | "
                f"IoU={lod['silhouette_iou']*100:5.2f}% | Ch={lod['chamfer_pct']:.3f}% | "
                f"H95={lod['hausdorff95_pct']:.3f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
