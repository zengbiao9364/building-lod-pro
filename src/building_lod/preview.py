"""Fast software-rendered orthographic + isometric preview generator for visual QA."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io_utils import compute_face_normals_and_areas


def _render_mesh_view(
    verts: np.ndarray,
    faces: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    img_size: int = 420,
    bounds_center: np.ndarray | None = None,
    bounds_radius: float | None = None,
    draw_wireframe: bool = False,
    base_color: tuple[int, int, int] = (205, 218, 232),
) -> np.ndarray:
    """Software painter's-algorithm shaded (+ optional wireframe) orthographic render."""
    canvas = np.full((img_size, img_size, 3), (246, 248, 252), dtype=np.uint8)
    if len(faces) == 0:
        return canvas

    if bounds_center is None:
        vmin, vmax = verts.min(axis=0), verts.max(axis=0)
        bounds_center = 0.5 * (vmin + vmax)
    if bounds_radius is None:
        bounds_radius = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))) * 0.55
    bounds_radius = max(bounds_radius, 1e-6)

    v = verts - bounds_center[None, :]

    # Rotate: Z-up yaw then pitch
    ya = np.deg2rad(yaw_deg)
    pa = np.deg2rad(pitch_deg)
    cy, sy = np.cos(ya), np.sin(ya)
    cp, sp = np.cos(pa), np.sin(pa)

    # Yaw around Z
    vx = cy * v[:, 0] - sy * v[:, 1]
    vy = sy * v[:, 0] + cy * v[:, 1]
    vz = v[:, 2]

    # Pitch around X (camera looks along +Y)
    cam_x = vx
    cam_y = cp * vy - sp * vz  # depth (larger = farther)
    cam_z = sp * vy + cp * vz  # screen up

    # Compute screen coords
    scale = (img_size * 0.44) / bounds_radius
    sx = cam_x * scale + img_size * 0.5
    sy_ = img_size * 0.5 - cam_z * scale

    v_cam = np.stack([cam_x, cam_y, cam_z], axis=1)
    normals, _ = compute_face_normals_and_areas(v_cam, faces)

    # Two-light studio directional shading (key + cool rim + ambient)
    l1 = np.array([0.45, -0.75, 0.55], dtype=np.float64)
    l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.6, -0.3, 0.4], dtype=np.float64)
    l2 /= np.linalg.norm(l2)

    # Use abs dot for two-sided safety on dirty input meshes
    n_dot_1 = np.clip(np.abs(normals @ l1), 0.0, 1.0)
    n_dot_2 = np.clip(np.abs(normals @ l2), 0.0, 1.0)
    shade = 0.28 + 0.56 * n_dot_1 + 0.16 * n_dot_2

    # Sort faces back-to-front by average cam_y
    tri_depth = cam_y[faces].mean(axis=1)
    # If ultra-high-poly (> 80K faces), subsample or decimate preview slightly for instant render
    order = np.argsort(tri_depth)[::-1]

    tri_x = sx[faces]
    tri_y = sy_[faces]
    pts = np.rint(np.stack([tri_x, tri_y], axis=-1)).astype(np.int32)

    bc = np.array(base_color, dtype=np.float64)
    wire_col = (55, 72, 95)

    for fi in order:
        col = tuple(int(np.clip(c, 0, 255)) for c in (bc * shade[fi]))
        poly = pts[fi : fi + 1]
        cv2.fillConvexPoly(canvas, poly[0], col, lineType=cv2.LINE_AA)
        if draw_wireframe:
            cv2.polylines(canvas, [poly[0]], True, wire_col, 1, lineType=cv2.LINE_AA)

    return canvas


def save_comparison_sheet(
    path: str | Path,
    entries: list[dict],
    img_size: int = 380,
) -> None:
    """Save a multi-column, 2-row visual comparison PNG (Isometric Front + Isometric Back/Top).

    Each entry dict has:
      - title: str
      - subtitle: str
      - verts_canon: np.ndarray
      - faces: np.ndarray
      - wireframe: bool (optional)
    """
    if not entries:
        return

    # Shared bounding sphere from first (reference) mesh
    ref_v = entries[0]["verts_canon"]
    vmin, vmax = ref_v.min(axis=0), ref_v.max(axis=0)
    center = 0.5 * (vmin + vmax)
    radius = float(np.linalg.norm(vmax - vmin)) * 0.54

    n_cols = len(entries)
    header_h = 56
    pad = 10
    total_w = n_cols * img_size + (n_cols + 1) * pad
    total_h = header_h + 2 * img_size + 3 * pad

    sheet = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    try:
        font_title = ImageFont.truetype("arial.ttf", 16)
        font_sub = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    palette = [
        (195, 208, 224),
        (178, 218, 202),
        (225, 206, 172),
        (216, 188, 224),
        (188, 212, 232),
    ]

    for col, ent in enumerate(entries):
        x0 = pad + col * (img_size + pad)
        color = palette[col % len(palette)]
        wf = bool(ent.get("wireframe", col > 0 and len(ent["faces"]) <= 3500))

        # Row 1: Front-right isometric (yaw=38, pitch=26)
        r1 = _render_mesh_view(
            ent["verts_canon"],
            ent["faces"],
            yaw_deg=38.0,
            pitch_deg=26.0,
            img_size=img_size,
            bounds_center=center,
            bounds_radius=radius,
            draw_wireframe=wf,
            base_color=color,
        )
        # Row 2: Rear-left higher isometric (yaw=218, pitch=38)
        r2 = _render_mesh_view(
            ent["verts_canon"],
            ent["faces"],
            yaw_deg=218.0,
            pitch_deg=38.0,
            img_size=img_size,
            bounds_center=center,
            bounds_radius=radius,
            draw_wireframe=wf,
            base_color=color,
        )

        # Header text
        draw.text((x0 + 4, 8), ent["title"], fill=(24, 32, 46), font=font_title)
        draw.text((x0 + 4, 30), ent["subtitle"], fill=(80, 92, 110), font=font_sub)

        sheet.paste(Image.fromarray(r1), (x0, header_h + pad))
        sheet.paste(Image.fromarray(r2), (x0, header_h + 2 * pad + img_size))

        # Subtle borders
        draw.rectangle(
            [x0, header_h + pad, x0 + img_size - 1, header_h + pad + img_size - 1],
            outline=(215, 222, 232),
            width=1,
        )
        draw.rectangle(
            [
                x0,
                header_h + 2 * pad + img_size,
                x0 + img_size - 1,
                header_h + 2 * pad + 2 * img_size - 1,
            ],
            outline=(215, 222, 232),
            width=1,
        )

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(p))
