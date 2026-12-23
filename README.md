# building-lod-pro

High-speed, watertight **Building LOD Generator** faithfully implementing **SIGGRAPH 2022 (*Low-Poly Mesh Generation for Building Models*)** and re-engineered for **sub-second execution** and **million-triangle high-poly scalability**.

## Visual Results

### 1. Official SIGGRAPH 2022 Figure 3 Benchmark (`building_model_sample.obj`, 5,502 tris → 86 / 74 / 58 tris, 1.13s, 100% watertight)
![Building Sample LOD](docs/sample_v6_preview.png)

### 2. Side-by-Side Alignment with Official Paper Figure 3
![Figure 3 Alignment](docs/fig3_comparison.png)

### 3. Mixed Planar + Curved Architecture (`domed_hall.glb`, 5,432 tris → 308 / 258 / 160 tris, 98.5% IoU, 100% watertight)
![Domed Hall LOD](docs/domed_hall_preview.png)

## Architecture (SIGGRAPH 2022 + High-Poly Acceleration)

1. **Canonical Alignment (`canonicalize.py`)**: Auto-detects `Y-up / Z-up` and aligns arbitrarily rotated buildings via area-weighted facade azimuth histograms.
2. **Stage 1 — Multi-View Greedy Visual Hull (`siggraph22_engine.py`, Algorithm 1)**:
   - Extracts dominant architectural planes $K$ and candidate view directions $D$ (cardinal + plane-normal cross-products + curved-surface azimuths).
   - **Adaptive Exact / High-Poly 2D Silhouettes**: Uses exact C++ GEOS 2D Boolean union (`shapely.unary_union`) + thin decorative fin pruning for $\le 35\text{K}$ tris (zero pixel quantization!) and $O(N)$ float32 high-res `640×640` rasterization for $100\text{K}$–$2\text{M}+$ high-poly meshes.
   - Greedily intersects extruded CCW/CW loops via **Manifold3D 4.0** guided by upper-hemisphere multi-view silhouette visual error $\tau_s$.
3. **Stage 2 — Half-Space Plane Carving (`siggraph22_engine.py`, Algorithm 2)**:
   - Clips input mesh to each dominant plane's positive half-space $M_i^{K+}$, extracts $P_K = \mathrm{Extrude}_K^+(B \setminus S(M_i^{K+}))$, and greedily **Manifold3D-subtracts** primitives guided by upper-hemisphere normal+depth visual error $\tau_n$.
4. **Stage 3 — Plane-Locked Watertight QEM + Coplanar Merge + Pareto Front (`qem_watertight.py`, `reconstruct.py`, `simplify_pareto.py`)**:
   - Runs exact plane-locking QEM edge-collapse with virtual perpendicular crease planes, strict link-condition (`|N(u) ∩ N(v)| == 2`), normal-tilt guard ($\le 6^\circ$ for structural walls/pillars, $\le 28^\circ$ for curved domes/spires), and coplanar edge-flip on the compact carved mesh $M_c$, followed by watertight `mapbox_earcut` coplanar region merging.
   - Outputs `LOD1 / LOD2 / LOD3` with world-scale Box Auto-UV, nearest-surface material ID transfer, `OBJ/GLB` export, JSON metrics, and visual QA comparison sheets.

## High-Poly Scalability Benchmark (5.5K → 1.4M Triangles)

| Input Triangles | Total Time | LOD1 Triangles | Compression | 6-View Silhouette IoU | Watertight |
| ---: | ---: | ---: | ---: | ---: | :---: |
| **5,502** | **1.13 s** | 86 | 64.0× | 94.8% – 97.3% | Yes |
| **88,032** | **2.57 s** | 94 | 936× | 97.43% | Yes |
| **352,128** | **4.92 s** | 94 | 3,746× | 97.47% | Yes |
| **1,408,512** | **6.96 s** | 132 | **10,670×** | 97.50% | Yes |

## Quick Start

```powershell
# Install dependencies via uv (Python 3.12)
uv sync

# Single building -> multi-level LODs (OBJ + GLB + JSON report + visual preview)
uv run building-lod -i "path/to/building.obj" -o "output/sample" --targets "160,90,56"

# Batch process an entire folder of buildings in parallel
uv run building-lod -i "path/to/buildings_dir" -o "output/batch" --workers 4 --formats "glb,obj"

# Run benchmarks
uv run python scripts/benchmark_highpoly.py
uv run python scripts/test_complex_buildings.py
```
