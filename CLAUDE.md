# Wind Direction Trame

Interactive global wind visualization built with Trame, Leaflet, and VTK. Thesis project.

Always use Trame and VTK or related tools made to be used with Trame or VTK. If you want
to do something involving another tool, or think that vtk/trame is inhibiting/limiting factor
tell me that, and don't write any code unless I confirm that you can. 

## Quick Reference

```bash
pip install -r requirements.txt

# Data pipeline (needs gfs_wind.grib2 in repo root)
python pipeline/convert_grib.py           # GRIB2 → data/wind_grid.npz + data/wind_data.json
python pipeline/generate_wind_tiles.py    # → data/tiles (zoom 3-5)
python pipeline/download_borders.py       # → data/geojson
python pipeline/generate_border_tiles.py  # → data/border_tiles

# Apps (the four implementations compared in the thesis)
python apps/01_leaflet_js_particles/app.py
python apps/02_trame_native_particles/app.py
python apps/03_trame_vtk_remote/app.py
python apps/04_vtk_desktop/vtk_benchmark.py
```

## Project Structure

- `apps/` — one folder per implementation; each script chdirs to the repo root so `data/` paths resolve
- `experiments/` — earlier prototypes (python particles over websocket, VTK offscreen streaming, plain Leaflet)
- `pipeline/` — data processing (GRIB2 → grids → tiles)
- `data/` — generated, gitignored (tiles, border_tiles, wind_grid.npz, wind_data.json, caches)
- Branches `trame-native-particles`, `trame-vtk-particles`, `vtk-standalone-benchmark` are cited
  by name in the thesis: never rename/delete them. Tags `thesis/<branch>` mark their cited state.

## Tech Stack

- **Python**: Trame 3, trame-vuetify (Vue 3), trame-leaflet, VTK, NumPy, SciPy, Pillow, aiohttp
- **Frontend**: Vue 3 (via Trame), Leaflet 1.9.4, Canvas API for particle animation
- **Data**: GRIB2 (GFS 10m wind) → xarray/cfgrib → NPZ/JSON → PNG tiles

## Key Conventions

- Wind components: u (east-west), v (north-south); speed in m/s, displayed as mph
- Grid layout: lats descending (90→-90), lons ascending (-180→180)
- Tiles: Web Mercator, 256×256px, rendered at 4x then downsampled
- Color scheme: Zoom Earth palette, 0-35 m/s range, 17-point lookup table
- Particle system: 1500 particles, JavaScript Canvas, bilinear wind field interpolation
- Code sections marked with `# === SECTION ===` headers
