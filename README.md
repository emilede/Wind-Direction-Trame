# Wind Direction Trame

Interactive global wind visualization built with [Trame](https://kitware.github.io/trame/) and
[VTK](https://vtk.org/), developed as part of a thesis comparing ways of rendering animated
wind-particle fields in Trame / VTK applications.

![Global wind speed with a North Atlantic storm](docs/images/hero_global.jpg)

The project renders GFS 10 m wind data as a colored wind-speed map with 1500 animated
particles, and implements the **same visualization in four different ways** so their
performance and trade-offs can be compared.

## Implementations

| # | Folder | Rendering approach | Thesis branch |
|---|--------|--------------------|---------------|
| 1 | [`apps/01_leaflet_js_particles`](apps/01_leaflet_js_particles) | Trame + Leaflet map; particles in a JavaScript Canvas injected from Python | `main` |
| 2 | [`apps/02_trame_native_particles`](apps/02_trame_native_particles) | Trame + Leaflet; particle JS loaded as a Trame module (`server.enable_module`) and controlled through Trame state | [`trame-native-particles`](../../tree/trame-native-particles) |
| 3 | [`apps/03_trame_vtk_remote`](apps/03_trame_vtk_remote) | Trame + VTK only: no JavaScript, no Leaflet. Particles simulated in NumPy, rendered as VTK polydata, streamed with `VtkRemoteView` | [`trame-vtk-particles`](../../tree/trame-vtk-particles) |
| 4 | [`apps/04_vtk_desktop`](apps/04_vtk_desktop) | Plain VTK desktop window, no web server: the native performance baseline | [`vtk-standalone-benchmark`](../../tree/vtk-standalone-benchmark) |

| Leaflet + JavaScript particles (apps 1–2) | Trame + VTK remote rendering (app 3) | Standalone VTK (app 4) |
|:---:|:---:|:---:|
| ![Leaflet + JS](docs/images/app_leaflet_js.jpg) | ![Trame + VTK](docs/images/app_trame_vtk.jpg) | ![VTK desktop](docs/images/app_vtk_desktop.jpg) |

All four use the same data, the same color scale (0–35 m/s), and the same particle count
(1500), so their benchmark numbers can be compared directly.

The [`experiments/`](experiments) folder holds intermediate prototypes that were explored
along the way (see [Experiments](#experiments)).

### Thesis branches and tags

The branches referenced in the thesis are kept unchanged on GitHub. Each is also tagged
at the exact commit it had when the thesis was written:

| Branch | Tag |
|--------|-----|
| `trame-native-particles` | `thesis/trame-native-particles` |
| `trame-vtk-particles` | `thesis/trame-vtk-particles` |
| `vtk-standalone-benchmark` | `thesis/vtk-standalone-benchmark` |

The code in `apps/` is the same code, collected onto `main` so every version can be browsed
and run side by side. The only change is that paths now resolve from the repository root.

## Repository layout

```
apps/                 the four implementations compared in the thesis
experiments/          earlier prototypes (not part of the final comparison)
pipeline/             data processing: GRIB2 → grids → map tiles
docs/                 screenshots and notes
data/                 generated data (not committed, see "Building the data")
requirements.txt
```

## Setup

Requires Python 3.10+.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Building the data

`data/` is not committed (it is large and fully reproducible). Generate it once:

1. **Download the wind data.** Get a GFS 0.25° GRIB2 file containing the 10 m `UGRD` and
   `VGRD` variables from [NOAA NOMADS](https://nomads.ncep.noaa.gov/) and save it as
   `gfs_wind.grib2` in the repository root.
2. **Run the pipeline** (any working directory works):

   ```bash
   python pipeline/convert_grib.py          # GRIB2 → data/wind_grid.npz + data/wind_data.json
   python pipeline/validate_wind_data.py    # optional sanity check
   python pipeline/generate_wind_tiles.py   # → data/tiles/{z}/{x}/{y}.png (zoom 3–5, VTK colormap + hillshade)
   python pipeline/download_borders.py      # Natural Earth borders → data/geojson/
   python pipeline/generate_border_tiles.py # → data/border_tiles/{z}/{x}/{y}.png
   ```

## Running

```bash
python apps/01_leaflet_js_particles/app.py
python apps/02_trame_native_particles/app.py
python apps/03_trame_vtk_remote/app.py
python apps/04_vtk_desktop/vtk_benchmark.py
```

The Trame apps open in the browser (default `http://localhost:8080`). Pass `--port N` to
change the port, or `--server` to skip opening a browser.

## Benchmarks

Each implementation prints timing lines prefixed with `BENCHMARK:` at startup (imports,
data loading, server ready, peak memory) and reports frame-rate statistics while the
particles animate:

- **App 2** collects FPS samples in the browser and posts them to the server, which prints
  mean / std / min / max.
- **App 3** measures server-side render FPS.
- **App 4** records 30 one-second FPS samples, prints the statistics, and exits.

See the thesis for the full methodology and results.

## Experiments

| Folder | What it tried | Outcome |
|--------|---------------|---------|
| `experiments/python_particles_canvas` | Particles simulated in Python/NumPy, segment arrays pushed over the Trame WebSocket each frame, drawn on a browser canvas | Prototype, superseded by apps 2 and 3 |
| `experiments/vtk_offscreen_stream` | VTK renders particles off-screen; each frame JPEG-encoded and pushed as an image over Leaflet | Shows the cost of server-side image streaming compared with client-side Canvas |
| `experiments/leaflet_reference` | Standalone Leaflet HTML page with no Trame | Reference for the map setup |

## Data and conventions

- **Source:** NOAA GFS, 10 m above-ground wind (u = east–west, v = north–south), in m/s;
  displayed as mph.
- **Grids:** latitudes descending (90 → −90), longitudes ascending (−180 → 180).
  `wind_grid.npz` is the full-resolution grid (0.0625°) used for tile rendering;
  `wind_data.json` is a 0.5° subsample used for tooltips and particle advection.
- **Tiles:** Web Mercator, 256×256 px, rendered at 4× and downsampled; 17-stop color lookup
  table over 0–35 m/s.
- **Borders:** [Natural Earth](https://www.naturalearthdata.com/) 50 m boundary lines and
  coastlines.

## Tech stack

Python · Trame 3 (Vue 3) · trame-vuetify · trame-leaflet · trame-vtk · VTK · NumPy · SciPy ·
Pillow · aiohttp · xarray/cfgrib (pipeline) · Leaflet 1.9 · Canvas API
