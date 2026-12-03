"""
Wind visualization — pre-rendered tiles + Python/VTK particle simulation.

Architecture:
  - Python (numpy) simulates particle advection through VTK wind data structures
  - Each frame: server pushes flat segment array via trame state (WebSocket)
  - Browser draws segments onto an HTML Canvas using requestAnimationFrame
  - Trail fading is done client-side (same as the original JS version)
  - No image encoding, no off-screen VTK rendering, no base64
"""

import os
import json
import time
import math
import asyncio
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
from aiohttp import web
from trame.app import get_server
from trame.ui.vuetify3 import SinglePageLayout
from trame.widgets import vuetify3 as v3, leaflet3 as leaflet, html as html_widgets


# Paths such as data/ are relative to the repository root; resolve them from
# there so the script works no matter which directory it is launched from.
APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.abspath(os.path.join(APP_DIR, "..", "..")))

CACHE_BUST = int(time.time())

server = get_server(client_type="vue3")
state = server.state
state.trame__title = "Wind Speed"

# ============ WIND DATA LOOKUP ============

print("Loading wind data...")
with open('data/wind_data.json') as f:
    wind_data = json.load(f)

LOOKUP_STEP = 0.5
lookup_grid = {}
for p in wind_data:
    lat_key = round(round(p['lat'] / LOOKUP_STEP) * LOOKUP_STEP, 1)
    lon_key = round(round(p['lon'] / LOOKUP_STEP) * LOOKUP_STEP, 1)
    key = (lat_key, lon_key)
    if key not in lookup_grid:
        lookup_grid[key] = (round(p['speed'], 1), round(p['direction']))
del wind_data
print(f"Tooltip grid: {len(lookup_grid)} points")

# ============ WIND FIELD (VTK ImageData) ============

print("Loading wind grid into VTK structures...")
_npz = np.load('data/wind_grid.npz')
_full_lats = _npz['lats']
_full_lons = _npz['lons']
_full_u    = _npz['u']
_full_v    = _npz['v']

WIND_STEP = 16
WIND_LATS = _full_lats[::WIND_STEP]
WIND_LONS = _full_lons[::WIND_STEP]
_u = _full_u[::WIND_STEP, ::WIND_STEP].astype(np.float32)
_v = _full_v[::WIND_STEP, ::WIND_STEP].astype(np.float32)
WIND_LAT_MAX  = float(WIND_LATS[0])
WIND_LON_MIN  = float(WIND_LONS[0])
WIND_LAT_STEP = abs(float(WIND_LATS[1] - WIND_LATS[0]))
WIND_LON_STEP = abs(float(WIND_LONS[1] - WIND_LONS[0]))

# Store wind field in a VTK ImageData object for proper VTK data management.
# The simulation samples this field via numpy (fast vectorised lookup).
_rows, _cols = _u.shape
wind_image = vtk.vtkImageData()
wind_image.SetDimensions(_cols, _rows, 1)
wind_image.SetOrigin(WIND_LON_MIN, WIND_LAT_MAX, 0)
wind_image.SetSpacing(WIND_LON_STEP, -WIND_LAT_STEP, 0)

_u_vtk = numpy_to_vtk(_u.flatten(), deep=True, array_type=vtk.VTK_FLOAT)
_u_vtk.SetName("U")
_v_vtk = numpy_to_vtk(_v.flatten(), deep=True, array_type=vtk.VTK_FLOAT)
_v_vtk.SetName("V")
wind_image.GetPointData().AddArray(_u_vtk)
wind_image.GetPointData().AddArray(_v_vtk)
wind_image.GetPointData().SetActiveScalars("U")

# Keep numpy views for fast vectorised interpolation in the simulation
WIND_U = _u
WIND_V = _v
del _npz, _full_lats, _full_lons, _full_u, _full_v, _u, _v
print(f"Wind VTK ImageData: {wind_image.GetDimensions()}, "
      f"spacing {WIND_LON_STEP:.2f}°×{WIND_LAT_STEP:.2f}°")

COMPASS = ['N','NNE','NE','ENE','E','ESE','SE','SSE',
           'S','SSW','SW','WSW','W','WNW','NW','NNW']


def lookup_wind_tooltip(lat, lon):
    lat_key = round(round(lat / LOOKUP_STEP) * LOOKUP_STEP, 1)
    while lon >  180: lon -= 360
    while lon < -180: lon += 360
    lon_key = round(round(lon / LOOKUP_STEP) * LOOKUP_STEP, 1)
    return lookup_grid.get((lat_key, lon_key))


# ============ PARTICLE SIMULATION ============

class ParticleSimulation:
    """Vectorised particle advection using numpy + VTK wind ImageData.

    Positions are stored in a vtkPolyData for VTK data-structure compliance.
    Wind sampling uses numpy bilinear interpolation (faster than vtkProbeFilter
    for 1500 particles at 20 fps).
    """

    NUM_PARTICLES = 2000
    MAX_AGE       = 80
    SPEED_MAX_PX  = 1.5
    MAX_WIND      = 35.0

    def __init__(self):
        self.x = np.zeros(self.NUM_PARTICLES)
        self.y = np.zeros(self.NUM_PARTICLES)
        self.age     = np.zeros(self.NUM_PARTICLES, dtype=np.int32)
        self.max_age = np.zeros(self.NUM_PARTICLES, dtype=np.int32)
        self.width   = 1200
        self.height  = 800
        self.zoom    = 3
        self.center_lat = 20.0
        self.center_lon = 0.0
        self._initialized = False

        # VTK polydata holds current particle positions
        self.particle_points = vtk.vtkPoints()
        self.particle_polydata = vtk.vtkPolyData()
        self.particle_polydata.SetPoints(self.particle_points)

    def _sync_vtk(self):
        """Push current x/y positions into the VTK PolyData."""
        pts = np.column_stack([self.x, self.y,
                               np.zeros(self.NUM_PARTICLES)]).astype(np.float32)
        vtk_pts = numpy_to_vtk(pts, deep=True, array_type=vtk.VTK_FLOAT)
        self.particle_points.SetData(vtk_pts)
        self.particle_polydata.Modified()

    def init_particles(self):
        self.x       = np.random.rand(self.NUM_PARTICLES) * self.width
        self.y       = np.random.rand(self.NUM_PARTICLES) * self.height
        self.age     = np.random.randint(0, self.MAX_AGE, self.NUM_PARTICLES)
        self.max_age = self.MAX_AGE + np.random.randint(0, 20, self.NUM_PARTICLES)
        self._initialized = True
        self._sync_vtk()

    def update_viewport(self, zoom, center_lat, center_lon, width, height):
        self.zoom = zoom
        self.center_lat = center_lat
        self.center_lon = center_lon
        self.width  = width
        self.height = height
        self.init_particles()

    def pixel_to_latlon(self, px, py):
        total = 256.0 * (2 ** self.zoom)
        cx = (self.center_lon + 180.0) / 360.0 * total
        lat_r = math.radians(self.center_lat)
        cy = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * total
        wx = cx + (px - self.width  / 2.0)
        wy = cy + (py - self.height / 2.0)
        lon = wx / total * 360.0 - 180.0
        lat = np.degrees(np.arctan(np.sinh(math.pi * (1.0 - 2.0 * wy / total))))
        return lat, lon

    def lookup_wind(self, lats, lons):
        lons = np.where(lons >  180, lons - 360, lons)
        lons = np.where(lons < -180, lons + 360, lons)
        li = (WIND_LAT_MAX - lats) / WIND_LAT_STEP
        lj = (lons - WIND_LON_MIN) / WIND_LON_STEP
        i0 = np.clip(np.floor(li).astype(int), 0, WIND_U.shape[0] - 2)
        j0 = np.clip(np.floor(lj).astype(int), 0, WIND_U.shape[1] - 2)
        fi = np.clip(li - i0, 0.0, 1.0)
        fj = np.clip(lj - j0, 0.0, 1.0)
        def interp(F):
            return (F[i0,   j0  ] * (1-fi) * (1-fj) +
                    F[i0+1, j0  ] * fi     * (1-fj) +
                    F[i0,   j0+1] * (1-fi) * fj     +
                    F[i0+1, j0+1] * fi     * fj)
        return interp(WIND_U), interp(WIND_V)

    def step(self):
        """Advance one frame. Returns Nx4 float32 segment array [x0,y0,x1,y1]."""
        if not self._initialized:
            return np.empty((0, 4), dtype=np.float32)

        lats, lons = self.pixel_to_latlon(self.x, self.y)
        u, v = self.lookup_wind(lats, lons)

        scale = self.SPEED_MAX_PX / self.MAX_WIND * (2 ** (self.zoom - 3))
        dx =  u * scale
        dy = -v * scale

        old_x, old_y = self.x.copy(), self.y.copy()
        self.x += dx
        self.y += dy
        self.age += 1

        moved = (np.abs(dx) > 0.01) | (np.abs(dy) > 0.01)
        segments = (np.column_stack([old_x[moved], old_y[moved],
                                     self.x[moved], self.y[moved]])
                    .astype(np.float32) if moved.any()
                    else np.empty((0, 4), dtype=np.float32))

        dead = ((self.age > self.max_age) |
                (self.x < -10) | (self.x > self.width  + 10) |
                (self.y < -10) | (self.y > self.height + 10))
        n = dead.sum()
        if n > 0:
            self.x[dead]       = np.random.rand(n) * self.width
            self.y[dead]       = np.random.rand(n) * self.height
            self.age[dead]     = np.random.randint(0, self.MAX_AGE, n)
            self.max_age[dead] = self.MAX_AGE + np.random.randint(0, 20, n)

        self._sync_vtk()
        return segments


# ============ TRAME STATE ============

state.tooltip_visible  = False
state.tooltip_text     = ""
state.tooltip_dir      = ""
state.tooltip_arrow_rot = 0
state.tooltip_x        = 0
state.tooltip_y        = 0
state.mouse_data       = None
state.particle_active  = True
state.map_viewport     = None
state.particle_segments = []   # flat [x0,y0,x1,y1, ...] pushed each frame

ctrl = server.controller
simulation = ParticleSimulation()


@state.change("mouse_data")
def on_mouse_move(mouse_data, **kwargs):
    if mouse_data is None:
        state.tooltip_visible = False
        return
    try:
        lat, lon, cx, cy = mouse_data
        result = lookup_wind_tooltip(lat, lon)
        if result:
            speed, direction = result
            compass = COMPASS[round(direction / 22.5) % 16]
            state.tooltip_visible   = True
            state.tooltip_text      = f"{round(speed * 2.237)} mph"
            state.tooltip_dir       = compass
            state.tooltip_arrow_rot = (direction + 180) % 360
            state.tooltip_x         = int(cx)
            state.tooltip_y         = int(cy)
        else:
            state.tooltip_visible = False
    except Exception:
        state.tooltip_visible = False


@state.change("map_viewport")
def on_viewport_change(map_viewport, **kwargs):
    if map_viewport is None:
        return
    try:
        w, h = int(map_viewport['width']), int(map_viewport['height'])
        if w < 10 or h < 10:
            return
        simulation.update_viewport(
            int(map_viewport['zoom']), map_viewport['center'][0],
            map_viewport['center'][1], w, h)
    except Exception:
        pass


_viewport_update_task = None
_map_move_paused = False


@state.change("zoom", "center")
def on_map_move(zoom, center, **kwargs):
    global _viewport_update_task, _map_move_paused
    if not simulation._initialized:
        return
    if not _map_move_paused:
        _map_move_paused = True
        state.particle_active   = False
        state.particle_segments = []
    if _viewport_update_task is not None:
        _viewport_update_task.cancel()
    _zoom, _center = int(zoom), list(center)
    async def delayed():
        global _map_move_paused
        await asyncio.sleep(0.4)
        simulation.update_viewport(_zoom, _center[0], _center[1],
                                   simulation.width, simulation.height)
        _map_move_paused = False
        with state:
            state.particle_active = True
    _viewport_update_task = asyncio.ensure_future(delayed())


# ============ ANIMATION LOOP ============

TARGET_FPS     = 20
FRAME_INTERVAL = 1.0 / TARGET_FPS


async def animation_loop():
    """Push particle segment arrays to the client each frame.

    Server does: simulate → build flat list → trame state push (~1-2ms/frame).
    Client does: receive segments → draw on canvas → trail fade (60fps rAF).
    """
    while not simulation._initialized:
        await asyncio.sleep(0.5)

    print("Particle animation started (Python sim → trame state → Canvas2D)")
    frame_count = 0
    t_start = time.time()

    while True:
        if not state.particle_active:
            await asyncio.sleep(0.1)
            continue

        t0 = time.time()

        segments = simulation.step()
        with state:
            state.particle_segments = (np.round(segments).flatten()
                                       .astype(int).tolist()
                                       if len(segments) else [])

        frame_count += 1
        if frame_count % 100 == 0:
            avg = frame_count / (time.time() - t_start)
            ms  = (time.time() - t0) * 1000
            print(f"Particles: {frame_count} frames, avg {avg:.1f} FPS, "
                  f"last {ms:.1f}ms, segs={len(segments)}")

        elapsed = time.time() - t0
        await asyncio.sleep(max(0.002, FRAME_INTERVAL - elapsed))


@server.controller.add("on_server_ready")
def start_animation(**kwargs):
    if not simulation._initialized:
        simulation.update_viewport(3, 20.0, 0.0, 1200, 800)
        print("Initialized with default viewport (1200x800, zoom 3)")
    asyncio.ensure_future(animation_loop())


# ============ TILE SERVING ============

async def serve_tile(request):
    z, x, y = request.match_info['z'], request.match_info['x'], request.match_info['y']
    path = f"./data/tiles/{z}/{x}/{y}.png"
    if os.path.exists(path):
        r = web.FileResponse(path)
        r.headers['Cache-Control'] = 'no-cache'
        return r
    return web.Response(status=404)


async def serve_border_tile(request):
    z, x, y = request.match_info['z'], request.match_info['x'], request.match_info['y']
    path = f"./data/border_tiles/{z}/{x}/{y}.png"
    if os.path.exists(path):
        r = web.FileResponse(path)
        r.headers['Cache-Control'] = 'no-cache'
        return r
    return web.Response(status=404)


@server.controller.add("on_server_bind")
def on_bind(wslink_server):
    wslink_server.app.router.add_get("/tiles/{z}/{x}/{y}.png",   serve_tile)
    wslink_server.app.router.add_get("/borders/{z}/{x}/{y}.png", serve_border_tile)


# ============ UI ============

INIT_VIEWPORT_JS = """
if(!window._vpInit){
    window._vpInit=true;
    var ct=$event.currentTarget;

    /* --- viewport info (existing) --- */
    window.setTimeout(function(){
        var el=ct?ct.querySelector('.leaflet-container'):null;
        if(el){var r=el.getBoundingClientRect();
        map_viewport={zoom:zoom,center:center,
        width:Math.round(r.width),height:Math.round(r.height)};}
    },1500);

    /* --- particle canvas setup (replaces old JS version) --- */
    (function(){
        var canvas, ctx, trail, tctx;
        function setup(){
            canvas = document.getElementById('particleCanvas');
            if(!canvas){setTimeout(setup,200);return;}
            function resize(){
                var w=canvas.offsetWidth, h=canvas.offsetHeight;
                if(w<1||h<1)return;
                canvas.width=w; canvas.height=h;
                if(trail){trail.width=w; trail.height=h;}
            }
            window.addEventListener('resize',resize);
            resize();
            ctx = canvas.getContext('2d');
            trail = document.createElement('canvas');
            trail.width=canvas.width; trail.height=canvas.height;
            tctx = trail.getContext('2d');
            requestAnimationFrame(animate);
        }
        function animate(){
            requestAnimationFrame(animate);
            if(!tctx)return;
            tctx.globalCompositeOperation='destination-in';
            tctx.fillStyle='rgba(0,0,0,0.92)';
            tctx.fillRect(0,0,trail.width,trail.height);
            tctx.globalCompositeOperation='source-over';
            var segs=window._particleSegs;
            if(segs&&segs.length>=4){
                tctx.strokeStyle='rgba(255,255,255,0.85)';
                tctx.lineWidth=1.5;
                tctx.lineCap='round';
                tctx.beginPath();
                for(var i=0;i+3<segs.length;i+=4){
                    tctx.moveTo(segs[i],segs[i+1]);
                    tctx.lineTo(segs[i+2],segs[i+3]);
                }
                tctx.stroke();
                window._particleSegs=null;
            }
            ctx.clearRect(0,0,canvas.width,canvas.height);
            ctx.drawImage(trail,0,0);
        }
        setup();
    })();
}
"""

MOUSEMOVE_JS = """
    if ($event.buttons > 0) { tooltip_visible = false; return; }
    if (!window._ttThrottle || Date.now() - window._ttThrottle > 60) {
        window._ttThrottle = Date.now();
        var tiles = $event.currentTarget.querySelectorAll('.leaflet-tile');
        for (var i = 0; i < tiles.length; i++) {
            var tile  = tiles[i];
            var src   = tile.src || tile.getAttribute('src') || '';
            var match = src.match(/\\/tiles\\/(\\d+)\\/(\\d+)\\/(\\d+)\\.png/);
            if (!match) continue;
            var tz = parseInt(match[1]), tx = parseInt(match[2]), ty = parseInt(match[3]);
            var rect  = tile.getBoundingClientRect();
            if (rect.width < 1 || rect.height < 1) continue;
            var fx = ($event.clientX - rect.left)  / rect.width;
            var fy = ($event.clientY - rect.top)   / rect.height;
            if (fx < -0.5 || fx > 1.5 || fy < -0.5 || fy > 1.5) continue;
            var n   = Math.pow(2, tz);
            var lon = (tx + fx) / n * 360 - 180;
            var lat = Math.atan(Math.sinh(Math.PI * (1 - 2*(ty+fy)/n))) * 180/Math.PI;
            mouse_data = [lat, lon, $event.clientX, $event.clientY];
            break;
        }
    }
"""

with SinglePageLayout(server) as layout:
    layout.title.set_text("Wind Speed")

    with layout.content:
        html_widgets.Style("""
            .leaflet-container { background: #1a1128 !important; }
            #particleCanvas {
                position: absolute; top: 0; left: 0;
                width: 100%; height: 100%;
                pointer-events: none; z-index: 450;
            }
            .v-container:has(.leaflet-dragging)   #particleCanvas,
            .v-container:has(.leaflet-zoom-anim)  #particleCanvas {
                display: none;
            }
        """)

        with v3.VContainer(
            fluid=True, classes="fill-height pa-0",
            style="position: relative;",
            mouseenter=INIT_VIEWPORT_JS,
            mousemove=MOUSEMOVE_JS,
            mouseleave="mouse_data = null; tooltip_visible = false",
            wheel="particle_active = false",
        ):
            with leaflet.LMap(
                zoom=("zoom", 3), center=("center", [20, 0]),
                world_copy_jump=True, max_zoom=5, min_zoom=3,
                style="height: 100%; width: 100%;",
            ):
                leaflet.LTileLayer(
                    url=("wind_url", f"/tiles/{{z}}/{{x}}/{{y}}.png?v={CACHE_BUST}"),
                    opacity=1.0, minZoom=3, maxZoom=5)
                leaflet.LTileLayer(
                    url=("border_url", f"/borders/{{z}}/{{x}}/{{y}}.png?v={CACHE_BUST}"),
                    opacity=1.0, minZoom=3, maxZoom=5)

            # Transparent canvas — client draws particles via rAF loop
            html_widgets.Canvas(id="particleCanvas")

            # Reactive bridge: Vue re-evaluates this style binding whenever
            # particle_segments changes, copying the array to window._particleSegs
            # where the rAF loop picks it up. The style itself is always display:none.
            html_widgets.Div(
                style=("(window._particleSegs = particle_segments, 'display:none')",),
            )

        # Tooltip
        html_widgets.Div(
            v_show=("tooltip_visible",),
            v_text=("tooltip_text + ' ' + tooltip_dir",),
            style=("`position:fixed; left:${tooltip_x}px; top:${tooltip_y-45}px;"
                   "transform:translateX(-50%); background:rgba(30,30,30,0.88);"
                   "color:white; padding:5px 14px; border-radius:18px;"
                   "font-size:13px; font-weight:500; pointer-events:none;"
                   "z-index:10000; white-space:nowrap;"
                   "backdrop-filter:blur(4px);"
                   "font-family:-apple-system,BlinkMacSystemFont,sans-serif;`",),
        )

        # Legend
        with v3.VSheet(color="transparent",
                       style="position:fixed; bottom:30px; left:10px; z-index:10000;"):
            with v3.VCard(color="rgba(20,15,30,0.85)", rounded="lg", elevation=0,
                          style="padding:8px 12px 6px 12px; backdrop-filter:blur(4px);"):
                with v3.VRow(no_gutters=True, align="center", classes="mb-1"):
                    v3.VCardText("mph", style="color:white; font-size:11px;"
                                 "font-weight:600; padding:0; min-width:30px;")
                    html_widgets.Div(style=(
                        "width:280px; height:14px; border-radius:3px;"
                        "background:linear-gradient(to right,"
                        "rgb(91,70,168) 0%,rgb(87,112,195) 6.25%,"
                        "rgb(95,155,207) 12.5%,rgb(113,196,201) 18.75%,"
                        "rgb(133,225,174) 25%,rgb(176,234,154) 31.25%,"
                        "rgb(228,242,145) 37.5%,rgb(245,228,134) 43.75%,"
                        "rgb(248,192,123) 50%,rgb(243,156,112) 56.25%,"
                        "rgb(231,127,105) 62.5%,rgb(216,105,99) 68.75%,"
                        "rgb(196,88,99) 75%,rgb(174,74,103) 81.25%,"
                        "rgb(155,62,106) 87.5%,rgb(138,50,105) 93.75%,"
                        "rgb(122,39,106) 100%);"
                    ))
                with v3.VRow(no_gutters=True,
                             style="margin-left:30px; width:280px;",
                             justify="space-between"):
                    for val in ["0","10","20","30","40","50","60","70","80"]:
                        v3.VCardText(val, style="color:white; font-size:10px;"
                                     "padding:0; text-align:center; min-width:0;")

if __name__ == "__main__":
    server.start()
