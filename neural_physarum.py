"""
Neural-Modulated Physarum Simulation (Taichi)
Inspired by Simulacra Naturae — organoid-driven self-organizing agents.

Features:
- GPU-accelerated Physarum agents (runs on RTX 4070 CUDA or Mac Metal)
- Synthetic neural driver mimicking organoid bursting / population rate
- Real-time modulation of deposit, sensor distance, and turn angle
- Live trail visualization
- Structured for later loading of real public organoid spike data
- Closed-loop feedback: trail density biases the neural driver (closed_loop.py)
- Optional OSC output for TouchDesigner (osc_bridge.py, needs python-osc)

Usage:
  pip install taichi numpy
  python neural_physarum.py                 # closed loop on, no OSC
  python neural_physarum.py --osc           # also stream to TouchDesigner
  python neural_physarum.py --open-loop     # original open-loop behaviour
  python neural_physarum.py --driver organoid --data spikes.csv   # replay recorded spikes
  python neural_physarum.py --score scores/organoid_piece.json    # the fixed-seed piece
  python neural_physarum.py --help          # all options

Controls (in window):
  - Mouse: add food attractant (click)
  - Space: pause/resume
  - R: reset
  - F: toggle closed-loop feedback
  - Esc: quit
"""

import argparse
import json
import os
import sys
import taichi as ti
import math
import time

import numpy as np

from closed_loop import ClosedLoopController, TrailStats
from osc_bridge import OSCBridge
from drivers import SyntheticNeuralDriver, OrganoidDriver
from frame_writer import FrameWriter

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEFAULT_AGENTS = 500_000      # Scale up on RTX 4070; reduce if needed on Mac


def load_score(path):
    """Read a score file (JSON). See scores/organoid_piece.json for the format:
    {"seed": int, "seconds": float, "agents": int, "args": {cli option: value},
     "events": [{"t": seconds, "loop": "open"|"closed", "seek": playback_s}, ...]}
    """
    with open(path, encoding="utf-8") as f:
        score = json.load(f)
    score.setdefault("args", {})
    score.setdefault("events", [])
    score["events"] = sorted(score["events"], key=lambda e: float(e["t"]))
    return score


def _preparse():
    """Options needed before ti.init / field allocation: --seed, --agents, --score.

    Field sizes are fixed at import, so the agent count (and the random seed,
    which ti.init takes) must be known first. A score can supply both; command
    line values win.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--seed", type=int, default=None)
    pre.add_argument("--agents", type=int, default=None)
    pre.add_argument("--score", default=None)
    known, _ = pre.parse_known_args(sys.argv[1:])
    score = load_score(known.score) if known.score else None
    seed = known.seed if known.seed is not None else (score or {}).get("seed")
    agents = known.agents or (score or {}).get("agents") or DEFAULT_AGENTS
    return seed, int(agents), score


SEED, PARTICLE_N, SCORE = _preparse()
if SEED is not None:
    # Seeds Taichi's per-thread RNG (agent init, random turns, tethering) and
    # numpy (synthetic driver). GPU float atomics still add deposits in a
    # varying order, so runs match closely but not bit for bit (PROGRESS M4).
    ti.init(arch=ti.gpu, random_seed=SEED)
    np.random.seed(SEED)
else:
    ti.init(arch=ti.gpu)  # Automatically uses CUDA on RTX 4070 or Metal on Mac

GRID_SIZE = 1024
SENSE_ANGLE = 0.3 * math.pi
SENSE_DIST_BASE = 5.0
EVAPORATION = 0.97
MOVE_STEP = 1.8
MOVE_ANGLE_BASE = 0.15 * math.pi
DEPOSIT_BASE = 1.0

# Neural modulation ranges live in modulation.py (shared by all drivers)

# Closed-loop feedback
OCCUPANCY_THRESHOLD = 1.0     # trail value above which a cell counts as "occupied"
FEEDBACK_GAIN = 1.5           # >0 stabilising, <0 runaway; see closed_loop.py

# Per-unit identity (M2): each recorded unit owns a group of agents, tethered
# near the unit's position on the recording array. Its spikes boost that group's
# deposit and light an "activity glow" layer. Inactive without unit data, so the
# default synthetic run is unchanged.
MAX_UNITS = 512               # field capacity; more units are folded modulo
UNIT_ACT_DECAY = 0.90         # per-step decay of a unit's activity envelope (~160 ms at 60 fps)
UNIT_GAIN = 3.0               # deposit multiplier at full unit activity: dep * (1 + gain)
TETHER_PROB = 0.0015          # per-step chance an agent respawns at home (~11 s mean life);
                              # higher keeps groups local but turns networks into clouds
HOME_SIGMA = 0.035            # scatter of an agent's home around its unit (fraction of grid)
GLOW_DECAY = 0.80             # per-step decay of the glow layer (fast: shows "now")
GLOW_SCALE = 0.35             # glow value -> display brightness
TONE_REF = 150.0              # "piece" look: trail value that maps to full brightness (log)

# Deposits and glow are accumulated as fixed-point integers. Float atomic adds
# from many agents into one cell land in a different order on every run, and
# the trail amplifies those last-bit differences, so a seeded run could not be
# reproduced. Integer addition is exact in any order. 1/1024 resolution; a cell
# would need >100k agents in one step to overflow.
FIXED_SCALE = 1024.0

# ---------------------------------------------------------------------------
# Fields
# ---------------------------------------------------------------------------
grid = ti.field(dtype=ti.f32, shape=(2, GRID_SIZE, GRID_SIZE))
position = ti.Vector.field(2, dtype=ti.f32, shape=PARTICLE_N)
heading = ti.field(dtype=ti.f32, shape=PARTICLE_N)
phase = ti.field(dtype=ti.i32, shape=())

# Modulation parameters (deposit, sense distance, turn angle) are passed to
# step() as kernel arguments each frame. Writing them into 0-D fields instead
# cost one extra kernel launch each (~70 us on Windows/CUDA), ~0.2 ms a frame.

# Optional food attractant field (mouse clicks)
food = ti.field(dtype=ti.f32, shape=(GRID_SIZE, GRID_SIZE))

# RGB image shown in the window (written by render_trail)
display = ti.Vector.field(3, dtype=ti.f32, shape=(GRID_SIZE, GRID_SIZE))

# Per-unit identity
agent_unit = ti.field(dtype=ti.i32, shape=PARTICLE_N)          # -1 = no unit
unit_pos = ti.Vector.field(2, dtype=ti.f32, shape=MAX_UNITS)  # 0..1 grid coords
unit_counts = ti.field(dtype=ti.f32, shape=MAX_UNITS)         # uploaded each frame
unit_act = ti.field(dtype=ti.f32, shape=MAX_UNITS)            # decaying envelope
glow = ti.field(dtype=ti.f32, shape=(GRID_SIZE, GRID_SIZE))
dep_acc = ti.field(dtype=ti.i32, shape=(GRID_SIZE, GRID_SIZE))   # fixed-point deposits this step
glow_acc = ti.field(dtype=ti.i32, shape=(GRID_SIZE, GRID_SIZE))  # fixed-point glow this step
n_units = ti.field(dtype=ti.i32, shape=())
tether_prob = ti.field(dtype=ti.f32, shape=())
unit_gain = ti.field(dtype=ti.f32, shape=())
look = ti.field(dtype=ti.i32, shape=())                       # 0 classic, 1 piece

# Trail statistics, read back as two scalars per frame (two scalar reads
# measured faster than one to_numpy() of a small field; M2 notes in PROGRESS.md).
# Summed per column, then serially over columns, in a fixed order, so the
# closed loop sees bit-identical values on every run with the same seed.
trail_sum = ti.field(dtype=ti.f32, shape=())
occupied_cells = ti.field(dtype=ti.i32, shape=())
col_sum = ti.field(dtype=ti.f32, shape=GRID_SIZE)
col_occ = ti.field(dtype=ti.i32, shape=GRID_SIZE)

# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@ti.func
def home_position(u):
    """Random point near unit u's site (wrapped onto the torus)."""
    p = (unit_pos[u] + ti.Vector([ti.randn(), ti.randn()]) * HOME_SIGMA) * GRID_SIZE
    return ti.Vector([p[0] % GRID_SIZE, p[1] % GRID_SIZE])

@ti.kernel
def init_agents():
    nu = n_units[None]
    for i in range(PARTICLE_N):
        if nu > 0:
            # Agents are dealt to units round-robin: ~PARTICLE_N / n_units each
            u = i % nu
            agent_unit[i] = u
            position[i] = home_position(u)
        else:
            agent_unit[i] = -1
            position[i] = ti.Vector([ti.random(), ti.random()]) * GRID_SIZE
        heading[i] = ti.random() * 2 * math.pi

@ti.kernel
def init_grid():
    for I in ti.grouped(grid):
        grid[I] = 0.0
    for I in ti.grouped(food):
        food[I] = 0.0
    for I in ti.grouped(glow):
        glow[I] = 0.0
        dep_acc[I] = 0
        glow_acc[I] = 0
    for u in unit_act:
        unit_act[u] = 0.0

@ti.func
def sense(pos, angle, dist):
    """Sample trail at a given offset angle and distance."""
    offset = ti.Vector([ti.cos(angle), ti.sin(angle)]) * dist
    sample_pos = pos + offset
    # Wrap around
    sample_pos[0] = sample_pos[0] % GRID_SIZE
    sample_pos[1] = sample_pos[1] % GRID_SIZE
    # Bilinear-ish sample (simple nearest for speed)
    ix = int(sample_pos[0])
    iy = int(sample_pos[1])
    return grid[phase[None], ix, iy] + food[ix, iy] * 2.0

@ti.kernel
def step(dep: ti.f32, sdist: ti.f32, mang: ti.f32):
    p = phase[None]
    np_ = 1 - p
    nu = n_units[None]
    tp = tether_prob[None]
    ug = unit_gain[None]

    # Unit activity envelopes: decay, then add this frame's spikes. Counts are
    # cleared after use, so the CPU only uploads on frames that have spikes
    # (each upload costs ~0.2 ms of CPU, comparable to a whole step).
    for u in range(nu):
        unit_act[u] = unit_act[u] * UNIT_ACT_DECAY + unit_counts[u]
        unit_counts[u] = 0.0

    for i in range(PARTICLE_N):
        pos = position[i]
        ang = heading[i]

        # Sense left, center, right
        left = sense(pos, ang - SENSE_ANGLE, sdist)
        center = sense(pos, ang, sdist)
        right = sense(pos, ang + SENSE_ANGLE, sdist)

        # Decide turn
        if center > left and center > right:
            # Go straight
            pass
        elif left > right:
            ang -= mang
        elif right > left:
            ang += mang
        else:
            # Random turn when equal
            ang += (ti.random() - 0.5) * mang * 2

        # Move
        new_pos = pos + ti.Vector([ti.cos(ang), ti.sin(ang)]) * MOVE_STEP
        new_pos[0] = new_pos[0] % GRID_SIZE
        new_pos[1] = new_pos[1] % GRID_SIZE

        # Per-unit identity: this agent's unit scales its deposit and lights
        # the glow layer; tethering occasionally returns it to its unit's site.
        dep_i = dep
        act = 0.0
        u = agent_unit[i]
        if u >= 0:
            act = ti.tanh(unit_act[u])          # soft 0..1, no hard cap
            dep_i = dep * (1.0 + ug * act)
            if ti.random() < tp:
                new_pos = home_position(u)
                ang = ti.random() * 2 * math.pi

        # Deposit
        ix = int(new_pos[0])
        iy = int(new_pos[1])
        ti.atomic_add(dep_acc[ix, iy], ti.cast(dep_i * FIXED_SCALE + 0.5, ti.i32))
        if act > 0.001:
            ti.atomic_add(glow_acc[ix, iy], ti.cast(act * FIXED_SCALE + 0.5, ti.i32))

        position[i] = new_pos
        heading[i] = ang

    # Fold this step's fixed-point deposits into the trail buffer
    for i, j in ti.ndrange(GRID_SIZE, GRID_SIZE):
        grid[np_, i, j] += dep_acc[i, j] / FIXED_SCALE
        dep_acc[i, j] = 0

    # Diffuse + evaporate into the other buffer
    for i, j in ti.ndrange(GRID_SIZE, GRID_SIZE):
        # Simple 3x3 blur + evaporation
        total = 0.0
        for di in ti.static(range(-1, 2)):
            for dj in ti.static(range(-1, 2)):
                ni = (i + di) % GRID_SIZE
                nj = (j + dj) % GRID_SIZE
                total += grid[np_, ni, nj]
        grid[p, i, j] = (total / 9.0) * EVAPORATION
        glow[i, j] = (glow[i, j] + glow_acc[i, j] / FIXED_SCALE) * GLOW_DECAY
        glow_acc[i, j] = 0

    phase[None] = np_

@ti.kernel
def add_food(x: ti.i32, y: ti.i32, amount: ti.f32):
    # Paint a small blob
    for i in range(-8, 9):
        for j in range(-8, 9):
            nx = (x + i) % GRID_SIZE
            ny = (y + j) % GRID_SIZE
            dist2 = i * i + j * j
            if dist2 < 64:
                food[nx, ny] += amount * ti.exp(-dist2 * 0.05)

@ti.kernel
def compute_trail_stats(threshold: ti.f32):
    """Deterministic reduction over the displayed trail buffer.

    One thread per column sums it serially (inner loops are serial in Taichi),
    then one thread adds the columns in order. A parallel `+=` reduction is
    faster but adds in a varying order, so the float sum differed in the last
    bits from run to run and the closed loop amplified it.
    """
    p = phase[None]
    for j in range(GRID_SIZE):
        s = 0.0
        c = 0
        for i in range(GRID_SIZE):
            v = grid[p, i, j]
            s += v
            if v > threshold:
                c += 1
        col_sum[j] = s
        col_occ[j] = c
    ti.loop_config(serialize=True)
    for _ in range(1):
        total = 0.0
        count = 0
        for j in range(GRID_SIZE):
            total += col_sum[j]
            count += col_occ[j]
        trail_sum[None] = total
        occupied_cells[None] = count

@ti.kernel
def render_trail():
    """Tone-map the trail and add the unit-activity glow.

    classic (look 0): trail x0.8 clamped, grayscale; identical to before when
        there is no unit data (glow stays 0).
    piece (look 1): log tone map so dense trail keeps structure instead of
        saturating to white, cool trail colour, warm glow where units fire.
    """
    p = phase[None]
    lk = look[None]
    for i, j in display:
        t = grid[p, i, j]
        # Soft halo: average the glow over a sparse 5x5 cross so thin active
        # veins read as lit regions (render-time only; the sim is unaffected).
        gs = glow[i, j] * 2.0
        for k in ti.static([-2, 2]):
            gs += glow[(i + k) % GRID_SIZE, j] + glow[i, (j + k) % GRID_SIZE]
        g = ti.min(gs / 6.0 * GLOW_SCALE * 1.5, 1.0)
        warm = ti.Vector([1.0, 0.55, 0.18])
        if lk == 0:
            v = ti.min(t * 0.8, 1.0)
            display[i, j] = ti.min(ti.Vector([v, v, v]) + g * warm, 1.0)
        else:
            # Blend (not add) the glow over the trail, so firing regions turn
            # warm instead of washing out to white where the trail is bright.
            v = ti.min(ti.log(1.0 + t) / ti.log(1.0 + TONE_REF), 1.0)
            cool = ti.Vector([0.55, 0.68, 0.92])
            display[i, j] = (1.0 - g) * v * cool + g * warm

def read_trail_stats() -> TrailStats:
    compute_trail_stats(OCCUPANCY_THRESHOLD)
    n_cells = GRID_SIZE * GRID_SIZE
    return TrailStats(
        mean_density=float(trail_sum[None]) / n_cells,
        occupancy=float(occupied_cells[None]) / n_cells,
    )

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Neural-modulated Physarum simulation")
    ap.add_argument("--score", default=None, metavar="FILE",
                    help="JSON score: seed, length, options and timed events (loop on/off, seek)")
    ap.add_argument("--seed", type=int, default=None, help="random seed (Taichi + numpy)")
    ap.add_argument("--agents", type=int, default=DEFAULT_AGENTS,
                    help=f"number of agents (default {DEFAULT_AGENTS:,})")
    ap.add_argument("--driver", choices=["synthetic", "organoid"], default="synthetic",
                    help="neural source (organoid replays --data; falls back to synthetic)")
    ap.add_argument("--data", help="spike file for the organoid driver (.csv/.npz/.h5)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="organoid playback speed; below 1 stretches time (0.5 = half speed)")
    ap.add_argument("--look", choices=["classic", "piece"], default="classic",
                    help="classic: original grayscale; piece: log tone map + coloured unit glow")
    ap.add_argument("--tether", type=float, default=None,
                    help=f"per-step respawn chance at a unit's site (default {TETHER_PROB} "
                         "with unit data, 0 otherwise)")
    ap.add_argument("--unit-gain", type=float, default=UNIT_GAIN,
                    help="deposit boost of a unit's agents at full activity")
    ap.add_argument("--open-loop", action="store_true",
                    help="start with closed-loop feedback off (toggle with F)")
    ap.add_argument("--gain", type=float, default=FEEDBACK_GAIN,
                    help="closed-loop gain; negative gives runaway positive feedback")
    ap.add_argument("--osc", action="store_true", help="send OSC to TouchDesigner")
    ap.add_argument("--osc-host", default="127.0.0.1")
    ap.add_argument("--osc-port", type=int, default=7000)
    ap.add_argument("--osc-hz", type=float, default=60.0, help="max OSC send rate")
    ap.add_argument("--realtime", action="store_true",
                    help="pace simulated time to the wall clock (for headless live OSC)")
    # Unattended / timed runs (see tools/run_timed.py)
    ap.add_argument("--headless", action="store_true",
                    help="no window; use with --seconds (keyboard/mouse controls unavailable)")
    ap.add_argument("--seconds", type=float, default=None,
                    help="exit cleanly after N seconds of simulated (unpaused) run time")
    ap.add_argument("--record", metavar="DIR", default=None,
                    help="save frames as PNG into DIR")
    ap.add_argument("--record-every", type=int, default=10, metavar="K",
                    help="with --record, save every K-th simulated frame (default 10)")
    ap.add_argument("--log-frames", metavar="FILE.npz", default=None,
                    help="save per-step activity (unit drive, trail stats, loop state) "
                         "for tools/sonify.py")
    ap.add_argument("--fixed-dt", type=float, default=None, metavar="SECONDS",
                    help="simulated seconds per step; default 1/60 when --headless or "
                         "--record, else wall clock. 0 forces wall clock.")
    if SCORE is not None:
        # Score options become defaults; anything on the command line still wins
        ap.set_defaults(**{k.replace("-", "_"): v for k, v in SCORE["args"].items()})
        if "seconds" in SCORE:
            ap.set_defaults(seconds=float(SCORE["seconds"]))
    args = ap.parse_args()
    if args.headless and args.seconds is None:
        ap.error("--headless needs --seconds so the run always ends")
    # Agents move MOVE_STEP per *step*, while the driver and closed loop think in
    # seconds. In the window the step rate is ~60 fps, so 1 s ~ 60 steps. Headless
    # runs far faster, so with wall-clock dt the trail would evolve ~26x more per
    # simulated second than in the live piece. A fixed dt keeps them in step:
    # one step = one 60 fps video frame = 1/60 s for the driver.
    if args.fixed_dt is None:
        args.fixed_dt = 1.0 / 60.0 if (args.headless or args.record) else 0.0
    return args

def apply_event(ev, loop, driver, sim_time):
    """Apply one score event: switch the closed loop, seek the recording."""
    msg = []
    if "loop" in ev:
        loop.enabled = ev["loop"] == "closed"
        msg.append(f"loop {'closed' if loop.enabled else 'open'}")
    if "seek" in ev and getattr(driver, "fallback", None) is None and hasattr(driver, "loop_s"):
        driver.t = float(ev["seek"]) % driver.loop_s
        msg.append(f"seek recording to {driver.t:.1f} s")
    print(f"[score] t={sim_time:.2f} s: " + (", ".join(msg) if msg else "no-op"))


def main():
    args = parse_args()

    # Headless runs skip the window entirely (no per-frame image upload either);
    # frames are only rendered when they are being recorded.
    gui = None if args.headless else ti.GUI(
        "Neural-Modulated Physarum", res=(GRID_SIZE, GRID_SIZE), fast_gui=True)
    writer = None
    if args.record:
        os.makedirs(args.record, exist_ok=True)
        writer = FrameWriter()   # PNG encoding on background threads

    if args.driver == "organoid":
        driver = OrganoidDriver(args.data, speed=args.speed)
    else:
        driver = SyntheticNeuralDriver()

    # Per-unit identity: upload unit sites before agents are dealt to units
    nu = min(getattr(driver, "n_units", 0), MAX_UNITS)
    unit_buf = np.zeros(MAX_UNITS, dtype=np.float32)   # reused every frame
    if nu > 0:
        pos = getattr(driver, "unit_positions", None)
        if pos is None:  # units without array positions: spread them out
            pos = np.random.default_rng(0).uniform(0.1, 0.9, size=(nu, 2))
        site_buf = np.zeros((MAX_UNITS, 2), dtype=np.float32)
        site_buf[:nu] = pos[:nu]
        unit_pos.from_numpy(site_buf)
        if driver.n_units > MAX_UNITS:
            print(f"[units] {driver.n_units} units > {MAX_UNITS}; extra units folded modulo")
    n_units[None] = nu
    tether_prob[None] = (args.tether if args.tether is not None else TETHER_PROB) if nu > 0 else 0.0
    unit_gain[None] = args.unit_gain
    look[None] = 1 if args.look == "piece" else 0

    init_agents()
    init_grid()
    phase[None] = 0

    loop = ClosedLoopController(gain=args.gain)
    loop.enabled = not args.open_loop
    osc = OSCBridge(args.osc_host, args.osc_port, args.osc_hz) if args.osc else None

    # Per-step activity log (--log-frames): what the agents were driven by and
    # what the trail did, one row per simulated step. Small: ~0.5 KB a step.
    log = {"t": [], "unit_drive": [], "density": [], "occupancy": [], "rate": [],
           "burst": [], "loop": []} if args.log_frames else None

    # Score events, applied in time order as simulated time passes them
    events = list(SCORE["events"]) if SCORE is not None else []
    next_event = 0

    paused = False
    running = True
    last_time = time.time()
    last_print = last_time
    last_print_sim = 0.0
    frames = 0
    sim_time = 0.0       # simulated (unpaused) seconds, for --seconds
    sim_frames = 0       # simulated frames, for --record-every and the summary
    saved = 0
    run_start = last_time
    last_lag_warn = 0.0
    rt_start = None      # --realtime reference, set after the first frame

    print("Neural-Modulated Physarum")
    print(f"Agents: {PARTICLE_N:,} | Grid: {GRID_SIZE}x{GRID_SIZE}"
          + (" | headless" if args.headless else ""))
    print(f"Closed loop: {'on' if loop.enabled else 'off'} (gain {loop.gain})")
    if SCORE is not None:
        print(f"Score: {args.score} | seed {SEED} | {len(events)} events")
    elif SEED is not None:
        print(f"Seed: {SEED}")
    if nu > 0:
        print(f"Units: {nu} groups of ~{PARTICLE_N // nu:,} agents | tether {tether_prob[None]:g}/step | "
              f"unit gain {unit_gain[None]:g} | look {args.look}")
    print("Time step: " + (f"fixed {args.fixed_dt:.5f} s/step ({1 / args.fixed_dt:.0f} steps per simulated s)"
                           if args.fixed_dt > 0 else "wall clock"))
    if args.seconds is not None:
        print(f"Timed run: {args.seconds:g} s"
              + (f" | recording every {args.record_every} frames to {args.record}" if args.record else ""))
    if gui is not None:
        print("Click to add food | Space: pause | R: reset | F: feedback | Esc: quit")

    while running and (gui is None or gui.running):
        now = time.time()
        # Simulated time per step: fixed (deterministic, matches video frames)
        # or wall clock (live window). fps below is always measured in wall time.
        dt = args.fixed_dt if args.fixed_dt > 0 else now - last_time
        last_time = now

        # Events (windowed mode only)
        if gui is not None:
            for e in gui.get_events(gui.PRESS):
                if e.key == gui.ESCAPE:
                    gui.running = False
                elif e.key == gui.SPACE:
                    paused = not paused
                elif e.key == 'r':
                    init_agents()
                    init_grid()
                    loop.reset()
                elif e.key == 'f':
                    loop.enabled = not loop.enabled
                    print(f"Closed loop: {'on' if loop.enabled else 'off'}")

            if gui.is_pressed(gui.LMB):
                mx, my = gui.get_cursor_pos()
                add_food(int(mx * GRID_SIZE), int(my * GRID_SIZE), 5.0)

        if not paused:
            # Score events due at the start of this step
            while next_event < len(events) and sim_time >= float(events[next_event]["t"]) - 1e-9:
                apply_event(events[next_event], loop, driver, sim_time)
                next_event += 1
            sim_time += dt
            sim_frames += 1
            # Update neural modulation
            mod = driver.update(dt)

            # Per-unit spikes this frame -> GPU (the only per-unit CPU work).
            # The closed loop scales how strongly they drive their agent groups.
            if nu > 0 and mod["unit_counts"].any():
                counts = mod["unit_counts"] * mod.get("unit_drive_scale", 1.0)
                if len(counts) > MAX_UNITS:
                    counts = np.bincount(np.arange(len(counts)) % MAX_UNITS,
                                         weights=counts, minlength=MAX_UNITS)
                unit_buf[:nu] = counts[:nu]
                unit_counts.from_numpy(unit_buf)

            # Simulate
            step(mod["deposit"], mod["sense_dist"], mod["move_angle"])

            # Closed loop: measure the trail, bias the driver for next frame.
            # (One frame of lag is fine: the trail itself integrates over seconds.)
            stats = read_trail_stats()
            fb = loop.update(stats, dt)
            driver.set_feedback(fb.burst_prob_scale, fb.baseline_offset)

            if osc is not None:
                osc.send_frame(mod, stats, fb, loop.enabled, PARTICLE_N, sim_time)

            if log is not None:
                drive = np.zeros(nu, dtype=np.float32)
                if nu > 0:
                    drive[:] = (mod["unit_counts"] * mod.get("unit_drive_scale", 1.0))[:nu]
                log["t"].append(sim_time)
                log["unit_drive"].append(drive)
                log["density"].append(stats.mean_density)
                log["occupancy"].append(stats.occupancy)
                log["rate"].append(mod["rate"])
                log["burst"].append(mod.get("burst", 0.0))
                log["loop"].append(loop.enabled)

            # Print a status line every 2 simulated seconds (fps in wall time)
            frames += 1
            if sim_time - last_print_sim >= 2.0:
                fps = frames / max(now - last_print, 1e-9)
                frames = 0
                last_print = now
                last_print_sim = sim_time
                print(f"{fps:5.1f} fps | rate {mod['rate']:.2f} | burst {mod.get('burst', 0.0):.2f} | "
                      f"sync {mod.get('synchrony', 0.0):.2f} | deposit {mod['deposit']:.2f} | "
                      f"density {stats.mean_density:.2f} | occupancy {stats.occupancy:.2f} | "
                      f"loop err {fb.error:+.2f} burst x{fb.burst_prob_scale:.2f}")

        # Render trail: tone-map on the GPU and blit the vector field directly.
        # (fast_gui only accepts a ti.Vector.field, and this also avoids copying
        # both 4 MB grid buffers to the CPU every frame.)
        record_now = (args.record and not paused and sim_frames % args.record_every == 0)
        if gui is not None or record_now:
            render_trail()
        if record_now:
            writer.submit(os.path.join(args.record, f"frame_{sim_frames:06d}.png"), display.to_numpy())
            saved += 1
        if gui is not None:
            gui.set_image(display)
            gui.show()

        if args.seconds is not None and sim_time >= args.seconds:
            running = False

        # --realtime: keep simulated time in step with the wall clock (headless
        # runs are otherwise far faster than real time), e.g. for live OSC.
        if args.realtime and not paused:
            # The clock starts after the first frame, which JIT-compiles the
            # kernels (~0.2 s) before anything has been sent. Lag after that is
            # a real dropped frame and is reported.
            if rt_start is None:
                rt_start = time.time() - sim_time
            ahead = sim_time - (time.time() - rt_start)
            if ahead > 0:
                time.sleep(ahead)
            elif ahead < -0.1 and time.time() - last_lag_warn > 1.0:
                # The sim can't keep up with real time: frames reach OSC late.
                print(f"[realtime] WARNING dropped frames: {-ahead * 1000:.0f} ms behind real time")
                last_lag_warn = time.time()

    if osc is not None:
        osc.close()
    if writer is not None:
        writer.close()          # wait for the last frames to reach disk
    if log is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_frames)), exist_ok=True)
        sites = getattr(driver, "unit_positions", None)
        np.savez_compressed(
            args.log_frames,
            **{k: np.asarray(v, dtype=np.float32) for k, v in log.items()},
            unit_pos=np.asarray(sites if sites is not None else np.zeros((0, 2)), dtype=np.float32),
            unit_act_decay=UNIT_ACT_DECAY, dt=args.fixed_dt, agents=PARTICLE_N)
        print(f"Activity log: {len(log['t'])} steps -> {args.log_frames}")
    wall = time.time() - run_start
    print(f"Run summary: {sim_time:.1f} s simulated | {sim_frames} frames | "
          f"mean {sim_frames / wall if wall > 0 else 0:.1f} fps | {saved} frames saved")
    print("Done.")

if __name__ == "__main__":
    main()
