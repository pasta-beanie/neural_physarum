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
  python neural_physarum.py --help          # all options

Controls (in window):
  - Mouse: add food attractant (click)
  - Space: pause/resume
  - R: reset
  - F: toggle closed-loop feedback
  - Esc: quit
"""

import argparse
import os
import taichi as ti
import math
import time

from closed_loop import ClosedLoopController, TrailStats
from osc_bridge import OSCBridge
from drivers import SyntheticNeuralDriver, OrganoidDriver

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ti.init(arch=ti.gpu)  # Automatically uses CUDA on RTX 4070 or Metal on Mac

PARTICLE_N = 500_000          # Scale up on RTX 4070; reduce if needed on Mac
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

# ---------------------------------------------------------------------------
# Fields
# ---------------------------------------------------------------------------
grid = ti.field(dtype=ti.f32, shape=(2, GRID_SIZE, GRID_SIZE))
position = ti.Vector.field(2, dtype=ti.f32, shape=PARTICLE_N)
heading = ti.field(dtype=ti.f32, shape=PARTICLE_N)
phase = ti.field(dtype=ti.i32, shape=())

# Modulation parameters (updated from CPU each frame)
deposit_strength = ti.field(dtype=ti.f32, shape=())
sense_dist = ti.field(dtype=ti.f32, shape=())
move_angle = ti.field(dtype=ti.f32, shape=())

# Optional food attractant field (mouse clicks)
food = ti.field(dtype=ti.f32, shape=(GRID_SIZE, GRID_SIZE))

# RGB image shown in the window (written by render_trail)
display = ti.Vector.field(3, dtype=ti.f32, shape=(GRID_SIZE, GRID_SIZE))

# Trail statistics (reduced on the GPU, read back as two scalars per frame)
trail_sum = ti.field(dtype=ti.f32, shape=())
occupied_cells = ti.field(dtype=ti.i32, shape=())

# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@ti.kernel
def init_agents():
    for i in range(PARTICLE_N):
        position[i] = ti.Vector([ti.random(), ti.random()]) * GRID_SIZE
        heading[i] = ti.random() * 2 * math.pi

@ti.kernel
def init_grid():
    for I in ti.grouped(grid):
        grid[I] = 0.0
    for I in ti.grouped(food):
        food[I] = 0.0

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
def step():
    p = phase[None]
    np_ = 1 - p
    dep = deposit_strength[None]
    sdist = sense_dist[None]
    mang = move_angle[None]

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

        # Deposit
        ix = int(new_pos[0])
        iy = int(new_pos[1])
        grid[np_, ix, iy] += dep

        position[i] = new_pos
        heading[i] = ang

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
    """Parallel reduction over the displayed trail buffer.

    Taichi turns the `+=` on a scalar field inside a top-level loop into an
    efficient GPU reduction, so this costs well under a millisecond at 1024^2.
    """
    trail_sum[None] = 0.0
    occupied_cells[None] = 0
    p = phase[None]
    for i, j in ti.ndrange(GRID_SIZE, GRID_SIZE):
        v = grid[p, i, j]
        trail_sum[None] += v
        if v > threshold:
            occupied_cells[None] += 1

@ti.kernel
def render_trail():
    """Same tone mapping as before (x0.8, clamp to 1), as grayscale RGB."""
    p = phase[None]
    for i, j in display:
        v = ti.min(grid[p, i, j] * 0.8, 1.0)
        display[i, j] = ti.Vector([v, v, v])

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
    ap.add_argument("--driver", choices=["synthetic", "organoid"], default="synthetic",
                    help="neural source (organoid replays --data; falls back to synthetic)")
    ap.add_argument("--data", help="spike file for the organoid driver (.csv/.npz/.h5)")
    ap.add_argument("--speed", type=float, default=1.0, help="organoid playback speed")
    ap.add_argument("--open-loop", action="store_true",
                    help="start with closed-loop feedback off (toggle with F)")
    ap.add_argument("--gain", type=float, default=FEEDBACK_GAIN,
                    help="closed-loop gain; negative gives runaway positive feedback")
    ap.add_argument("--osc", action="store_true", help="send OSC to TouchDesigner")
    ap.add_argument("--osc-host", default="127.0.0.1")
    ap.add_argument("--osc-port", type=int, default=7000)
    ap.add_argument("--osc-hz", type=float, default=60.0, help="max OSC send rate")
    # Unattended / timed runs (see tools/run_timed.py)
    ap.add_argument("--headless", action="store_true",
                    help="no window; use with --seconds (keyboard/mouse controls unavailable)")
    ap.add_argument("--seconds", type=float, default=None,
                    help="exit cleanly after N seconds of simulated (unpaused) run time")
    ap.add_argument("--record", metavar="DIR", default=None,
                    help="save frames as PNG into DIR")
    ap.add_argument("--record-every", type=int, default=10, metavar="K",
                    help="with --record, save every K-th simulated frame (default 10)")
    ap.add_argument("--fixed-dt", type=float, default=None, metavar="SECONDS",
                    help="simulated seconds per step; default 1/60 when --headless or "
                         "--record, else wall clock. 0 forces wall clock.")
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

def main():
    args = parse_args()

    # Headless runs skip the window entirely (no per-frame image upload either);
    # frames are only rendered when they are being recorded.
    gui = None if args.headless else ti.GUI(
        "Neural-Modulated Physarum", res=(GRID_SIZE, GRID_SIZE), fast_gui=True)
    if args.record:
        os.makedirs(args.record, exist_ok=True)
    init_agents()
    init_grid()
    phase[None] = 0

    if args.driver == "organoid":
        driver = OrganoidDriver(args.data, speed=args.speed)
    else:
        driver = SyntheticNeuralDriver()
    loop = ClosedLoopController(gain=args.gain)
    loop.enabled = not args.open_loop
    osc = OSCBridge(args.osc_host, args.osc_port, args.osc_hz) if args.osc else None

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

    print("Neural-Modulated Physarum")
    print(f"Agents: {PARTICLE_N:,} | Grid: {GRID_SIZE}x{GRID_SIZE}"
          + (" | headless" if args.headless else ""))
    print(f"Closed loop: {'on' if loop.enabled else 'off'} (gain {loop.gain})")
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
            sim_time += dt
            sim_frames += 1
            # Update neural modulation
            mod = driver.update(dt)
            deposit_strength[None] = mod["deposit"]
            sense_dist[None] = mod["sense_dist"]
            move_angle[None] = mod["move_angle"]

            # Simulate
            step()

            # Closed loop: measure the trail, bias the driver for next frame.
            # (One frame of lag is fine: the trail itself integrates over seconds.)
            stats = read_trail_stats()
            fb = loop.update(stats, dt)
            driver.set_feedback(fb.burst_prob_scale, fb.baseline_offset)

            if osc is not None:
                osc.send_frame(mod, stats, fb, loop.enabled, PARTICLE_N)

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
            ti.tools.imwrite(display, os.path.join(args.record, f"frame_{sim_frames:06d}.png"))
            saved += 1
        if gui is not None:
            gui.set_image(display)
            gui.show()

        if args.seconds is not None and sim_time >= args.seconds:
            running = False

    wall = time.time() - run_start
    print(f"Run summary: {sim_time:.1f} s simulated | {sim_frames} frames | "
          f"mean {sim_frames / wall if wall > 0 else 0:.1f} fps | {saved} frames saved")
    print("Done.")

if __name__ == "__main__":
    main()
