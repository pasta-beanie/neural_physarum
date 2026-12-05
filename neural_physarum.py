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
  python neural_physarum.py --help          # all options

Controls (in window):
  - Mouse: add food attractant (click)
  - Space: pause/resume
  - R: reset
  - F: toggle closed-loop feedback
  - Esc: quit
"""

import argparse
import taichi as ti
import numpy as np
import math
import time

from closed_loop import ClosedLoopController, TrailStats
from osc_bridge import OSCBridge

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

# Neural modulation ranges
DEPOSIT_RANGE = (0.3, 2.5)
SENSE_DIST_RANGE = (2.0, 12.0)
MOVE_ANGLE_RANGE = (0.05 * math.pi, 0.4 * math.pi)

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
# Synthetic Neural Driver
# ---------------------------------------------------------------------------
class SyntheticNeuralDriver:
    """Mimics organoid population rate with slow oscillations + occasional bursts.

    Closed-loop hook: `set_feedback()` lets an external controller scale the
    burst probability and shift the baseline rate, analogous to stimulating a
    culture based on what its output is doing. With the defaults (scale 1,
    offset 0) behaviour is identical to the open-loop driver.
    """
    BURST_PROB = 0.08

    def __init__(self):
        self.t = 0.0
        self.burst_timer = 0.0
        self.burst_strength = 0.0
        self.burst_prob_scale = 1.0
        self.baseline_offset = 0.0

    def set_feedback(self, burst_prob_scale: float = 1.0, baseline_offset: float = 0.0):
        self.burst_prob_scale = burst_prob_scale
        self.baseline_offset = baseline_offset

    def update(self, dt: float) -> dict:
        self.t += dt
        # Baseline slow oscillation (theta-like), shifted by feedback
        base = 0.5 + self.baseline_offset + 0.3 * math.sin(self.t * 0.4)
        # Occasional bursts
        self.burst_timer -= dt
        if self.burst_timer <= 0:
            burst_prob = min(self.BURST_PROB * self.burst_prob_scale, 1.0)
            if np.random.rand() < burst_prob:
                self.burst_strength = np.random.uniform(0.6, 1.5)
                self.burst_timer = np.random.uniform(1.5, 4.0)
            else:
                self.burst_timer = np.random.uniform(0.5, 2.0)
        # Decay burst
        self.burst_strength *= 0.95
        rate = np.clip(base + self.burst_strength, 0.0, 2.0)

        # Map rate to parameters
        deposit = DEPOSIT_RANGE[0] + rate * (DEPOSIT_RANGE[1] - DEPOSIT_RANGE[0]) * 0.7
        sense = SENSE_DIST_RANGE[0] + (1.0 - rate * 0.4) * (SENSE_DIST_RANGE[1] - SENSE_DIST_RANGE[0]) * 0.5
        turn = MOVE_ANGLE_RANGE[0] + rate * 0.3 * (MOVE_ANGLE_RANGE[1] - MOVE_ANGLE_RANGE[0])

        return {
            "rate": rate,
            "deposit": deposit,
            "sense_dist": sense,
            "move_angle": turn,
            "burst": self.burst_strength,
        }

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Neural-modulated Physarum simulation")
    ap.add_argument("--open-loop", action="store_true",
                    help="start with closed-loop feedback off (toggle with F)")
    ap.add_argument("--gain", type=float, default=FEEDBACK_GAIN,
                    help="closed-loop gain; negative gives runaway positive feedback")
    ap.add_argument("--osc", action="store_true", help="send OSC to TouchDesigner")
    ap.add_argument("--osc-host", default="127.0.0.1")
    ap.add_argument("--osc-port", type=int, default=7000)
    ap.add_argument("--osc-hz", type=float, default=60.0, help="max OSC send rate")
    return ap.parse_args()

def main():
    args = parse_args()

    gui = ti.GUI("Neural-Modulated Physarum", res=(GRID_SIZE, GRID_SIZE), fast_gui=True)
    init_agents()
    init_grid()
    phase[None] = 0

    driver = SyntheticNeuralDriver()
    loop = ClosedLoopController(gain=args.gain)
    loop.enabled = not args.open_loop
    osc = OSCBridge(args.osc_host, args.osc_port, args.osc_hz) if args.osc else None

    paused = False
    last_time = time.time()
    last_print = last_time
    frames = 0

    print("Neural-Modulated Physarum")
    print(f"Agents: {PARTICLE_N:,} | Grid: {GRID_SIZE}x{GRID_SIZE}")
    print(f"Closed loop: {'on' if loop.enabled else 'off'} (gain {loop.gain})")
    print("Click to add food | Space: pause | R: reset | F: feedback | Esc: quit")

    while gui.running:
        now = time.time()
        dt = now - last_time
        last_time = now

        # Events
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

            # Print a status line every 2 seconds
            frames += 1
            if now - last_print >= 2.0:
                fps = frames / (now - last_print)
                frames = 0
                last_print = now
                print(f"{fps:5.1f} fps | rate {mod['rate']:.2f} | deposit {mod['deposit']:.2f} | "
                      f"density {stats.mean_density:.2f} | occupancy {stats.occupancy:.2f} | "
                      f"loop err {fb.error:+.2f} burst x{fb.burst_prob_scale:.2f}")

        # Render trail: tone-map on the GPU and blit the vector field directly.
        # (fast_gui only accepts a ti.Vector.field, and this also avoids copying
        # both 4 MB grid buffers to the CPU every frame.)
        render_trail()
        gui.set_image(display)
        gui.show()

    print("Done.")

if __name__ == "__main__":
    main()
