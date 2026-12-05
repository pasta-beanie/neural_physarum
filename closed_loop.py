"""
Closed-loop feedback: trail statistics -> neural driver.

Idea
----
In a real organoid closed-loop rig, the culture's activity drives an output,
and some measurement of that output is fed back as stimulation. Here the
"output" is the Physarum trail field, and the feedback is a homeostatic
signal that biases the synthetic driver:

    trail denser than usual  ->  fewer bursts, lower baseline rate
    trail sparser than usual ->  more bursts, higher baseline rate

Because neural rate drives deposit strength, this forms a negative-feedback
loop (deposit -> density -> rate -> deposit). The loop has lag (the trail
integrates over seconds), so instead of settling flat it tends to produce slow
breathing / relaxation oscillations, which is the interesting part visually.
A negative `gain` flips it into positive feedback (runaway bursting).

Scale-free setpoint
-------------------
Absolute trail values depend on PARTICLE_N, GRID_SIZE, deposit range and
evaporation, so a hard-coded target would break whenever the config changes.
Instead the controller compares a fast average of density against a slow
average of itself: "dense" means "denser than the recent past". Pass
`target_density` to pin an absolute setpoint instead.

This module is pure Python (no Taichi) so it can be unit-tested and reused
with any driver that exposes `set_feedback(burst_prob_scale, baseline_offset)`.
The per-cell reduction that produces the statistics lives in a Taichi kernel
in neural_physarum.py (`compute_trail_stats`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class TrailStats:
    """Summary of the trail field for one frame."""
    mean_density: float   # mean trail value per cell (raw units)
    occupancy: float      # fraction of cells above the occupancy threshold, 0..1


@dataclass
class FeedbackSignal:
    """What the controller asks the driver to do this frame."""
    error: float              # relative density error (+ = denser than setpoint)
    burst_prob_scale: float   # multiplies the driver's burst probability
    baseline_offset: float    # added to the driver's baseline rate


def _ema_alpha(dt: float, tau: float) -> float:
    """Frame-rate independent smoothing coefficient for an exponential average."""
    if tau <= 0:
        return 1.0
    return 1.0 - math.exp(-dt / tau)


class ClosedLoopController:
    """Homeostatic controller mapping trail density to driver bias.

    Args:
        gain: Feedback strength. 0 disables the effect, positive values give
            negative (stabilising) feedback, negative values positive feedback.
        fast_tau: Seconds of smoothing on the measured density (removes
            frame-to-frame jitter).
        slow_tau: Seconds of smoothing for the adaptive setpoint. Longer means
            the system "remembers" its typical density for longer.
        target_density: Optional fixed setpoint in raw trail units. If given,
            the adaptive slow average is ignored.
        burst_scale_range: Clamp for the burst probability multiplier.
        max_baseline_offset: Clamp for the baseline rate shift (rate units).
        warmup: Seconds before feedback engages, so the empty initial grid
            does not register as "very sparse" and trigger a burst storm.
    """

    def __init__(
        self,
        gain: float = 1.5,
        fast_tau: float = 0.5,
        slow_tau: float = 20.0,
        target_density: float | None = None,
        burst_scale_range: tuple[float, float] = (0.2, 4.0),
        max_baseline_offset: float = 0.25,
        warmup: float = 3.0,
    ):
        self.gain = gain
        self.fast_tau = fast_tau
        self.slow_tau = slow_tau
        self.target_density = target_density
        self.burst_scale_range = burst_scale_range
        self.max_baseline_offset = max_baseline_offset
        self.warmup = warmup
        self.enabled = True
        self.reset()

    def reset(self) -> None:
        """Forget history (call after the simulation is reset)."""
        self.fast = None
        self.slow = None
        self.elapsed = 0.0
        self.last = FeedbackSignal(0.0, 1.0, 0.0)

    def update(self, stats: TrailStats, dt: float) -> FeedbackSignal:
        """Ingest this frame's stats and return the bias for the driver."""
        x = stats.mean_density
        self.elapsed += dt

        if self.fast is None:
            self.fast = self.slow = x
        else:
            self.fast += _ema_alpha(dt, self.fast_tau) * (x - self.fast)
            if self.elapsed < self.warmup:
                # While the trail is still building up from empty, let the
                # setpoint track it directly; otherwise the slow average lags
                # far behind and feedback starts with a huge spurious error.
                self.slow = self.fast
            else:
                self.slow += _ema_alpha(dt, self.slow_tau) * (x - self.slow)

        setpoint = self.target_density if self.target_density is not None else self.slow

        if not self.enabled or self.elapsed < self.warmup or setpoint <= 1e-6:
            self.last = FeedbackSignal(0.0, 1.0, 0.0)
            return self.last

        # Relative error: +0.2 means "20% denser than the setpoint".
        error = (self.fast - setpoint) / setpoint
        drive = -self.gain * error  # + = excite the driver, - = calm it

        # Exponential mapping keeps the multiplier positive and symmetric in
        # log space: drive=+1 -> e (more bursts), drive=-1 -> 1/e (fewer).
        lo, hi = self.burst_scale_range
        burst_scale = min(max(math.exp(drive), lo), hi)

        # tanh gives a smooth, bounded baseline shift.
        baseline = self.max_baseline_offset * math.tanh(drive)

        self.last = FeedbackSignal(error, burst_scale, baseline)
        return self.last
