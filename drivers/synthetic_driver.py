"""Synthetic neural driver: slow oscillation + random bursts (no data needed)."""

import math

import numpy as np

from modulation import rate_to_params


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
        rate = float(np.clip(base + self.burst_strength, 0.0, 2.0))

        return {
            "rate": rate,
            **rate_to_params(rate),
            "burst": self.burst_strength,
        }
