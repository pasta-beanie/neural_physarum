"""
Neural drivers.

Every driver has the same interface, so neural_physarum.py never needs to
change when the data source does:

class SomeDriver:
    def update(self, dt: float) -> dict:
        # Must return at least:
        # {
        #   "rate": float,          # 0–2 typical, ~0.5 at rest
        #   "deposit": float,       # use modulation.rate_to_params(rate)
        #   "sense_dist": float,
        #   "move_angle": float,
        # }
        # Optional: "burst", "synchrony", "source"
        ...

    def set_feedback(self, burst_prob_scale: float = 1.0, baseline_offset: float = 0.0):
        # Closed-loop hook (see closed_loop.py). Defaults must mean "no change".
        ...
"""

from .synthetic_driver import SyntheticNeuralDriver

__all__ = ["SyntheticNeuralDriver", "OrganoidDriver"]


def __getattr__(name):
    # Lazy import so `python -m drivers.organoid_driver` doesn't import the
    # module twice (which triggers a runpy RuntimeWarning).
    if name == "OrganoidDriver":
        from .organoid_driver import OrganoidDriver
        return OrganoidDriver
    raise AttributeError(name)
