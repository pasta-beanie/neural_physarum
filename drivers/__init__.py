# Optional: create a drivers directory placeholder
# (Claude Code can expand this)

"""
Place neural driver modules here.

Expected interface for any driver:

class SomeDriver:
    def update(self, dt: float) -> dict:
        # Must return at least:
        # {
        #   "rate": float,          # 0–2 typical
        #   "deposit": float,
        #   "sense_dist": float,
        #   "move_angle": float,
        # }
        ...
"""
