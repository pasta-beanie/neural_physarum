"""
Mapping from neural features -> Physarum agent parameters.

Shared by every driver so a real-data driver produces parameters on exactly the
same scale as the synthetic one. Drivers compute *features* (rate, burst,
synchrony); this module decides what those features *do* to the agents.

Generative intent of the current mapping:
  - Higher rate  -> heavier deposit   (activity leaves stronger traces)
  - Higher rate  -> shorter sensing   (agents react locally, more turbulent)
  - Higher rate  -> sharper turns     (more agitated motion)
"""

import math

# Neural modulation ranges
DEPOSIT_RANGE = (0.3, 2.5)
SENSE_DIST_RANGE = (2.0, 12.0)
MOVE_ANGLE_RANGE = (0.05 * math.pi, 0.4 * math.pi)


def rate_to_params(rate: float) -> dict:
    """Map a population rate (0..2, ~0.5 at rest) to agent parameters.

    Identical to the mapping originally inside SyntheticNeuralDriver.update().
    """
    deposit = DEPOSIT_RANGE[0] + rate * (DEPOSIT_RANGE[1] - DEPOSIT_RANGE[0]) * 0.7
    sense = SENSE_DIST_RANGE[0] + (1.0 - rate * 0.4) * (SENSE_DIST_RANGE[1] - SENSE_DIST_RANGE[0]) * 0.5
    turn = MOVE_ANGLE_RANGE[0] + rate * 0.3 * (MOVE_ANGLE_RANGE[1] - MOVE_ANGLE_RANGE[0])
    return {"deposit": deposit, "sense_dist": sense, "move_angle": turn}
