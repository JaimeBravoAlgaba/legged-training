"""Shared validation and vectorized sampling of body-frame commands."""
from __future__ import annotations

import math

MODES = ("combined", "longitudinal", "lateral", "rotation", "stand")
AXES = ("vx_range", "vy_range", "wz_range")


def mixture_weights(scenario: dict) -> tuple[float, ...] | None:
    mixture = scenario.get("command_mixture")
    if mixture is None:
        return None
    if not isinstance(mixture, dict) or set(mixture) != set(MODES):
        raise ValueError("command_mixture must define " + ", ".join(MODES))
    weights = tuple(float(mixture[key]) for key in MODES)
    if any(not math.isfinite(v) or v < 0 for v in weights) or not math.isclose(sum(weights), 1., abs_tol=1e-6):
        raise ValueError("command_mixture probabilities must be nonnegative and sum to 1")
    for key in AXES:
        low, high = map(float, scenario[key])
        if not (math.isfinite(low) and math.isfinite(high) and low <= 0 <= high):
            raise ValueError(f"Mixed commands require {key} to include zero")
    return weights


def apply_mixture(commands, draws, weights):
    """Categorical sampling without CPU transfer. Inputs are torch tensors."""
    if weights is None:
        return commands
    import torch
    cumulative = 0.0
    # combined=0, longitudinal=1, lateral=2, rotation=3, stand=4.
    mode = draws.new_zeros(draws.shape, dtype=torch.long)
    for probability in weights[:-1]:
        cumulative += probability
        mode += (draws >= cumulative).long()
    for axis in range(3):
        commands[:, axis] *= (mode == 0) | (mode == axis + 1)
    return commands
