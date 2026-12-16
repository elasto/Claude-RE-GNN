"""Evaluation metrics."""

import numpy as np
import torch
from scipy.stats import pearsonr


def pearson_per_type(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    types: torch.Tensor,
    time_indices: list[int],
    type_particles: int = 2,
) -> dict[str, float]:
    """Pearson r per time index and particle type, pooled over all particles of all configurations.

    Keys are ``t_{time}_type_{ptype}``; 0.0 when a column is constant or has < 2 particles.
    """
    pred_np = predictions.detach().cpu().numpy()
    target_np = targets.detach().cpu().numpy()
    types = types.flatten().cpu().numpy()
    correlations = {}
    for col, t in enumerate(time_indices):
        for ptype in range(type_particles):
            mask = types == ptype
            p, y = pred_np[mask, col], target_np[mask, col]
            if len(p) > 1 and np.std(p) > 0 and np.std(y) > 0:
                correlations[f"t_{t}_type_{ptype}"] = float(pearsonr(p, y)[0])
            else:
                correlations[f"t_{t}_type_{ptype}"] = 0.0
    return correlations
