"""Small helpers shared by the data and training code."""

import logging

import torch


def resolve_time_indices(listTimesIdx: int, target_indices: list[int] | None) -> list[int]:
    """Time indices (columns of the raw targets) the network regresses to.

    ``target_indices`` if given, otherwise the first ``listTimesIdx`` times.
    """
    return list(target_indices) if target_indices else list(range(listTimesIdx))


def compute_target_statistics(dataset, type_particles: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-particle-type mean / std of every target column.

    Returns:
        mean, std: tensors [type_particles, n_targets]
    """
    all_y, all_x = [], []
    for data in dataset:
        all_y.append(data.y)
        all_x.append(data.x[:, 0])
    all_y = torch.cat(all_y, dim=0)
    all_x = torch.cat(all_x, dim=0)

    mean, std = [], []
    for ptype in range(type_particles):
        mask = all_x == ptype
        mean.append(all_y[mask].mean(dim=0))
        std.append(all_y[mask].std(dim=0).clamp(min=1e-6))
        logging.info(f"Type {ptype}: mean={mean[-1].mean():.6f}, std={std[-1].mean():.6f}")
    return torch.stack(mean), torch.stack(std)
