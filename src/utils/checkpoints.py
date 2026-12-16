"""Load checkpoints written by Luca_T_code (``scripts/train.py``)."""

import torch
import torch.nn as nn


def load_luca_checkpoint(network: nn.Module, path: str) -> dict:
    """Load the weights of a Luca_T ``best_model_epoch_*.pt`` into an ``EquivariantNetwork``.

    The parameter names are identical, so this is a strict ``load_state_dict``. Luca_T checkpoints
    carry no target statistics: in a ``SEModule`` they come from the training set (``fit``) or from a
    Lightning checkpoint.

    Returns the rest of the checkpoint (epoch, test_loss, test_correlations).
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    network.load_state_dict(ckpt.pop("model_state_dict"))
    return ckpt
