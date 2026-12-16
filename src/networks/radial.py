###########################################################################################
# Radial basis and cutoff
# Authors: Ilyes Batatia, Gregor Simm (MACE)
# This program is distributed under the MIT License
###########################################################################################
# Modified by: Luca Teodorescu

import numpy as np
import torch


class BesselBasis(torch.nn.Module):
    """sqrt(2/r_max) * sin(n * pi * r / r_max) / r,  n = 1..num_basis  (MACE eq. 7)."""

    def __init__(self, r_max: float, num_basis: int = 8, trainable: bool = False):
        super().__init__()
        bessel_weights = np.pi / r_max * torch.linspace(start=1.0, end=num_basis, steps=num_basis, dtype=torch.get_default_dtype())
        if trainable:
            self.bessel_weights = torch.nn.Parameter(bessel_weights)
        else:
            self.register_buffer("bessel_weights", bessel_weights)
        self.register_buffer("r_max", torch.tensor(r_max, dtype=torch.get_default_dtype()))
        self.register_buffer("prefactor", torch.tensor(np.sqrt(2.0 / r_max), dtype=torch.get_default_dtype()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [..., 1] -> [..., num_basis]
        return self.prefactor * (torch.sin(self.bessel_weights * x) / x)

    def __repr__(self):
        return f"{self.__class__.__name__}(r_max={self.r_max}, num_basis={len(self.bessel_weights)}, trainable={self.bessel_weights.requires_grad})"


class PolynomialCutoff(torch.nn.Module):
    """Smooth polynomial envelope going from 1 at r=0 to 0 at r=r_max (and 0 beyond)."""

    p: torch.Tensor
    r_max: torch.Tensor

    def __init__(self, r_max: float, p: int = 6):
        super().__init__()
        self.register_buffer("p", torch.tensor(p, dtype=torch.int))
        self.register_buffer("r_max", torch.tensor(r_max, dtype=torch.get_default_dtype()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.calculate_envelope(x, self.r_max, self.p.to(torch.int))

    @staticmethod
    def calculate_envelope(x: torch.Tensor, r_max: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        r_over_r_max = x / r_max
        envelope = (
            1.0
            - ((p + 1.0) * (p + 2.0) / 2.0) * torch.pow(r_over_r_max, p)
            + p * (p + 2.0) * torch.pow(r_over_r_max, p + 1)
            - (p * (p + 1.0) / 2) * torch.pow(r_over_r_max, p + 2)
        )
        return envelope * (x < r_max)

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p}, r_max={self.r_max})"
