"""Building blocks of the SE(3)-equivariant GNN (NequIP-like, no MACE product basis)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from torch_geometric.nn import MessagePassing

from networks.radial import BesselBasis, PolynomialCutoff


class RadialEncodingBlock(nn.Module):
    """Edge length -> Bessel basis multiplied by a smooth polynomial cutoff.

    Input  : edge lengths [n_edges, 1]
    Output : [n_edges, num_bessel]
    """

    def __init__(self, r_max: float, num_bessel: int, num_polynomial_cutoff: int = 6):
        super().__init__()
        self.bessel_fn = BesselBasis(r_max=r_max, num_basis=num_bessel)
        self.cutoff_fn = PolynomialCutoff(r_max=r_max, p=num_polynomial_cutoff)
        self.out_dim = num_bessel

    def forward(self, edge_lengths: torch.Tensor) -> torch.Tensor:
        cutoff = self.cutoff_fn(edge_lengths)  # [n_edges, 1]
        radial = self.bessel_fn(edge_lengths)  # [n_edges, n_basis]
        return radial * cutoff


class ShEncodingBlock(nn.Module):
    """Edge vector -> real spherical harmonics (component normalization)."""

    def __init__(self, irreps_sh):
        super().__init__()
        self.irreps_sh = irreps_sh

    def forward(self, edge_vec: torch.Tensor) -> torch.Tensor:
        return o3.spherical_harmonics(self.irreps_sh, edge_vec, normalize=True, normalization="component")


class NodeEncoding(nn.Module):
    """Particle type {0,1,...} -> one-hot float vector.

    The number of types is given explicitly (the original code inferred it from the
    largest type present in the first batch it saw).
    """

    def __init__(self, num_types: int):
        super().__init__()
        self.num_types = num_types

    def forward(self, node_feat: torch.Tensor) -> torch.Tensor:
        return F.one_hot(node_feat[:, 0].to(torch.int64), self.num_types).float()


class EdgeWeightMLP(nn.Module):
    """Radial MLP producing the per-edge tensor-product weights.

    Hidden layers are Linear -> BatchNorm1d -> Dropout -> ReLU; the last layer is a plain Linear.
    """

    def __init__(self, layers_size_list: list[int], dropout_p: float = 0.0, bn_momentum: float = 0.5):
        super().__init__()
        layers = []
        n_linear = len(layers_size_list) - 1
        for i, (s1, s2) in enumerate(zip(layers_size_list, layers_size_list[1:], strict=False)):
            layers.append(nn.Linear(s1, s2))
            if i != n_linear - 1:
                layers.append(nn.BatchNorm1d(s2, momentum=bn_momentum))
                layers.append(nn.Dropout(dropout_p))
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, edge_feats: torch.Tensor) -> torch.Tensor:
        return self.network(edge_feats)


class EquiConvLayer(MessagePassing):
    """Equivariant convolution (NequIP-style, no channel mixing in the TP).

        m_ij = TP_uvu( h_j , Y(r_ij) ; w = MLP(RBF(|r_ij|)) )
        h_i' = Linear( sum_j m_ij )

    Args:
        irreps_in: input node irreps
        irreps_sh: spherical-harmonics irreps of the edges
        irreps_out: output node irreps
        num_rad_basis: number of radial basis functions (input size of the radial MLP)
        MLPsize: hidden sizes of the radial MLP
        dropout_p: dropout inside the radial MLP
        bn_momentum: momentum of the BatchNorm1d inside the radial MLP
    """

    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_sh: o3.Irreps,
        irreps_out: o3.Irreps,
        num_rad_basis: int,
        MLPsize: list[int] | None = None,
        dropout_p: float = 0.0,
        bn_momentum: float = 0.5,
    ):
        super().__init__(aggr="add")
        if MLPsize is None:
            MLPsize = [16]
        self.MLPsize = MLPsize
        self.irreps_in = irreps_in
        self.irreps_sh = irreps_sh
        self.irreps_out = irreps_out
        self.dropout_p = dropout_p
        self.num_rad_basis = num_rad_basis

        self.prepare_tensor_product(self.irreps_in, self.irreps_sh, self.irreps_out)
        self.lin = o3.Linear(
            irreps_in=self.irreps_product.simplify(),
            irreps_out=self.irreps_out,
            internal_weights=True,
            shared_weights=True,
        )
        self.list_size_layers = [self.num_rad_basis] + list(MLPsize) + [self.tensor_product.weight_numel]
        self.edge_mlp = EdgeWeightMLP(self.list_size_layers, dropout_p, bn_momentum)

    def prepare_tensor_product(self, in1_irreps: o3.Irreps, in2_irreps: o3.Irreps, out_irreps: o3.Irreps) -> o3.TensorProduct:
        """'uvu' tensor product keeping only the output irreps present in out_irreps."""
        irreps_product_list = []
        instructions = []
        allowed = {ir for _, ir in out_irreps}

        for i, (mul, ir_in1) in enumerate(in1_irreps):
            for j, (_, ir_in2) in enumerate(in2_irreps):
                for ir_out in ir_in1 * ir_in2:
                    if ir_out in allowed:
                        k = len(irreps_product_list)
                        irreps_product_list.append((mul, ir_out))
                        instructions.append((i, j, k, "uvu", True))

        irreps_product = o3.Irreps(irreps_product_list)
        irreps_product, permutation, _ = irreps_product.sort()
        instructions = [(i1, i2, permutation[i_out], mode, train) for (i1, i2, i_out, mode, train) in instructions]

        self.tensor_product = o3.TensorProduct(
            in1_irreps,
            in2_irreps,
            irreps_product,
            instructions,
            internal_weights=False,
            shared_weights=False,
        )
        self.irreps_product = irreps_product
        return self.tensor_product

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_sh: torch.Tensor, edge_radial: torch.Tensor) -> torch.Tensor:
        return self.propagate(edge_index, x=x, edge_sh=edge_sh, edge_radial=edge_radial)

    def message(self, x_j: torch.Tensor, edge_sh: torch.Tensor, edge_radial: torch.Tensor) -> torch.Tensor:
        weights = self.edge_mlp(edge_radial)
        return self.tensor_product(x_j, edge_sh, weights)

    def update(self, aggr_out: torch.Tensor) -> torch.Tensor:
        return self.lin(aggr_out)
