"""SE(3)-equivariant GNN (plain ``nn.Module``, no Lightning code in here).

Parameter names and module creation order are those of ``eqnet.model.EquivariantNetwork``
(Luca_T_code), so a given seed gives the same initial weights and checkpoints of the original
code load with ``load_state_dict`` (see ``utils.checkpoints``).

Architecture (L = num_layers):

    h_in  = BN_0( [one_hot(type), E_pot, delta_r_cage] )         (pre-norm of the node input)
    x_1   = Conv_0(h_in)
    x_l+1 = x_l + Conv_l( [h_in , BN_l(x_l)] )                   (l = 1..L-1, residual + skip-input)
    out   = Linear_type( [scalars(x_L), |vectors(x_L)|] )        (one linear readout per particle type)
"""

import e3nn.nn as enn
import e3nn.o3 as o3
import torch
import torch.nn as nn

from networks.blocks import EquiConvLayer, NodeEncoding, RadialEncodingBlock, ShEncodingBlock


class EquivariantNetwork(nn.Module):
    def __init__(
        self,
        irreps_sh: str,
        irreps_hiddens: list[str],
        num_radial_basis: int,
        edge_cutoff: float,
        MLPsize: list[int],
        num_particle_types: int,
        num_targets: int,
        dropout_p: float = 0.0,
        batchnorm: bool = True,
        skip_conn: bool = True,
        include_potential: bool = False,
        include_cage_size: bool = False,
        bn_momentum: float = 0.5,
    ):
        super().__init__()
        self.irreps_in = o3.Irreps(f"{num_particle_types}x0e")
        self.irreps_sh = o3.Irreps(irreps_sh)
        self.irreps_hiddens = [o3.Irreps(ir) for ir in irreps_hiddens]
        self.num_particle_types = num_particle_types
        self.num_layers = len(self.irreps_hiddens)
        self.ntargets = num_targets

        self.dropout_p = dropout_p
        self.batchnorm = batchnorm
        self.skip_conn = skip_conn
        self.include_potential = include_potential
        self.include_cage_size = include_cage_size

        # Extra scalar node inputs. The irreps are deliberately NOT simplified ("2x0e+1x0e",
        # not "3x0e"): the 'uvu' tensor product orders its weights per irreps block.
        if self.include_potential:
            self.irreps_in = self.irreps_in + o3.Irreps("1x0e")
        if self.include_cage_size:
            self.irreps_in = self.irreps_in + o3.Irreps("1x0e")

        # Every layer >0 receives [node input, previous hidden] when skip_conn
        if self.skip_conn:
            self.irreps_hiddens_sc = [self.irreps_in + irr for irr in self.irreps_hiddens]
        else:
            self.irreps_hiddens_sc = self.irreps_hiddens
        for irr in self.irreps_hiddens:
            assert irr[0].ir.l == 0 and irr[0].ir.p == 1, f"hidden irreps must start with the scalars (0e), got {irr}"
        self.nb_hidden_scalars = [o3.Irreps(str(irr[0])).num_irreps for irr in self.irreps_hiddens]
        self.irreps_per_layer_in = [self.irreps_in] + self.irreps_hiddens_sc[:-1]
        self.irreps_per_layer_out = self.irreps_hiddens

        # Edge / node embeddings (no trainable weights)
        self.radial_encoding_layer = RadialEncodingBlock(r_max=edge_cutoff, num_bessel=num_radial_basis)
        self.sh_encoding_layer = ShEncodingBlock(irreps_sh)
        self.node_encoding_layer = NodeEncoding(num_particle_types)

        # Interaction layers (+ pre-norms). Creation order matters for seed reproducibility.
        self.conv_layers = nn.ModuleList()
        self.norm_pre = nn.ModuleDict()
        for i in range(self.num_layers):
            self.conv_layers.append(
                EquiConvLayer(
                    irreps_in=self.irreps_per_layer_in[i],
                    irreps_sh=self.irreps_sh,
                    irreps_out=self.irreps_per_layer_out[i],
                    num_rad_basis=num_radial_basis,
                    MLPsize=MLPsize,
                    dropout_p=dropout_p,
                    bn_momentum=bn_momentum,
                )
            )
            if self.batchnorm:
                # layer 0 normalizes the raw node input; layer i>0 normalizes the previous hidden
                # state before it is concatenated with the (normalized) node input.
                pre_irreps = self.irreps_in if i == 0 else self.irreps_per_layer_out[i - 1]
                self.norm_pre[str(i)] = enn.BatchNorm(pre_irreps, momentum=bn_momentum)

        # Readout: invariant features = scalars + norms of every non-scalar channel
        self.outNorm = o3.Norm(self.irreps_hiddens[-1][1:], squared=False)
        self.readout_per_type = nn.ModuleList(
            [nn.Linear(self.irreps_hiddens[-1].num_irreps, self.ntargets) for _ in range(num_particle_types)]
        )

    def forward(self, graph) -> torch.Tensor:
        edge_vec = graph.edge_attr.float()
        edge_index = graph.edge_index

        edge_lengths = edge_vec.norm(dim=1, keepdim=True)
        edge_sh = self.sh_encoding_layer(edge_vec)
        edge_radial = self.radial_encoding_layer(edge_lengths)

        node_input = self.node_encoding_layer(graph.x)
        if self.include_potential:
            node_input = torch.cat((node_input, graph.e_pot.float()), dim=-1)
        if self.include_cage_size:
            node_input = torch.cat((node_input, graph.delta_r_cage.float()), dim=-1)

        if self.batchnorm:
            node_input = self.norm_pre["0"](node_input)

        if self.skip_conn:
            # detached copy, as in the original code: BN_0's affine parameters only get
            # gradients through layer 0, not through the skip inputs of later layers.
            node_copy = node_input.detach().clone()

        x = None
        for i in range(self.num_layers):
            if i == 0:
                h = node_input
            else:
                h = self.norm_pre[str(i)](x) if self.batchnorm else x
                if self.skip_conn:
                    h = torch.cat((node_copy, h), dim=-1)

            update = self.conv_layers[i](h, edge_index, edge_sh, edge_radial)

            if i > 0 and self.irreps_per_layer_out[i] == self.irreps_per_layer_out[i - 1]:
                x = x + update
            else:
                x = update

        # Invariant readout (assumes irreps ordered [scalars, l=1, l=2, ...])
        n_s = self.nb_hidden_scalars[-1]
        x = torch.cat((x[:, :n_s], self.outNorm(x[:, n_s:])), dim=-1)

        # One linear decoder per particle type
        particle_types = graph.x[:, 0].long()
        output = torch.zeros(x.shape[0], self.ntargets, device=x.device)
        for t in range(self.num_particle_types):
            mask = particle_types == t
            output[mask, :] = self.readout_per_type[t](x[mask, :])
        return output.float()
