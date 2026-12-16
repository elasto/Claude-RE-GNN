"""LightningModule wrapping the SE(3)-equivariant GNN."""

import logging
from typing import Any, Optional

import lightning as L
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch_geometric.data import Data

from networks.equivariant_network import EquivariantNetwork
from utils.metrics import pearson_per_type
from utils.targets import compute_target_statistics, resolve_time_indices


class SEModule(L.LightningModule):
    """SE(3)-equivariant network trained to predict per-particle mobilities.

    Targets are normalised per particle type with the mean / std of the training set (stored as
    buffers, hence saved in the checkpoints). The loss is the MSE on the normalised targets.
    Validation: dataloader 0 = test files (``val_loss``, model selection), dataloader 1 = training
    files in eval mode (``train_eval_loss``). Pearson correlations per time and particle type are
    logged as ``{val,train_eval,test}_pearson_type{p}_t{t}``.

    Args:
        number_channels: channels of every irrep of the hidden layers
        max_l: hidden irreps are ``number_channels x (0e + 1e + ... + max_l e)``
        se_conv_blocks: number of equivariant convolution layers
        sh_lmax: maximum degree of the edge spherical harmonics
        readout: 'lin_A+B' = invariant features -> one linear layer per particle type
        number_RB: number of Bessel radial basis functions
        end_RB: cutoff of the radial basis (and of its polynomial envelope)
        BN: e3nn BatchNorm before every layer
        bn_momentum: momentum of all the BatchNorms
        MLPsize: hidden sizes of the radial MLPs
        dropout_p: dropout inside the radial MLPs
        e_pot_node_feat: potential energy as extra scalar node feature
        deltaR_node_feat: cage size as extra scalar node feature
        skip_input: feed the node input to every layer
        lr, beta1, beta2, weight_decay: Adam
        scheduler_gamma: lr factor at every milestone
        scheduler_milestones: milestones as fractions of ``max_epochs``
        type_particles: number of particle types
        listTimesIdx, target_indices: regression targets, see ``utils.targets.resolve_time_indices``
        max_epochs: linked to ``trainer.max_epochs`` (scheduler milestones)
    """

    def __init__(
        self,
        number_channels: int = 8,
        max_l: int = 3,
        se_conv_blocks: int = 8,
        sh_lmax: int = 3,
        readout: str = "lin_A+B",
        number_RB: int = 10,
        end_RB: float = 2.0,
        BN: bool = True,
        bn_momentum: float = 0.5,
        MLPsize: list[int] = [16],
        dropout_p: float = 0.3,
        e_pot_node_feat: bool = True,
        deltaR_node_feat: bool = False,
        skip_input: bool = True,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = 0.0,
        scheduler_gamma: float = 0.5,
        scheduler_milestones: list[float] = [0.1, 0.2],
        type_particles: int = 2,
        listTimesIdx: int = 10,
        target_indices: Optional[list[int]] = None,
        max_epochs: int = 100,
    ) -> None:
        super().__init__()
        if readout != "lin_A+B":
            raise NotImplementedError(f"readout={readout!r}: only 'lin_A+B' is implemented")
        self.save_hyperparameters()

        self.time_indices = resolve_time_indices(listTimesIdx, target_indices)
        self.type_particles = type_particles

        irreps_hidden = "+".join(f"{number_channels}x{degree}e" for degree in range(max_l + 1))
        irreps_sh = "+".join(f"1x{degree}e" for degree in range(sh_lmax + 1))
        # Built here (not in setup) so that the seed set by the CLI fixes the initial weights.
        self.network = EquivariantNetwork(
            irreps_sh=irreps_sh,
            irreps_hiddens=[irreps_hidden] * se_conv_blocks,
            num_radial_basis=number_RB,
            edge_cutoff=end_RB,
            MLPsize=list(MLPsize),
            num_particle_types=type_particles,
            num_targets=len(self.time_indices),
            dropout_p=dropout_p,
            batchnorm=BN,
            skip_conn=skip_input,
            include_potential=e_pot_node_feat,
            include_cage_size=deltaR_node_feat,
            bn_momentum=bn_momentum,
        )
        logging.info(f"Parameters: {sum(p.numel() for p in self.network.parameters()):,}")

        # Target statistics per particle type, filled from the training set in setup('fit')
        self.register_buffer("y_mean", torch.zeros(type_particles, len(self.time_indices)))
        self.register_buffer("y_std", torch.ones(type_particles, len(self.time_indices)))

        self._eval_buffers: dict[str, dict[str, list[torch.Tensor]]] = {}

    # ------------------------------------------------------------------ setup
    def setup(self, stage: Optional[str] = None) -> None:
        datamodule = self.trainer.datamodule
        if datamodule is not None and datamodule.r_c < self.hparams.end_RB:
            logging.warning(f"Graph cutoff r_c={datamodule.r_c} is smaller than the radial basis cutoff end_RB={self.hparams.end_RB}")
        if stage == "fit":
            logging.info(f"Computing target statistics from {len(datamodule.train_dataset)} training samples")
            y_mean, y_std = compute_target_statistics(datamodule.train_dataset, self.type_particles)
            self.y_mean.copy_(y_mean)
            self.y_std.copy_(y_std)

    # ---------------------------------------------------------------- forward
    def forward(self, graph: Data) -> torch.Tensor:
        return self.network(graph)

    def normalize_targets(self, graph: Data) -> torch.Tensor:
        y = torch.zeros_like(graph.y)
        for ptype in range(self.type_particles):
            mask = graph.x[:, 0] == ptype
            y[mask] = (graph.y[mask] - self.y_mean[ptype]) / self.y_std[ptype]
        return y.float()

    # ------------------------------------------------------------------ steps
    def training_step(self, batch: Data, batch_idx: int) -> Optional[torch.Tensor]:
        pred = self(batch)
        if torch.isnan(pred).any():
            logging.warning(f"[epoch {self.current_epoch + 1}] NaN in predictions, skipping this batch")
            return None  # Lightning skips the optimizer step
        loss = F.mse_loss(pred, self.normalize_targets(batch))
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch.num_graphs)
        return loss

    def _eval_step(self, batch: Data, name: str) -> None:
        pred = self(batch)
        if torch.isnan(pred).any():
            logging.warning(f"NaN in predictions during evaluation ({name})")
        loss = F.mse_loss(pred, self.normalize_targets(batch))
        self.log(f"{name}_loss", loss, on_step=False, on_epoch=True, prog_bar=True, add_dataloader_idx=False, batch_size=batch.num_graphs)

        buffers = self._eval_buffers.setdefault(name, {"pred": [], "target": [], "types": []})
        buffers["pred"].append(pred.detach().cpu())
        buffers["target"].append(batch.y.cpu())
        buffers["types"].append(batch.x.cpu())

    def _log_pearson(self) -> None:
        ref = 6 if 6 in self.time_indices else self.time_indices[0]
        for name, buffers in self._eval_buffers.items():
            corr = pearson_per_type(
                torch.cat(buffers["pred"]), torch.cat(buffers["target"]), torch.cat(buffers["types"]),
                self.time_indices, self.type_particles,
            )
            for key, value in corr.items():
                ptype, t = key.split("_type_")[1], key.split("_")[1]
                self.log(
                    f"{name}_pearson_type{ptype}_t{t}", value,
                    on_step=False, on_epoch=True, prog_bar=(ptype == "0" and int(t) == ref), add_dataloader_idx=False,
                )
        self._eval_buffers.clear()

    def validation_step(self, batch: Data, batch_idx: int, dataloader_idx: int = 0) -> None:
        self._eval_step(batch, "val" if dataloader_idx == 0 else "train_eval")

    def on_validation_epoch_end(self) -> None:
        self._log_pearson()

    def test_step(self, batch: Data, batch_idx: int) -> None:
        self._eval_step(batch, "test")

    def on_test_epoch_end(self) -> None:
        self._log_pearson()

    # -------------------------------------------------------------- optimizer
    def configure_optimizers(self) -> Any:
        hp = self.hparams
        optimizer = Adam(self.network.parameters(), lr=hp.lr, betas=(hp.beta1, hp.beta2), weight_decay=hp.weight_decay)
        milestones = [int(hp.max_epochs * m) for m in hp.scheduler_milestones]
        scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=hp.scheduler_gamma)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1}}
