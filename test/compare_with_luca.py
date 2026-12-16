"""Check that this Lightning port is numerically equivalent to Luca_T_code.

    python test/compare_with_luca.py [--luca /path/to/Luca_T_code] [--root /path/to/Shiba]
                                     [--ckpt <Luca best_model_*.pt>] [--check-processing]

Needs an environment where both ``eqnet`` (Luca_T_code/src) and this repo's ``src`` import.
Everything runs on CPU: on CUDA the scatter-add atomics make the model differ from itself by ~1e-7.

Checks
  1. same seed -> identical initial weights (names and values)
  2. identical forward pass (train mode with dropout, and eval mode)
  3. identical weights after a few training steps (Adam + grad clipping, through the Lightning Trainer)
  4. (--check-processing) identical processed graph for one raw file
  5. (--ckpt) a Luca_T checkpoint loads and gives the same predictions
"""

import argparse
import os
import sys
import tempfile

import lightning as L
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

parser = argparse.ArgumentParser()
parser.add_argument("--luca", default="/home_nfs/marradil/Luca_T_code")
parser.add_argument("--root", default="/scratch/marradil/Shiba/")
parser.add_argument("--ckpt", default=None)
parser.add_argument("--check-processing", action="store_true")
parser.add_argument("--steps", type=int, default=4)
args = parser.parse_args()
sys.path.insert(0, os.path.join(args.luca, "src"))

from eqnet.dataset import ShibaDataset as LucaShibaDataset  # noqa: E402
from eqnet.model import EquivariantNetwork as LucaNetwork  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from data.datasets import ShibaDataset  # noqa: E402
from training.se3_module import SEModule  # noqa: E402
from utils.checkpoints import load_luca_checkpoint  # noqa: E402
from utils.targets import compute_target_statistics  # noqa: E402

SEED, TIMES = 1738, list(range(10))
failures = []


def check(name, ok, detail=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


def max_diff(a: dict, b: dict) -> float:
    return max(((a[k].float() - b[k].float()).abs().max().item() for k in a if a[k].numel()), default=0.0)


# ---------------------------------------------------------------- the two models (paper hyper-parameters)
hidden = "8x0e+8x1e+8x2e+8x3e"


def make_luca():
    return LucaNetwork(
        irreps_sh="1x0e+1x1e+1x2e+1x3e", irreps_hiddens=[hidden] * 8, num_radial_basis=10, edge_cutoff=2.0, MLPsize=[16],
        num_particle_types=2, num_targets=len(TIMES), dropout_p=0.3, batchnorm=True, skip_conn=True,
        include_potential=True, include_cage_size=False, bn_momentum=0.5,
    )


torch.manual_seed(SEED)
luca = make_luca()
torch.manual_seed(SEED)
module = SEModule(listTimesIdx=len(TIMES), max_epochs=1)

sd_luca = luca.state_dict()
sd_mine = module.network.state_dict()
check("1. state_dict keys", list(sd_luca) == list(sd_mine))
check("1. initial weights", max_diff(sd_luca, sd_mine) == 0.0)

# ------------------------------------------------------------------------------------------- data
dataset = ShibaDataset(root=args.root, listTimesIdx=TIMES, use_IS=False, e_pot="IS", r_c=2.0, set_type="test")
graphs = [dataset[i] for i in range(args.steps)]

for mode in ("train", "eval"):
    getattr(luca, mode)()
    getattr(module.network, mode)()
    torch.manual_seed(7)
    out_luca = luca(graphs[0])
    torch.manual_seed(7)
    out_mine = module.network(graphs[0])
    check(f"2. forward ({mode})", torch.equal(out_luca, out_mine), f"max|diff|={(out_luca - out_mine).abs().max().item():.2e}")

# ---------------------------------------------------------------------- training through the Trainer
y_mean, y_std = compute_target_statistics(graphs, 2)
module.y_mean.copy_(y_mean)
module.y_std.copy_(y_std)


def luca_train(model, batches, lr=1e-2, clip=1.0):
    """The training step of Luca_T_code/scripts/train.py."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for batch in batches:
        opt.zero_grad()
        pred = model(batch)
        target = torch.zeros_like(batch.y)
        for t in range(2):
            mask = batch.x[:, 0] == t
            target[mask] = (batch.y[mask] - y_mean[t]) / y_std[t]
        nn.MSELoss()(pred, target.float()).backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
        opt.step()


class ListData(L.LightningDataModule):
    def train_dataloader(self):
        return DataLoader(graphs, batch_size=1, shuffle=False)


torch.manual_seed(SEED)
fresh = make_luca()
torch.manual_seed(SEED)
module = SEModule(listTimesIdx=len(TIMES), max_epochs=1)
module.y_mean.copy_(y_mean)
module.y_std.copy_(y_std)

torch.manual_seed(11)
luca_train(fresh, graphs)
torch.manual_seed(11)
trainer = L.Trainer(
    max_epochs=1, accelerator="cpu", gradient_clip_val=1.0, enable_checkpointing=False, logger=False,
    enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
)
# the module's own setup() would recompute the statistics from a datamodule: use the shared ones
module.setup = lambda stage=None: None
trainer.fit(module, datamodule=ListData())
diff = max_diff(fresh.state_dict(), module.network.state_dict())
check(f"3. weights after {args.steps} training steps", diff == 0.0, f"max|diff|={diff:.2e}")

# ----------------------------------------------------------------------------------- processing
if args.check_processing:
    with tempfile.TemporaryDirectory() as tmp:
        kw = dict(root=args.root, listTimesIdx=TIMES, use_IS=False, e_pot="IS", r_c=2.0, set_type="test", N_train=1, processed_root=tmp)
        for name, cls in (("mine", ShibaDataset), ("luca", LucaShibaDataset)):
            os.makedirs(os.path.join(tmp, name), exist_ok=True)
        mine = ShibaDataset(**{**kw, "processed_root": os.path.join(tmp, "mine")})
        luca_ds = LucaShibaDataset(**{**kw, "processed_root": os.path.join(tmp, "luca"), "auto_process": True})
        raw_mine = torch.load(mine.processed_paths[0], weights_only=False)
        raw_luca = torch.load(luca_ds.processed_paths[0], weights_only=False)
        keys = [k for k in raw_luca.keys() if "edge_targets" not in k]
        same = all(torch.equal(raw_mine[k], raw_luca[k]) for k in keys)
        check("4. processed graph (all fields)", same, f"[{os.path.basename(mine.processed_paths[0])}, {len(keys)} fields]")

# ------------------------------------------------------------------------------------ checkpoint
if args.ckpt:
    net_luca = make_luca().eval()
    net_luca.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
    module = SEModule(listTimesIdx=len(TIMES), max_epochs=1)
    load_luca_checkpoint(module.network, args.ckpt)
    module.eval()
    check("5. checkpoint predictions", torch.equal(net_luca(graphs[0]), module(graphs[0])))

print("\nALL OK" if not failures else f"\nFAILED: {failures}")
sys.exit(1 if failures else 0)
