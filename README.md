# Claude-RE-GNN

PyTorch Lightning version of `Luca_T_code` (SE(3)-equivariant GNN for glassy liquids, Shiba / GlassBench data),
with the training parameters of RE-GNN's `config/config_shiba_3_lin.yaml`.

## Layout

```
config/                     yaml configs (LightningCLI)
  config_shiba_3_lin.yaml
src/                        sources only
  main.py                   LightningCLI entry point
  preprocess.py             build the processed graphs once
  data/
    datasets.py             ShibaDataset, GlassBenchDataset (PyG, raw .npz -> processed_rc{r_c}/*.pt)
    datamodule.py           ShibaDataModule, GlassBenchDataModule
  networks/                 plain nn.Modules, no Lightning
    radial.py               Bessel basis + polynomial cutoff
    blocks.py               radial MLP, equivariant convolution, encodings
    equivariant_network.py  EquivariantNetwork
  training/
    se3_module.py           SEModule (LightningModule): loss, normalisation, Pearson, optimiser
  utils/
    targets.py              target statistics, time indices
    metrics.py              Pearson per time and particle type
    checkpoints.py          load Luca_T_code checkpoints
models/                     trained models (Lightning .ckpt, default SAVE_MODEL)
test/
  compare_with_luca.py      numerical equivalence with Luca_T_code
```

## Run

```bash
export STORE=/scratch/marradil/Shiba/        # contains raw/ ; processed graphs go to processed_rc{r_c}/
# optional: LOGDIR (default ./logs), SAVE_MODEL (default ./models), SLURM_GPUS_ON_NODE / SLURM_NNODES (default 1)
python src/main.py -c config/config_shiba_3_lin.yaml fit
python src/main.py -c config/config_shiba_3_lin.yaml fit --trainer.max_epochs 10 --data.init_args.num_workers 0
python src/main.py -c config/config_shiba_3_lin.yaml test --ckpt_path models/best-epoch=NN.ckpt
```

The config goes **before** the subcommand; options after it override the yaml. Environment:
`/scratch/marradil/se3gnn4glasses/bin/python` (lightning, torch_geometric, e3nn, ase, scipy, tensorboard).
`python src/preprocess.py --root $STORE --r_c 2.0` builds the processed graphs without training; the data
module also does it in `prepare_data()`.

## Parameters (RE-GNN names -> Luca_T)

| config | Luca_T |
|---|---|
| `model.number_channels`, `max_l`, `se_conv_blocks` | `irreps_hidden = "8x0e+8x1e+8x2e+8x3e"`, `num_layers` |
| `model.sh_lmax` | `irreps_sh` |
| `model.number_RB`, `end_RB` | `num_radial_basis`, radial cutoff (`r_max`) |
| `model.BN`, `bn_momentum`, `MLPsize`, `dropout_p`, `skip_input` | `batchnorm`, `bn_momentum`, `mlp_size`, `dropout`, `skip_conn` |
| `model.e_pot_node_feat`, `deltaR_node_feat` | `include_potential`, `include_cage_size` |
| `model.lr`, `beta1`, `beta2`, `weight_decay` | Adam (Luca_T: defaults betas, no weight decay) |
| `model.scheduler_gamma`, `scheduler_milestones` | `MultiStepLR` at `int(max_epochs * m)` |
| `data.listTimesIdx` / `target_indices` | `time_indices` (first N times / explicit list) |
| `data.r_c`, `IS`, `e_pot`, `n_train` | `r_max`, `use_IS`, `e_pot`, `n_train` |
| `trainer.gradient_clip_val`, `max_epochs` | `grad_clip`, `epochs` |

Not carried over from RE-GNN because Luca_T has no counterpart: `edge_thr`, `masked_loss`, `basis_RB`, `start_RB`
(only Bessel from 0), `splitting_ratios` (fixed Shiba split: files 1..`n_train` train, 401..500 test), the
`test:` section / EarlyStopping of the yaml. Only `readout: 'lin_A+B'` is implemented.

## Behaviour

* Targets are normalised per particle type with the training-set mean/std (buffers `y_mean`, `y_std`, saved in
  the checkpoint). Loss = MSE on the normalised targets. A batch with NaN predictions is skipped.
* There is no validation set (as in Luca_T): the validation loop evaluates the **test files** (`val_loss`,
  checkpoint selection) and the **train files in eval mode** (`train_eval_loss`, disable with
  `--data.init_args.eval_train false`). Pearson per particle type and time:
  `{val,train_eval,test}_pearson_type{0,1}_t{t}`.
* `strategy: auto` on purpose: returning `None` from `training_step` (NaN guard) is unsupported under DDP.
  Multi-GPU was not tested.
* Differences from Luca_T that do not change the results: files are sorted by number (Luca_T used `glob` order),
  the number of particle types is explicit instead of inferred from the first batch, edge targets that were
  computed but never stored are not computed, `use_IS: true` works (Luca_T read a field that did not exist).
* `GlassBenchDataset` keeps Luca_T's limitation: ASE cell shifts are ignored, so edges across periodic
  boundaries get a wrong vector (`neighbor_list('ijD')` would fix it, but changes the data).

## Verify against Luca_T

```bash
python test/compare_with_luca.py [--check-processing] [--ckpt <Luca best_model_*.pt>]
```
Checks (CPU, bit-exact): initial weights for the same seed, forward in train/eval mode, weights after a few
training steps through the Lightning Trainer, processed graph of a raw file, Luca_T checkpoint loading.
Run it again after changing either architecture.
