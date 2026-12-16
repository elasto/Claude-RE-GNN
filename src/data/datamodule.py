"""Lightning data modules for the glassy-liquid datasets."""

from typing import Literal, Optional

import torch_geometric as pyg
from lightning import LightningDataModule

from data.datasets import GlassBenchDataset, GlassDataset, ShibaDataset
from utils.targets import resolve_time_indices


class GlassDataModule(LightningDataModule):
    """Train / test split of Shiba et al.: files 1..n_train -> train, files 401..500 -> test.

    There is no separate validation set: as in Luca_T_code the validation loop runs on the test
    files (dataloader 0, used for model selection) and, if ``eval_train``, on the training files in
    eval mode (dataloader 1).

    Args:
        root: directory with ``raw/``; processed graphs go to ``processed_rc{r_c}/``
        n_train: number of training files (max 400)
        batch_size: graphs per batch
        num_workers: dataloader workers
        prefetch_factor: batches prefetched per worker
        e_pot: node feature stored in the graph: 'IS', 'th' or None
        r_c: edge cutoff radius
        IS: build the graph on the inherent-structure positions instead of the thermal ones
        listTimesIdx: number of time indices to predict (the first ``listTimesIdx``)
        target_indices: explicit time indices, overrides ``listTimesIdx`` when given
        raw_dir: optional override of ``{root}/raw``
        processed_root: optional override of the parent of ``processed_rc{r_c}``
        eval_train: also evaluate the training files (eval mode) every validation epoch
    """

    dataset_class: type[GlassDataset]

    def __init__(
        self,
        root: str,
        n_train: int = 400,
        batch_size: int = 1,
        num_workers: int = 0,
        prefetch_factor: int = 2,
        e_pot: Optional[Literal["IS", "th"]] = "IS",
        r_c: float = 2.0,
        IS: bool = False,
        listTimesIdx: int = 10,
        target_indices: Optional[list[int]] = None,
        raw_dir: Optional[str] = None,
        processed_root: Optional[str] = None,
        eval_train: bool = True,
    ) -> None:
        super().__init__()
        self.root = root
        self.n_train = n_train
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.e_pot = e_pot
        self.r_c = r_c
        self.IS = IS
        self.listTimesIdx = listTimesIdx
        self.target_indices = target_indices
        self.raw_dir = raw_dir
        self.processed_root = processed_root
        self.eval_train = eval_train
        self.time_indices = resolve_time_indices(listTimesIdx, target_indices)

        self.train_dataset: Optional[GlassDataset] = None
        self.test_dataset: Optional[GlassDataset] = None

    def _dataset(self, set_type: str) -> GlassDataset:
        return self.dataset_class(
            root=self.root,
            listTimesIdx=self.time_indices,
            use_IS=self.IS,
            e_pot=self.e_pot,
            r_c=self.r_c,
            set_type=set_type,
            N_train=self.n_train,
            raw_dir=self.raw_dir,
            processed_root=self.processed_root,
        )

    def prepare_data(self) -> None:
        # runs on one process only: builds the processed graphs that setup() then finds on disk
        self._dataset("train")
        self._dataset("test")

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in ("fit", "validate", None):
            self.train_dataset = self._dataset("train")
        if self.test_dataset is None:
            self.test_dataset = self._dataset("test")

    def _loader(self, dataset, shuffle: bool) -> pyg.loader.DataLoader:
        persistent = self.num_workers > 0
        return pyg.loader.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=persistent,
            prefetch_factor=self.prefetch_factor if persistent else None,
        )

    def train_dataloader(self) -> pyg.loader.DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> list[pyg.loader.DataLoader]:
        loaders = [self._loader(self.test_dataset, shuffle=False)]
        if self.eval_train:
            loaders.append(self._loader(self.train_dataset, shuffle=False))
        return loaders

    def test_dataloader(self) -> pyg.loader.DataLoader:
        return self._loader(self.test_dataset, shuffle=False)


class ShibaDataModule(GlassDataModule):
    """Shiba et al. dataset (``raw/*_k.npz``, k = 1..500)."""

    dataset_class = ShibaDataset


class GlassBenchDataModule(GlassDataModule):
    """GlassBench dataset."""

    dataset_class = GlassBenchDataset
