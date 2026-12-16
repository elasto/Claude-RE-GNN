"""Glassy-liquid datasets in PyTorch Geometric format.

``ShibaDataset``     Shiba et al. (BOTAN) Kob-Andersen dataset + FIRE inherent structures (positions_IS).
``GlassBenchDataset`` GlassBench-style files.

The processed ``.pt`` files have the same layout as those of Luca_T_code (``eqnet.dataset``), so an
existing ``processed_rc*/`` cache can be reused.

Raw Shiba file format (one .npz per initial configuration, named ``*_<k>.npz`` with k in 1..500):
    types                        [N]            int, 0 = A, 1 = B
    positions                    [N, 3]         thermal positions at t=0
    positions_IS                 [N, 3]         inherent-structure (FIRE-quenched) positions
    times                        [n_times]
    box                          [3]
    trajectory_target_positions  [n_times, n_traj, N, 3]  positions at each target time, per iso-configurational run

Split (as in Shiba et al.): k in 1..400 -> train, k in 401..500 -> test.
"""

import glob
import os
import re

import numpy as np
import scipy.spatial
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list
from torch_geometric.data import Data, Dataset
from torch_geometric.utils import scatter

TRAIN_IDXS = range(1, 401)
TEST_IDXS = range(401, 501)


def get_targets(init_pos: np.ndarray, traj_target_pos: np.ndarray) -> np.ndarray:
    """Per-particle mobility (distance travelled, averaged over the iso-configurational runs).

    Args:
        init_pos: [n_particles, 3] initial positions
        traj_target_pos: [n_times, n_traj, n_particles, 3] positions at every target time

    Returns:
        [n_times, n_particles]
    """
    return np.linalg.norm(traj_target_pos - init_pos, axis=-1).mean(axis=1)


class GlassDataset(Dataset):
    """Common logic of the glass datasets: split by file number, LJ energies, graph cache.

    Subclasses implement ``build_graph_data`` (raw file -> ``Data``) and ``neighbors``.
    """

    # hard coded physics (Kob-Andersen binary Lennard-Jones)
    energy_scales = np.array([1, 1.5, 0.5])
    sigmas = np.array([1, 0.8, 0.88])
    pot_th = 2.5

    def __init__(
        self,
        root,
        listTimesIdx,
        use_IS,
        e_pot,
        r_c,
        set_type,
        N_train=400,
        raw_dir=None,
        processed_root=None,
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ):
        """
        Args:
            root: root directory containing ``raw/``; processed graphs go to ``processed_rc{r_c}/``
            listTimesIdx: list of time indices to regress to
            use_IS: build the graph on the inherent-structure positions instead of the thermal ones
            e_pot: node feature stored in ``e_pot``: 'IS', 'th' or None (zeros)
            r_c: cutoff radius for the edges
            set_type: 'train' or 'test'
            N_train: number of training files
            raw_dir: optional override of ``{root}/raw``
            processed_root: optional override of the parent of ``processed_rc{r_c}``
        """
        if set_type not in ("train", "test"):
            raise ValueError(f"set_type must be 'train' or 'test', got {set_type!r}")
        if set_type == "train" and N_train > len(TRAIN_IDXS):
            raise ValueError(f"N_train={N_train} is larger than the train set ({len(TRAIN_IDXS)} files)")

        self.listTimesIdx = list(listTimesIdx)
        self.set_type = set_type
        self.N_train = N_train
        self.use_IS = use_IS
        self.e_pot = e_pot
        self.r_c = r_c
        self._raw_dir_override = raw_dir
        self._processed_root = processed_root

        super().__init__(root, transform, pre_transform, pre_filter)

    # ------------------------------------------------------------------ paths
    @property
    def raw_dir(self):
        if self._raw_dir_override is not None:
            return self._raw_dir_override
        return os.path.join(self.root, "raw")

    @property
    def raw_file_names(self):
        """Raw files of this split, sorted by file number."""
        if not hasattr(self, "_raw_file_names_cache"):
            idxs = TRAIN_IDXS if self.set_type == "train" else TEST_IDXS
            files = []
            for path in glob.glob(os.path.join(self.raw_dir, "*.npz")):
                filename = os.path.basename(path)
                match = re.search(r"_(\d+)\.npz$", filename)
                if match is None:
                    print(f"Warning: Could not parse filename {filename}")
                elif int(match.group(1)) in idxs:
                    files.append((int(match.group(1)), filename))
            files = [name for _, name in sorted(files)]
            if self.set_type == "train":
                files = files[: self.N_train]
            self._raw_file_names_cache = files
        return self._raw_file_names_cache

    @property
    def processed_file_names(self):
        return [file[:-4] + ".pt" for file in self.raw_file_names]

    @property
    def processed_dir(self):
        parent = self._processed_root if self._processed_root is not None else self.root
        return os.path.join(parent, f"processed_rc{self.r_c}")

    def download(self):
        pass

    # ------------------------------------------------------------- processing
    def process(self):
        """Process the raw files that have no processed counterpart yet."""
        todo = [(raw, out) for raw, out in zip(self.raw_paths, self.processed_paths, strict=True) if not os.path.exists(out)]
        if not todo:
            return
        print(f"Processing {len(todo)}/{len(self.raw_paths)} files with r_c={self.r_c}...")

        failed = []
        for n, (raw_path, out_path) in enumerate(todo, start=1):
            print(f"Processing file {n}/{len(todo)}: {os.path.basename(raw_path)}")
            try:
                data_out = self.build_graph_data(raw_path)
                if self.pre_filter is not None:
                    data_out = self.pre_filter(data_out)
                if self.pre_transform is not None:
                    data_out = self.pre_transform(data_out)
                torch.save(data_out, out_path)
            except Exception as e:
                print(f"Error processing {raw_path}: {e}")
                failed.append(raw_path)
        print(f"Processing completed: {len(todo) - len(failed)} successful, {len(failed)} failed")
        if failed:
            raise RuntimeError(f"Could not process {len(failed)} files, e.g. {failed[0]}")

    def build_graph_data(self, path: str) -> Data:
        """Raw file -> ``Data`` with both the thermal (``*_th``) and IS (``*_IS``) graphs."""
        raise NotImplementedError

    def neighbors(self, positions: np.ndarray, box_length: float) -> tuple[np.ndarray, np.ndarray]:
        """(edge_index [2, n_edges], edge_attr [n_edges, 3]) of all pairs closer than max(pot_th, r_c)."""
        raise NotImplementedError

    def build_graph(self, positions: np.ndarray, types: np.ndarray, box_length: float):
        """Edges within r_c plus the per-particle / per-pair Lennard-Jones energies.

        Returns: edge_index, edge_attr, e_pot [N], pairwise_potentials [n_edges]
        """
        distance_upper_bound = max(self.pot_th, self.r_c)
        edge_index, edge_attr = self.neighbors(positions, box_length)
        edge_norms = np.sum(edge_attr**2, axis=-1) ** (1 / 2)

        edge_types = types[edge_index[0]] + types[edge_index[1]]  # 0 = AA, 1 = AB, 2 = BB
        edge_epsilon = self.energy_scales[edge_types]
        edge_sigmas = self.sigmas[edge_types]
        pairwise_potentials = 4 * edge_epsilon * ((edge_sigmas / edge_norms) ** 12 - (edge_sigmas / edge_norms) ** 6)
        if distance_upper_bound > self.pot_th:
            pairwise_potentials[edge_norms > self.pot_th] = 0.0

        e_pot = scatter(torch.tensor(pairwise_potentials), torch.tensor(edge_index[0]), dim=0, dim_size=len(positions)).numpy()

        if distance_upper_bound > self.r_c:
            # Restrict edges to cutoff radius
            mask = edge_norms <= self.r_c
            edge_index = edge_index[:, mask]
            edge_attr = edge_attr[mask]
            pairwise_potentials = pairwise_potentials[mask]
        return edge_index, edge_attr, e_pot, pairwise_potentials

    def graph_fields(self, graphs: dict[str, tuple]) -> dict[str, torch.Tensor]:
        """{'th': (edge_index, edge_attr, e_pot, pair_pot), 'IS': ...} -> flat ``Data`` fields."""
        fields = {}
        for tag, (edge_index, edge_attr, e_pot, pair_pot) in graphs.items():
            fields[f"edge_index_{tag}"] = torch.from_numpy(edge_index)
            fields[f"edge_attr_{tag}"] = torch.from_numpy(edge_attr)
            fields[f"e_pot_{tag}"] = torch.from_numpy(e_pot.reshape((-1, 1)))
            fields[f"pair_pot_{tag}"] = torch.from_numpy(pair_pot.reshape((-1, 1)))
        return fields

    # ----------------------------------------------------------------- access
    @classmethod
    def available_configs(cls, root):
        """List available r_c values."""
        dirs = glob.glob(os.path.join(root, "processed_rc*"))
        return [float(d.split("_rc")[-1]) for d in dirs]

    def len(self):
        return len(self.processed_file_names)

    def get(self, idx):
        data_raw = torch.load(self.processed_paths[idx], weights_only=False)
        x = data_raw.x
        y = data_raw.y[:, self.listTimesIdx]

        tag = "IS" if self.use_IS else "th"
        edge_index = data_raw[f"edge_index_{tag}"]
        edge_attr = data_raw[f"edge_attr_{tag}"]
        pos = data_raw[f"pos_{tag}"]

        if self.e_pot in ("IS", "th"):
            e_pot = data_raw[f"e_pot_{self.e_pot}"]
            pair_pot = data_raw[f"pair_pot_{self.e_pot}"]
        else:
            e_pot = torch.zeros(x.size(0), 1)
            pair_pot = torch.zeros(edge_index.size(1), 1)

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            pos=pos,
            e_pot=e_pot,
            pair_pot=pair_pot,
            filename=self.processed_paths[idx],
        )
        if "delta_r_cage" in data_raw:
            data.delta_r_cage = data_raw.delta_r_cage
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(r_c={self.r_c}, use_IS={self.use_IS}, set={self.set_type}, n={len(self)})"


class ShibaDataset(GlassDataset):
    """Shiba et al. dataset: neighbours from a periodic k-d tree."""

    def neighbors(self, positions, box_length):
        distance_upper_bound = max(self.pot_th, self.r_c)
        n = len(positions)
        tree = scipy.spatial.cKDTree(positions, boxsize=box_length + 1e-8)
        _, col = tree.query(positions, k=n, distance_upper_bound=distance_upper_bound + 1e-8)  # pads with n
        col = col[:, 1:]  # receivers (padded); column 0 is the particle itself
        row = np.repeat(np.arange(n)[:, None], col.shape[1], axis=1)  # senders (padded)
        cf, rf = col.flatten(), row.flatten()
        mask = cf < tree.n  # remove padding

        edge_index = np.array([rf[mask], cf[mask]], dtype=int)
        edge_attr = positions[edge_index[1]] - positions[edge_index[0]]
        # minimum-image convention
        edge_attr[(edge_attr > box_length / 2.0)] -= box_length
        edge_attr[(edge_attr < -box_length / 2.0)] += box_length
        return edge_index, edge_attr

    def build_graph_data(self, path):
        with np.load(path) as data:
            required_keys = ["types", "positions", "positions_IS", "times", "box", "trajectory_target_positions"]
            missing_keys = [key for key in required_keys if key not in data]
            if missing_keys:
                raise KeyError(f"missing keys {missing_keys}")
            types = data["types"].astype(np.int32)
            positions_th = data["positions"].astype(np.float32)
            positions_IS = data["positions_IS"].astype(np.float32)
            box = data["box"]
            target_positions = data["trajectory_target_positions"].astype(np.float32)

        targets = get_targets(positions_th, target_positions)  # [n_times, N]
        graphs = {tag: self.build_graph(pos, types, box[0]) for tag, pos in (("th", positions_th), ("IS", positions_IS))}

        return Data(
            x=torch.from_numpy(types.reshape((-1, 1))),
            y=torch.from_numpy(targets).T,
            pos_th=torch.from_numpy(positions_th),
            pos_IS=torch.from_numpy(positions_IS),
            delta_r_cage=torch.from_numpy((np.sum((positions_th - positions_IS) ** 2, axis=-1) ** (1 / 2)).reshape((-1, 1))),
            **self.graph_fields(graphs),
        )


class GlassBenchDataset(GlassDataset):
    """GlassBench dataset: neighbours from ASE.

    Known limitation inherited from Luca_T_code: the edge vectors are ``pos[j] - pos[i]`` without the
    ASE cell shift, so edges that cross a periodic boundary get a wrong (box-long) vector.
    """

    box_length = 15.06

    def neighbors(self, positions, box_length):
        distance_upper_bound = max(self.pot_th, self.r_c)
        atoms = Atoms(
            symbols=["H"] * positions.shape[0],  # dummy atom symbols
            positions=positions,
            cell=[box_length] * 3,
            pbc=[True, True, True],
        )
        i, j = neighbor_list("ij", atoms, distance_upper_bound)
        edge_index = np.array([i, j], dtype=int)
        edge_attr = positions[edge_index[1]] - positions[edge_index[0]]
        return edge_index, edge_attr

    def build_graph_data(self, path):
        with np.load(path) as data:
            required_keys = ["types", "initial_positions", "initial_positions_inherent", "md_prop"]
            missing_keys = [key for key in required_keys if key not in data]
            if missing_keys:
                raise KeyError(f"missing keys {missing_keys}")
            types = data["types"].astype(np.int32) - 1
            positions_th = data["initial_positions"].astype(np.float32)
            positions_IS = data["initial_positions_inherent"].astype(np.float32)
            targets = data["md_prop"]

        graphs = {tag: self.build_graph(pos, types, self.box_length) for tag, pos in (("th", positions_th), ("IS", positions_IS))}

        return Data(
            x=torch.from_numpy(types.reshape((-1, 1))),
            y=torch.from_numpy(targets).T,
            pos_th=torch.from_numpy(positions_th),
            pos_IS=torch.from_numpy(positions_IS),
            **self.graph_fields(graphs),
        )
