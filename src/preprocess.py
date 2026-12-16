"""Build the processed graphs once (CPU is fine), e.g. before submitting GPU jobs.

    python src/preprocess.py --root /path/to/Shiba --r_c 2.0
"""

import argparse

from data.datasets import GlassBenchDataset, ShibaDataset

DATASETS = {"shiba": ShibaDataset, "glassbench": GlassBenchDataset}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASETS, default="shiba")
    p.add_argument("--root", required=True, help="directory containing raw/")
    p.add_argument("--raw_dir", default=None)
    p.add_argument("--processed_root", default=None)
    p.add_argument("--r_c", type=float, default=2.0)
    a = p.parse_args()
    for set_type in ("train", "test"):
        ds = DATASETS[a.dataset](
            root=a.root, listTimesIdx=[0], use_IS=False, e_pot="IS", r_c=a.r_c, set_type=set_type,
            raw_dir=a.raw_dir, processed_root=a.processed_root,
        )
        print(ds)
