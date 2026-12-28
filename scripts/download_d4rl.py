"""Download official D4RL-v0 MuJoCo HDF5 datasets and convert them into the
unscaled `(paths, metadata)` pickle format expected by `train_morel.py`.

Does not require installing the legacy `d4rl` package (needs only `h5py` and `numpy`).

Examples:
  python scripts/download_d4rl.py --dataset halfcheetah-medium-v0 --output_dir datasets
  python scripts/download_d4rl.py --all --output_dir datasets
"""

import argparse
import os
import pickle
import urllib.request
from pathlib import Path

import h5py
import numpy as np

D4RL_V0_URLS = {
    "halfcheetah-random-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/halfcheetah_random.hdf5",
    "halfcheetah-medium-replay-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/halfcheetah_mixed.hdf5",
    "halfcheetah-medium-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/halfcheetah_medium.hdf5",
    "halfcheetah-medium-expert-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/halfcheetah_medium_expert.hdf5",
    "hopper-random-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/hopper_random.hdf5",
    "hopper-medium-replay-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/hopper_mixed.hdf5",
    "hopper-medium-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/hopper_medium.hdf5",
    "hopper-medium-expert-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/hopper_medium_expert.hdf5",
    "walker2d-random-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/walker2d_random.hdf5",
    "walker2d-medium-replay-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/walker2d_mixed.hdf5",
    "walker2d-medium-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/walker2d_medium.hdf5",
    "walker2d-medium-expert-v0": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco/walker2d_medium_expert.hdf5",
}


def hdf5_to_paths(hdf5_path: Path, dataset_name: str):
    """Split flat D4RL HDF5 arrays into trajectory dicts matching MOReL's loader."""
    with h5py.File(hdf5_path, "r") as f:
        obs = f["observations"][:].astype(np.float32)
        act = f["actions"][:].astype(np.float32)
        rew = f["rewards"][:].astype(np.float32)
        terminals = f["terminals"][:].astype(bool)
        timeouts = f["timeouts"][:].astype(bool) if "timeouts" in f else np.zeros_like(terminals)

    paths = []
    start = 0
    n = len(obs)
    for i in range(n):
        done = bool(terminals[i] or timeouts[i])
        if done or i == n - 1:
            end = i + 1
            if end - start >= 2:
                paths.append(
                    {
                        "observations": obs[start:end],
                        "actions": act[start:end],
                        "rewards": rew[start:end],
                        "terminated": bool(terminals[i]),
                    }
                )
            start = end

    metadata = {
        "env_name": dataset_name,
        "dataset": dataset_name,
        "num_paths": len(paths),
        "num_transitions": int(sum(len(p["observations"]) - 1 for p in paths)),
        "scaled": False,
    }
    return paths, metadata


def download_and_convert(dataset_name: str, output_dir: Path, keep_hdf5: bool = False):
    if dataset_name not in D4RL_V0_URLS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Valid: {sorted(D4RL_V0_URLS)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    url = D4RL_V0_URLS[dataset_name]
    file_stem = f"d4rl_{dataset_name.replace('-', '_').replace('walker2d', 'walker')}_unscaled"
    hdf5_path = output_dir / f"{file_stem}.hdf5"
    pkl_path = output_dir / f"{file_stem}.pickle"

    if pkl_path.exists():
        print(f"[SKIP] {pkl_path} already exists")
        return pkl_path

    if not hdf5_path.exists():
        print(f"[DOWNLOAD] {dataset_name} <- {url}")
        tmp = str(hdf5_path) + ".tmp"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, hdf5_path)

    print(f"[CONVERT] {hdf5_path.name} -> {pkl_path.name}")
    paths, metadata = hdf5_to_paths(hdf5_path, dataset_name)
    with open(pkl_path, "wb") as f:
        pickle.dump((paths, metadata), f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[OK] {pkl_path.name}: {metadata['num_paths']} trajectories, {metadata['num_transitions']} transitions")

    if not keep_hdf5 and hdf5_path.exists():
        hdf5_path.unlink()
    return pkl_path


def main():
    parser = argparse.ArgumentParser(description="Download and convert unscaled D4RL-v0 MuJoCo datasets.")
    parser.add_argument("--dataset", type=str, default=None, choices=sorted(D4RL_V0_URLS), help="Single dataset name")
    parser.add_argument("--all", action="store_true", help="Download all 12 D4RL-v0 MuJoCo locomotion datasets")
    parser.add_argument("--output_dir", type=str, default="datasets", help="Directory for output pickle files")
    parser.add_argument("--keep_hdf5", action="store_true", help="Keep intermediate .hdf5 files after conversion")
    args = parser.parse_args()

    if not args.all and args.dataset is None:
        parser.error("Specify either --dataset <name> or --all")

    targets = sorted(D4RL_V0_URLS) if args.all else [args.dataset]
    out_dir = Path(args.output_dir)
    for name in targets:
        download_and_convert(name, out_dir, keep_hdf5=args.keep_hdf5)


if __name__ == "__main__":
    main()
