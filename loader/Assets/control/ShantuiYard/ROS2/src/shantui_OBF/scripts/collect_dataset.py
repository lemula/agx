#!/usr/bin/env python3
"""Convert Unity/AGX coordination CSV logs into OBF trajectories."""
from argparse import ArgumentParser
from pathlib import Path

from shantui_obf.config import OBFConfig
from shantui_obf.dataset import load_paths, save_dataset


def main():
    parser = ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path,
                        help="coordination CSV files, or a directory containing them")
    parser.add_argument("--output", type=Path, default=Path("data/obf_expert.npz"))
    args = parser.parse_args()
    paths = []
    for path in args.paths or [Path("../Reports")]:
        paths.extend(sorted(path.glob("coordination_run*.csv")) if path.is_dir() else [path])
    trajectories = load_paths(paths, OBFConfig())
    output = save_dataset(trajectories, args.output, OBFConfig())
    print(f"saved {len(trajectories)} loading episodes to {output}")
    print("masses_kg=" + ",".join(f"{t.final_mass_kg:.1f}" for t in trajectories))


if __name__ == "__main__":
    main()
