#!/usr/bin/env python3
"""
Inspect a pulled modality folder to help fill in config.yaml.

Lists every experiment directory found under data/<modality>/, groups them by
their `_R<n>` replicate suffix (so you can spot which reps exist), and prints
the columns available in a sample base dataset CSV (to identify target_col /
coord_cols for the property being optimized).

Usage:
    python inspect_pull.py --modality diameter
"""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from _common import DATA_DIR, base_dataset_csv, _REP_RE


def main(modality: str) -> None:
    data_dir = DATA_DIR / modality
    if not data_dir.exists():
        raise SystemExit(f"No pulled data at {data_dir} (run pull_experiments.sh first).")

    exp_dirs = sorted(d for d in data_dir.iterdir() if d.is_dir())
    if not exp_dirs:
        raise SystemExit(f"No experiment directories under {data_dir}.")

    # Group by the name with the _R<n> suffix stripped, to reveal rep families.
    groups: dict[str, list[str]] = defaultdict(list)
    for d in exp_dirs:
        stem = _REP_RE.sub("", d.name)
        groups[stem].append(d.name)

    print(f"Found {len(exp_dirs)} experiment director(y/ies) under {data_dir}\n")
    print("Grouped by name (replicate suffix stripped):")
    for stem, members in sorted(groups.items()):
        print(f"  {stem}")
        for m in sorted(members):
            print(f"      - {m}")
    print()

    # Sample columns from the first base dataset CSV that exists.
    for d in exp_dirs:
        csv = base_dataset_csv(d)
        if csv.exists():
            df = pd.read_csv(csv, nrows=5)
            print(f"Columns in sample dataset ({csv.name}):")
            for c in df.columns:
                n_filled = pd.read_csv(csv, usecols=[c])[c].notna().sum()
                print(f"  - {c!r:45s} ({n_filled} non-null values)")
            break
    else:
        print("No base dataset CSV found to sample columns from.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Inspect a pulled modality folder")
    p.add_argument("--modality", required=True)
    main(p.parse_args().modality)
