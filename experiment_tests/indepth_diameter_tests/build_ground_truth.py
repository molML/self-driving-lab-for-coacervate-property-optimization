#!/usr/bin/env python3
"""
Stage 1 — Build ground truth (GT).

For each GT unit of a modality (see _common: one pooled unit, or one per family
when gt_scope=per_family), pools every measured (coordinate, target) pair from
the unit's replicates into a single GT.  Duplicate coordinates are averaged;
measurement count/std recorded.  Each GT point is tagged with its row index in
that unit's design space (needed later for sparse-GT RMSE/R2).

Inputs  (per replicate dir):  dataset/<exp>.csv — full design space, measured
                              values filled where run.
Outputs (in each unit's analysis dir, i.e. analysis/<modality>[/<family>]/):
    ground_truth.csv   — coords + <target>_mean/_std/_count + row_idx
    design_space.csv   — full design space (row_idx -> coordinates)

Usage:
    python build_ground_truth.py --modality diameter
    python build_ground_truth.py --modality particles     # per-family GTs
    python build_ground_truth.py --all
"""

import argparse

import numpy as np
import pandas as pd

from _common import (GTUnit, Modality, base_dataset_csv, fmt_value, get_modality,
                     load_config, scale_target, unit_suffix)


def load_measured(rep_dir, coord_cols, target_col, unit=None) -> pd.DataFrame:
    """Measured (coords, target) rows, with the target in reporting units.

    INGESTION POINT: this is one of the two places raw instrument numbers enter
    the pipeline, so the unit conversion happens here and nowhere downstream.
    """
    csv = base_dataset_csv(rep_dir)
    df = pd.read_csv(csv)
    missing = [c for c in coord_cols + [target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"{csv} is missing columns: {missing}")
    out = df[df[target_col].notna()][coord_cols + [target_col]].copy()
    if unit is not None:
        out[target_col] = scale_target(out[target_col].to_numpy(float), unit)
    return out


def load_design_space(unit: GTUnit) -> pd.DataFrame:
    df = pd.read_csv(base_dataset_csv(unit.design_ref))
    return df[unit.coord_cols].reset_index(drop=True)


def build_gt(unit: GTUnit) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for rep in unit.replicates:
        if not rep.path.exists():
            print(f"    WARNING: missing dir {rep.path} (skipped)")
            continue
        df = load_measured(rep.path, unit.coord_cols, unit.target_col, unit)
        df["source"] = f"{rep.family}/{rep.replicate}"
        frames.append(df)
        print(f"    {rep.family}/{rep.replicate:3s} [{rep.dirname}]: {len(df)} measured points")

    if not frames:
        raise SystemExit(f"No data found for GT unit '{unit.name}'. Check config.yaml / pull.")

    all_data = pd.concat(frames, ignore_index=True)
    t = unit.target_col
    gt = (
        all_data.groupby(unit.coord_cols)[t]
        .agg(**{f"{t}_mean": "mean", f"{t}_std": "std", f"{t}_count": "count"})
        .reset_index()
    )
    gt[f"{t}_std"] = gt[f"{t}_std"].fillna(0.0)
    return gt, all_data


def add_row_indices(gt: pd.DataFrame, ds: pd.DataFrame, coord_cols) -> pd.DataFrame:
    ds_idx = ds.copy()
    ds_idx["row_idx"] = ds_idx.index
    merged = gt.merge(ds_idx, on=coord_cols, how="left")
    n_missing = merged["row_idx"].isna().sum()
    if n_missing:
        raise ValueError(f"{n_missing} GT coordinates not found in the design space")
    merged["row_idx"] = merged["row_idx"].astype(int)
    return merged


def build_unit(unit: GTUnit) -> None:
    print(f"  -- GT unit '{unit.name}' (target={unit.target_col!r}) --")
    unit.analysis_dir.mkdir(parents=True, exist_ok=True)

    ds = load_design_space(unit)
    ds.to_csv(unit.analysis_dir / "design_space.csv", index=True, index_label="row_idx")

    gt, raw = build_gt(unit)
    gt = add_row_indices(gt, ds, unit.coord_cols)
    gt.to_csv(unit.analysis_dir / "ground_truth.csv", index=False)

    t = unit.target_col
    n_single = int((gt[f"{t}_count"] == 1).sum())
    print(f"     coords {len(gt)}/{len(ds)} | measurements {int(gt[f'{t}_count'].sum())} "
          f"| 1x-only {n_single} | {t}{unit_suffix(unit)} "
          f"{gt[f'{t}_mean'].min():.3f}–{gt[f'{t}_mean'].max():.3f}")
    if n_single == len(gt):
        print("     NOTE: every GT point is single-measurement (no replicate averaging).")
    report_censoring(gt, raw, unit)


def report_censoring(gt: pd.DataFrame, raw: pd.DataFrame, unit: GTUnit) -> None:
    """Surface left-censoring at the classification threshold.

    A recorded 0 is not a diameter of zero: the validation pipeline does not
    classify anything below `detection_threshold` as a coacervate, so the raw
    response is  0  OR  >= threshold  with a structurally empty band between.

    The band check runs on the RAW measurements, which is where the rule
    applies.  Coordinate MEANS may legitimately land inside the band without any
    rule violation -- averaging a censored 0 with a real reading produces one --
    so those are counted separately as boundary coordinates rather than flagged.
    """
    thr = unit.detection_threshold
    if not thr:
        return
    t = unit.target_col
    m = gt[f"{t}_mean"].to_numpy(float)
    v = raw[t].to_numpy(float)

    n_zero = int((m <= 0).sum())
    print(f"     censoring: {n_zero}/{len(m)} coords at 0, {int((v <= 0).sum())}/{len(v)} raw "
          f"measurements (= no coacervate; nothing reached the "
          f"{fmt_value(unit, thr)} classification threshold)")

    # Coordinates whose mean sits in the band = the formation BOUNDARY: some
    # replicates formed a coacervate there and some did not.  Their spread is
    # censoring, not measurement noise -- see noise.py's `direct` estimator.
    mixed = int(((m > 0) & (m < thr)).sum())
    if mixed:
        print(f"     boundary: {mixed} coord(s) average a censored 0 with a real "
              f"reading (mean lands below threshold) — formation is irreproducible there")

    # A RAW value inside the band contradicts the stated rule and means the
    # threshold in config.yaml is not the one actually applied upstream.
    viol = np.sort(v[(v > 0) & (v < thr)])
    if viol.size:
        print(f"     NOTE: {viol.size} raw measurement(s) between 0 and the threshold "
              f"(max {fmt_value(unit, float(viol.max()), 3)}) — the stated rule forbids "
              f"this band; check the detection cutoff of the image analysis.")


def run(mod: Modality) -> None:
    print(f"\n=== Ground truth: {mod.name} (gt_scope={mod.gt_scope}) ===")
    for unit in mod.gt_units():
        build_unit(unit)


def main() -> None:
    p = argparse.ArgumentParser(description="Build ground truth per modality/GT-unit")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--modality")
    g.add_argument("--all", action="store_true")
    args = p.parse_args()

    mods = load_config().values() if args.all else [get_modality(args.modality)]
    for mod in mods:
        if mod.families:
            run(mod)


if __name__ == "__main__":
    main()
