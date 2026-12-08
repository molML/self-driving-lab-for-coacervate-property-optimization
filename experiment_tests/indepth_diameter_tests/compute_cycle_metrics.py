#!/usr/bin/env python3
"""
Stage 3 — Per-cycle model quality metrics for every replicate.

For each GT unit, scores that unit's replicates against the unit's own GT.
For each replicate and each cycle with a stored model prediction, computes RMSE
and R2 in two flavours:

  *_dense   — vs the GPR-surrogate GT over the FULL design space
              (denser; better exposes where the model still fails).
  *_sparse  — vs the raw pooled measurements at the covered design points
              (model-free reference on the truth side).

Also records n_points = cumulative validated training points up to the cycle.

Prediction alignment
--------------------
The prediction stored in cycle_<c+PRED_OFFSET>/machine_learning is the model
trained on the data available at cycle <c>.  Default --pred-offset 1 (matching
the existing lab pipeline): cycle c scored with cycle c+1's prediction; the
final cycle is dropped.  Pass --pred-offset 0 to score each cycle with its own
in-folder prediction.

Output (one combined file per modality): analysis/<modality>/cycle_metrics.csv
    columns: modality, family, replicate, cycle, n_points,
             rmse_dense, r2_dense, mae_dense,
             rmse_sparse, r2_sparse, mae_sparse,
             r2_sparse_frac_of_ceiling

Usage:
    python compute_cycle_metrics.py --modality diameter
    python compute_cycle_metrics.py --all
"""

import argparse
import re

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from _common import (GTUnit, Modality, Replicate, get_modality, load_config,
                     scale_target)
from noise import ceiling_band, ceiling_estimates, ceiling_frame, load_unit_model

_CYCLE_RE = re.compile(r"cycle_(\d+)$")


def cycle_folders(rep: Replicate):
    cdir = rep.path / "cycles"
    if not cdir.exists():
        return []
    out = []
    for d in cdir.iterdir():
        m = _CYCLE_RE.match(d.name)
        if d.is_dir() and m:
            out.append((int(m.group(1)), d))
    return sorted(out, key=lambda t: t[0])


def load_prediction(rep: Replicate, cycle: int, unit=None):
    """A campaign's stored prediction over the design space, in reporting units.

    INGESTION POINT: the campaign ran on raw instrument values, so its stored
    predictions are in raw units and are converted here -- the second and last
    place the scale factor is applied (the first is
    build_ground_truth.load_measured).  Callers that compare these predictions
    against the GT MUST pass `unit`, or they will score converted truth against
    unconverted prediction.
    """
    ml = rep.path / "cycles" / f"cycle_{cycle}" / "machine_learning"
    if not ml.exists():
        return None
    hits = list(ml.glob(f"{rep.dirname}_cycle_{cycle}_output_points_prediction.npy"))
    if not hits:
        hits = list(ml.glob("*_output_points_prediction.npy"))
    if not hits:
        return None
    return scale_target(np.load(hits[0]).astype(float), unit) if unit is not None \
        else np.load(hits[0])


def load_validated(cycle_path, target_col) -> pd.DataFrame:
    ml = cycle_path / "machine_learning"
    if not ml.exists():
        return pd.DataFrame()
    hits = list(ml.glob("*validated_points*.csv"))
    return pd.read_csv(hits[0]) if hits else pd.DataFrame()


def process_replicate(rep, unit, gt_dense, sparse_idx, sparse_val, pred_offset,
                      r2_ceiling) -> list[dict]:
    rows = []
    cumulative_n = 0
    for cycle, cpath in cycle_folders(rep):
        validated = load_validated(cpath, unit.target_col)
        if not validated.empty and unit.target_col in validated.columns:
            cumulative_n += int(validated[unit.target_col].notna().sum())

        pred = load_prediction(rep, cycle + pred_offset, unit)
        if pred is None:
            continue
        if pred.shape[0] != gt_dense.shape[0]:
            print(f"    WARNING: {rep.dirname} cycle {cycle}: prediction len "
                  f"{pred.shape[0]} != design space {gt_dense.shape[0]} (skipped)")
            continue

        pred_sparse = pred[sparse_idx]
        r2_sparse = float(r2_score(sparse_val, pred_sparse))
        rows.append({
            "modality": unit.name,   # overwritten with modality name in run()
            "family": rep.family,
            "replicate": rep.replicate,
            "cycle": cycle,
            "n_points": cumulative_n,
            "rmse_dense": float(np.sqrt(np.mean((pred - gt_dense) ** 2))),
            "r2_dense": float(r2_score(gt_dense, pred)),
            "rmse_sparse": float(np.sqrt(np.mean((pred_sparse - sparse_val) ** 2))),
            "r2_sparse": r2_sparse,
            # MAE is reported alongside RMSE not as a second error magnitude
            # (the two rank cycles near-identically, r ~ 0.96) but because their
            # RATIO characterises the error DISTRIBUTION.  RMSE/MAE ~ 1.25 for
            # Gaussian errors; here it is ~1.47 and RISES with cycle, i.e. the
            # bulk error shrinks faster than the tail and the residual becomes
            # progressively dominated by a few noise spikes rather than by broad
            # misfit.  That distinction is invisible in RMSE alone.
            "mae_dense": float(np.mean(np.abs(pred - gt_dense))),
            "mae_sparse": float(np.mean(np.abs(pred_sparse - sparse_val))),
            # Fraction of the achievable (noise-limited) performance reached.
            # r2_sparse cannot reach 1.0 -- see noise.py -- so the raw value
            # understates the model; this normalises by the ceiling instead.
            "r2_sparse_frac_of_ceiling": r2_sparse / r2_ceiling if r2_ceiling > 0 else float("nan"),
        })
    return rows


def run(mod: Modality, pred_offset: int) -> None:
    print(f"\n=== Cycle metrics: {mod.name} (gt_scope={mod.gt_scope}) ===")
    all_rows = []
    ceil_frames = []
    for unit in mod.gt_units():
        gt = pd.read_csv(unit.analysis_dir / "ground_truth.csv")
        gt_dense = np.load(unit.analysis_dir / "gt_predictions.npy")
        sparse_idx = gt["row_idx"].values.astype(int)
        sparse_val = gt[f"{unit.target_col}_mean"].values

        est = ceiling_estimates(gt, gt_dense, unit.target_col,
                                model=load_unit_model(unit))
        lo, hi = ceiling_band(est)
        ceil_frames.append(ceiling_frame(unit.name, est))
        print(f"  GT '{unit.name}' noise ceiling on r2_sparse: {lo:.3f}–{hi:.3f}  "
              + ", ".join(f"{k}={v['r2']:.3f}" for k, v in est.items()))
        # Normalise by the most conservative (highest) ceiling, so
        # r2_sparse_frac_of_ceiling is never overestimated.
        r2_ceiling = hi

        for rep in unit.replicates:
            if not rep.path.exists():
                print(f"    WARNING: missing dir {rep.path} (skipped)")
                continue
            rows = process_replicate(rep, unit, gt_dense, sparse_idx, sparse_val,
                                     pred_offset, r2_ceiling)
            for r in rows:
                r["modality"] = mod.name
            all_rows.extend(rows)
            print(f"  {rep.family}/{rep.replicate:3s} [{rep.dirname}]: {len(rows)} scored cycles "
                  f"(vs GT '{unit.name}')")

    if not all_rows:
        raise SystemExit(f"No cycle metrics produced for '{mod.name}'. Check pull / config.")

    df = pd.DataFrame(all_rows)
    out = mod.analysis_dir / "cycle_metrics.csv"
    mod.analysis_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    # Consumed by plot_metrics.py to shade the ceiling band on the sparse panels.
    ceil_out = mod.analysis_dir / "noise_ceiling.csv"
    pd.concat(ceil_frames, ignore_index=True).to_csv(ceil_out, index=False)
    print(f"\nSaved {len(df)} rows -> {out}")
    print(f"Saved noise ceiling  -> {ceil_out}")
    print(df.groupby("family")[["cycle", "rmse_dense", "r2_dense"]]
            .agg(["min", "max"]).to_string())


def main() -> None:
    p = argparse.ArgumentParser(description="Per-cycle RMSE/R2 per replicate")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--modality")
    g.add_argument("--all", action="store_true")
    p.add_argument("--pred-offset", type=int, default=1,
                   help="Cycle c scored with cycle c+OFFSET's prediction (default 1).")
    args = p.parse_args()

    mods = load_config().values() if args.all else [get_modality(args.modality)]
    for mod in mods:
        if mod.families:
            run(mod, args.pred_offset)


if __name__ == "__main__":
    main()
