#!/usr/bin/env python3
"""
Diagnostic — per-axis variable relevance via ARD length scales.

Answers the question "does the surrogate weight the physicochemical
variables in a meaningful way?" in the language appropriate to a Gaussian
process, rather than via a post-hoc attribution method (SHAP).

Why ARD and not SHAP
--------------------
SHAP summarises a model that cannot be looked at.  Here the design space is 2-3
concentrations, so the fitted landscape IS the complete description of the model
and a two-bar attribution chart is strictly less information.  More importantly
SHAP is computed from the model alone and never sees the truth, so it cannot
distinguish "learned real structure" from "fit noise" -- that question is
answered by held-out error against the noise floor (see noise.py).

What ARD gives instead: one length scale PER input axis.  On StandardScaler'd
coordinates these are directly comparable -- a SHORT length scale means the
output varies quickly along that axis (relevant), a LONG one means the output is
nearly flat along it (irrelevant).  This is a property the model actually
possesses, unlike per-feature importance for the isotropic kernel the campaigns
use, which imposes identical relevance on every axis by construction.

The isotropic fit is reported alongside for two reasons: it is what the
campaigns used, and comparing CV error tells you whether the extra per-axis
freedom is even warranted by the data.

Reads stage-1 output only (ground_truth.csv).  Writes a CSV summary and changes
NOTHING the rest of the pipeline consumes -- in particular it does not touch
gt_predictions.npy or gt_model.pkl, so cycle_metrics.csv stays valid.

Usage:
    python ard_relevance.py --modality diameter
    python ard_relevance.py --all --cv 5
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from activereg.mlmodel import GPR

from _common import GTUnit, Modality, get_modality, load_config


def build_kernel(family: str, n_dims: int, ard: bool):
    """C * k(length_scale) + W, with a per-axis length scale when ard=True."""
    ls = np.ones(n_dims) if ard else 1.0
    base = Matern(length_scale=ls, nu=2.5) if family == "MATERN" else RBF(length_scale=ls)
    return ConstantKernel(1.0) * base + WhiteKernel(noise_level=0.5)


def fitted_length_scales(model) -> np.ndarray:
    """Per-axis length scales of a fitted kernel (length-1 array when isotropic)."""
    for name, val in model.model.kernel_.get_params(deep=True).items():
        if name.endswith("length_scale") and not name.endswith("length_scale_bounds"):
            return np.atleast_1d(np.asarray(val, dtype=float))
    return np.array([np.nan])


def fit(X, y, family, ard, n_restarts, log_transform) -> GPR:
    model = GPR(
        log_transform=log_transform,
        kernel=build_kernel(family, X.shape[1], ard),
        normalize_y=True,
        n_restarts_optimizer=n_restarts,
        random_state=13,
    )
    model.train(X, y)
    return model


def cv_rmse(X, y, family, ard, n_restarts, log_transform, cv) -> tuple[float, float]:
    """(mean, std) of held-out RMSE across folds -- the std is the ruler for
    judging whether an ARD-vs-isotropic difference in mean is meaningful."""
    scores = []
    for tr, te in KFold(n_splits=cv, shuffle=True, random_state=13).split(X):
        m = fit(X[tr], y[tr], family, ard, n_restarts, log_transform)
        _, pred, _ = m.predict(X[te])
        scores.append(float(np.sqrt(np.mean((pred - y[te]) ** 2))))
    return float(np.mean(scores)), float(np.std(scores))


def run_unit(unit: GTUnit, family: str, n_restarts, cv_restarts, cv) -> pd.DataFrame:
    gt = pd.read_csv(unit.analysis_dir / "ground_truth.csv")
    X = StandardScaler().fit_transform(gt[unit.coord_cols].values)
    y = gt[f"{unit.target_col}_mean"].values
    lt = unit.log_transform and not np.any(y <= 0)

    print(f"  -- unit '{unit.name}': {len(y)} GT points, {X.shape[1]} axes "
          f"(kernel {family}, log={lt})")

    iso = fit(X, y, family, False, n_restarts, lt)
    ard = fit(X, y, family, True, n_restarts, lt)
    ls_iso = fitted_length_scales(iso)
    ls_ard = fitted_length_scales(ard)

    # Short length scale => output changes fast along that axis => more relevant.
    inv = 1.0 / ls_ard
    relevance = inv / inv.sum()

    print(f"     isotropic length scale : {ls_iso[0]:.3f}   "
          f"LML {iso.model.log_marginal_likelihood_value_:.1f}")
    print(f"     ARD length scales      : "
          + ", ".join(f"{c}={l:.3f}" for c, l in zip(unit.coord_cols, ls_ard))
          + f"   LML {ard.model.log_marginal_likelihood_value_:.1f}")
    for c, l, r in zip(unit.coord_cols, ls_ard, relevance):
        print(f"       {c:<28s} ls={l:7.3f}  relative relevance {r:5.1%}")

    iso_m, iso_s = cv_rmse(X, y, family, False, cv_restarts, lt, cv)
    ard_m, ard_s = cv_rmse(X, y, family, True, cv_restarts, lt, cv)
    print(f"     CV RMSE  isotropic {iso_m:.3f} ± {iso_s:.3f} | "
          f"ARD {ard_m:.3f} ± {ard_s:.3f}  (delta {ard_m - iso_m:+.3f})")
    if abs(ard_m - iso_m) < max(iso_s, ard_s):
        print("     => difference is INSIDE the fold-to-fold spread: the data do not "
              "demand per-axis length scales; relevances are indicative, not decisive.")

    return pd.DataFrame({
        "unit": unit.name,
        "axis": unit.coord_cols,
        "ard_length_scale": ls_ard,
        "relative_relevance": relevance,
        "isotropic_length_scale": ls_iso[0],
        "cv_rmse_isotropic": iso_m,
        "cv_rmse_isotropic_std": iso_s,
        "cv_rmse_ard": ard_m,
        "cv_rmse_ard_std": ard_s,
    })


def run(mod: Modality, family, n_restarts, cv_restarts, cv) -> None:
    print(f"\n=== ARD relevance: {mod.name} (gt_scope={mod.gt_scope}) ===")
    frames = [run_unit(u, family, n_restarts, cv_restarts, cv) for u in mod.gt_units()]
    out = mod.analysis_dir / "ard_length_scales.csv"
    mod.analysis_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    print(f"  Saved {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Per-axis ARD relevance diagnostic")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--modality")
    g.add_argument("--all", action="store_true")
    p.add_argument("--kernel", choices=["RBF", "MATERN"], default="RBF",
                   help="Kernel family; RBF matches the campaign models (default).")
    p.add_argument("--n-restarts", type=int, default=20,
                   help="Optimizer restarts for the reported full fits.")
    p.add_argument("--cv-restarts", type=int, default=3,
                   help="Optimizer restarts inside CV (cost is linear in this).")
    p.add_argument("--cv", type=int, default=5)
    args = p.parse_args()

    mods = load_config().values() if args.all else [get_modality(args.modality)]
    for mod in mods:
        if mod.families:
            run(mod, args.kernel, args.n_restarts, args.cv_restarts, args.cv)


if __name__ == "__main__":
    main()
