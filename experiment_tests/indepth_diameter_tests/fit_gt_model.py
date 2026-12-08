#!/usr/bin/env python3
"""
Stage 2 — Fit a GPR surrogate on each GT unit and predict its design space.

Trains one activereg GPR per GT unit (pooled modality, or per-family when
gt_scope=per_family) and predicts every design-space point, giving a dense
reference landscape for RMSE / R2 in stage 3.

log_transform (config per-modality, or --log-transform) fits in log10 space:
enforces non-negative predictions and reduces peak attenuation.  Automatically
disabled with a warning if any GT value <= 0.

Inputs  (each unit's analysis dir):  ground_truth.csv, design_space.csv
Outputs (each unit's analysis dir):
    gt_predictions.npy, gt_predictions_std.npy, gt_model.pkl

Usage:
    python fit_gt_model.py --modality diameter
    python fit_gt_model.py --modality particles          # per-family surrogates
    python fit_gt_model.py --modality diameter --grid-search
    python fit_gt_model.py --all
"""

import argparse
import pickle
import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel

from activereg.mlmodel import GPR
from activereg.hyperparams import get_gp_kernel, grid_search_cv

from _common import GTUnit, Modality, load_config, get_modality

# NOTE: activereg's GPR_*_PARAM_GRID are deliberately NOT reused here.  They pin
# n_restarts_optimizer to 100-150, which is sized for the benchmark's small AL
# training sets; on a several-hundred-point GT that is cv * |grid| * 150 full
# hyperparameter optimizations and does not terminate in practical time.  The
# grids below are the same kernel families with a restart count appropriate to
# this fit -- the CV is selecting the kernel, and the restarts only need to be
# enough to avoid a bad local optimum per fold.
_GRID_RESTARTS = 3


def _kernel_grids(n_restarts: int) -> dict:
    return {
        "MATERN_W": {
            "kernel": [
                ConstantKernel(1.0) * Matern(length_scale=lc, nu=nu) + WhiteKernel(noise_level=noise)
                for lc in [0.1, 1.0, 10.0]
                for nu in [1.5, 2.5]
                for noise in [0.5, 0.1]
            ],
            "normalize_y": [True],
            "n_restarts_optimizer": [n_restarts],
        },
        "RBF_W": {
            "kernel": [
                ConstantKernel(1.0) * RBF(length_scale=lc) + WhiteKernel(noise_level=noise)
                for lc in [0.1, 1.0, 10.0]
                for noise in [0.5, 0.1]
            ],
            "normalize_y": [True],
            "n_restarts_optimizer": [n_restarts],
        },
    }


KERNEL_GRIDS = _kernel_grids(_GRID_RESTARTS)


def fit_model(X, y, kernel, n_restarts, log_transform, grid_search, cv, grid_restarts) -> GPR:
    if grid_search:
        grid = _kernel_grids(grid_restarts)[kernel]
        n_comb = len(grid["kernel"])
        print(f"    Grid search (cv={cv}) over {kernel}: {n_comb} kernels x {cv} folds "
              f"x {grid_restarts} restarts = {n_comb * cv * grid_restarts} fits...")
        result = grid_search_cv(
            model_factory=partial(GPR, log_transform=log_transform),
            param_grid=grid,
            X=X, y=y, cv=cv, scoring="neg_mean_squared_error", verbose=1,
        )
        print(f"      Best params: {result['best_params']}")
        model = GPR(log_transform=log_transform, **result["best_params"])
    else:
        model = GPR(
            log_transform=log_transform,
            kernel=get_gp_kernel(kernel),
            normalize_y=True,
            n_restarts_optimizer=n_restarts,
            random_state=13,
        )
    model.train(X, y)
    return model


def fit_unit(unit: GTUnit, kernel, n_restarts, force_log, grid_search, cv, grid_restarts) -> None:
    adir = unit.analysis_dir
    gt = pd.read_csv(adir / "ground_truth.csv")
    ds = pd.read_csv(adir / "design_space.csv", index_col="row_idx")

    X_train = gt[unit.coord_cols].values
    y_train = gt[f"{unit.target_col}_mean"].values
    X_pool = ds[unit.coord_cols].values

    log_transform = force_log or unit.log_transform
    if log_transform and np.any(y_train <= 0):
        n = int(np.sum(y_train <= 0))
        warnings.warn(
            f"[{unit.name}] log_transform requested but {n} non-positive GT values; "
            f"falling back to a linear-scale GPR (unclipped).",
            UserWarning, stacklevel=2,
        )
        log_transform = False

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_pool_s = scaler.transform(X_pool)

    model = fit_model(X_train_s, y_train, kernel, n_restarts, log_transform,
                      grid_search, cv, grid_restarts)
    _, y_pred, y_std = model.predict(X_pool_s)

    # NOTE: predictions are deliberately NOT clipped at 0.  The campaign models
    # whose per-cycle predictions we score against this landscape are not
    # clipped either, so flooring only this side would compare two differently
    # transformed surfaces and charge the campaign for negative excursions the
    # reference is not allowed to make.  When log_transform holds, non-negativity
    # is intrinsic and no clip is needed; when it falls back to linear, negative
    # excursions are a real statement about the surrogate's extrapolation and
    # are reported below rather than hidden.
    n_neg = int(np.sum(y_pred < 0))
    if n_neg:
        print(f"     note: {n_neg}/{len(y_pred)} design points predict < 0 "
              f"(min {y_pred.min():.2f}) — surrogate extrapolating, left unclipped")

    np.save(adir / "gt_predictions.npy", y_pred)
    np.save(adir / "gt_predictions_std.npy", y_std)
    with open(adir / "gt_model.pkl", "wb") as f:
        pickle.dump({"model": model, "scaler": scaler}, f)

    print(f"  -- unit '{unit.name}': fit on {len(X_train)} pts "
          f"(log={log_transform}) | pred {y_pred.min():.2f}–{y_pred.max():.2f} "
          f"| mean σ {y_std.mean():.2f} | LML {model.model.log_marginal_likelihood_value_:.1f}")


def run(mod: Modality, kernel, n_restarts, force_log, grid_search, cv, grid_restarts) -> None:
    print(f"\n=== GT surrogate: {mod.name} (gt_scope={mod.gt_scope}) ===")
    for unit in mod.gt_units():
        fit_unit(unit, kernel, n_restarts, force_log, grid_search, cv, grid_restarts)


def main() -> None:
    p = argparse.ArgumentParser(description="Fit GT surrogate per GT-unit")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--modality")
    g.add_argument("--all", action="store_true")
    p.add_argument("--kernel", choices=list(KERNEL_GRIDS), default="RBF_W")
    p.add_argument("--n-restarts", type=int, default=20)
    p.add_argument("--log-transform", action="store_true",
                   help="Force log10-space fit (overrides per-modality config flag).")
    p.add_argument("--grid-search", action="store_true")
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--grid-restarts", type=int, default=_GRID_RESTARTS,
                   help=f"Optimizer restarts per CV fit during --grid-search "
                        f"(default {_GRID_RESTARTS}; cost is linear in this).")
    args = p.parse_args()

    mods = load_config().values() if args.all else [get_modality(args.modality)]
    for mod in mods:
        if mod.families:
            run(mod, args.kernel, args.n_restarts, args.log_transform,
                args.grid_search, args.cv, args.grid_restarts)


if __name__ == "__main__":
    main()
