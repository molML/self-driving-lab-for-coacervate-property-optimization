#!/usr/bin/env python3
"""
Measurement-noise model and the sparse-metric noise ceiling.

Why this exists
---------------
The *_sparse metrics compare a SMOOTH model prediction against RAW measurements
(690 of the 751 diameter GT coords are a single reading).  A perfect model --
one that knew the true landscape exactly -- would predict the true value, not
the noisy reading, and would still be charged the measurement error.  So RMSE
cannot fall below roughly the noise std and r2_sparse cannot reach 1.0.
Reporting r2_sparse without that reference makes a near-optimal model look
mediocre.

Three independent estimates of the ceiling are produced, because no single one
is authoritative:

  direct     Pooled within-coordinate std across coords measured more than once.
             Measured rather than modelled, so it is the most defensible, but it
             rests on relatively few repeated coords.
  gpr        The fitted WhiteKernel noise level of the GT surrogate.  Uses all
             the data, but absorbs any landscape structure the kernel cannot
             represent, so it is an upper bound on pure measurement noise.
  in_sample  The GT surrogate scored against the sparse GT directly.  The most
             optimistic: the surrogate was fit on these same points.

They bracket the truth; report the band, not a single confident line.

R2 ceilings for `direct`/`gpr` follow from  R2 = 1 - noise_var / total_var.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from _common import GTUnit


def pooled_within_coord_std(gt: pd.DataFrame, target_col: str) -> tuple[float, int, int]:
    """Pooled std of repeated measurements at identical coordinates.

    Returns (pooled_std, dof, n_coords_with_repeats).  This is a direct,
    model-free estimate of measurement noise.  Returns (nan, 0, 0) when nothing
    was measured twice -- which is itself worth surfacing, since it means the
    noise cannot be estimated from the data at all.
    """
    n = gt[f"{target_col}_count"].values
    s = gt[f"{target_col}_std"].values
    rep = n > 1
    if not rep.any():
        return float("nan"), 0, 0
    dof = n[rep] - 1
    pooled = float(np.sqrt(np.sum(dof * s[rep] ** 2) / np.sum(dof)))
    return pooled, int(dof.sum()), int(rep.sum())


def white_noise_std(model, y_train: np.ndarray) -> float | None:
    """Measurement-noise std implied by the surrogate's fitted WhiteKernel.

    The GPR is fit with normalize_y=True, so sklearn standardises y internally
    and noise_level is a variance in those normalised units; converting back
    means multiplying the std by y_train.std().
    """
    try:
        params = model.model.kernel_.get_params(deep=True)
    except AttributeError:
        return None
    for name, val in params.items():
        if name.endswith("noise_level") and isinstance(val, (int, float)):
            return float(np.sqrt(val) * y_train.std())
    return None


def ceiling_estimates(gt: pd.DataFrame, gt_dense: np.ndarray, target_col: str,
                      model=None) -> dict:
    """All available ceiling estimates for one GT unit.

    Any estimate whose inputs are unavailable is omitted rather than faked.
    """
    idx = gt["row_idx"].values.astype(int)
    y = gt[f"{target_col}_mean"].values
    total_var = float(np.var(y))
    out: dict = {}

    pooled, dof, n_rep = pooled_within_coord_std(gt, target_col)
    if np.isfinite(pooled):
        out["direct"] = {
            "noise_std": pooled,
            "rmse": pooled,
            "r2": 1.0 - pooled ** 2 / total_var,
            "detail": f"{n_rep} repeated coords, {dof} dof",
        }

    if model is not None:
        ns = white_noise_std(model, y)
        if ns is not None:
            out["gpr"] = {
                "noise_std": ns,
                "rmse": ns,
                "r2": 1.0 - ns ** 2 / total_var,
                "detail": "fitted WhiteKernel",
            }

    resid = gt_dense[idx] - y
    out["in_sample"] = {
        "noise_std": float(np.sqrt(np.mean(resid ** 2))),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "r2": float(r2_score(y, gt_dense[idx])),
        "detail": "surrogate vs sparse GT (optimistic: in-sample)",
    }
    return out


def ceiling_band(est: dict) -> tuple[float, float]:
    """(low, high) R2 band spanning the available estimates."""
    r2s = [e["r2"] for e in est.values()]
    return min(r2s), max(r2s)


def ceiling_frame(unit_name: str, est: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {"unit": unit_name, "estimator": k, "noise_std": v["noise_std"],
         "rmse_ceiling": v["rmse"], "r2_ceiling": v["r2"], "detail": v["detail"]}
        for k, v in est.items()
    ])


def load_unit_model(unit: GTUnit):
    """The pickled surrogate for a unit, or None if not fitted yet."""
    import pickle
    p = unit.analysis_dir / "gt_model.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)["model"]
