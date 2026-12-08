#!/usr/bin/env python3
"""
Diagnostic — measurement-noise budget for a modality.

Answers: how noisy are these measurements, is the noise uniform, and how much
of the apparent model error is irreducible?

Panels
------
(a) Replicate spread: every repeated measurement's deviation from its own
    coordinate mean, against that mean.  If the fan widens to the right, the
    noise scales with the signal (heteroscedastic) and a single noise number is
    a fiction.
(b) Noise vs signal: per-bin pooled within-coordinate std.
(c) Ceiling: the r2_sparse band implied by the estimates in noise.py, with each
    family's achieved final r2_sparse for context -- i.e. how close the
    campaigns got to the best achievable score.

Reads the stage-1/2 outputs; run build_ground_truth.py and fit_gt_model.py
first.  Changes nothing -- purely diagnostic.

Usage:
    python diagnose_noise.py --modality diameter
    python diagnose_noise.py --modality diameter --ext png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import Modality, axis_label, fmt_value, get_modality, load_config
from build_ground_truth import load_measured
from noise import (ceiling_band, ceiling_estimates, load_unit_model,
                   pooled_within_coord_std)

# Okabe-Ito: a published colourblind-safe pair.
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREY = "0.45"


def replicate_measurements(unit) -> pd.DataFrame:
    """Every individual measurement, tagged with its coordinate group.

    Routed through build_ground_truth.load_measured rather than reading the CSVs
    directly, so these values land in the SAME reporting unit as
    ground_truth.csv.  Reading them raw put pixel-scale deviations and
    micrometre-scale per-coordinate stds on one pair of axes in panels (a)/(b).
    """
    frames = [load_measured(rep.path, unit.coord_cols, unit.target_col, unit)
              for rep in unit.replicates if rep.path.exists()]
    return pd.concat(frames, ignore_index=True)


def binned_noise(y_mean: np.ndarray, dev: np.ndarray, n_bins: int = 6):
    """Std of deviations per quantile bin of the coordinate mean."""
    edges = np.quantile(y_mean, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    centres, stds = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y_mean >= lo) & (y_mean <= hi)
        if m.sum() >= 3:
            centres.append(0.5 * (lo + hi))
            stds.append(dev[m].std())
    return np.array(centres), np.array(stds)


def run(mod: Modality, ext: str) -> None:
    print(f"\n=== Noise budget: {mod.name} ===")
    for unit in mod.gt_units():
        gt = pd.read_csv(unit.analysis_dir / "ground_truth.csv")
        gt_dense = np.load(unit.analysis_dir / "gt_predictions.npy")
        t = unit.target_col

        # --- per-measurement deviation from its coordinate mean ---
        raw = replicate_measurements(unit)
        grp = raw.groupby(unit.coord_cols)[t]
        raw["_mean"] = grp.transform("mean")
        raw["_count"] = grp.transform("count")
        rep = raw[raw["_count"] > 1].copy()
        rep["_dev"] = rep[t] - rep["_mean"]

        pooled, dof, n_rep = pooled_within_coord_std(gt, t)
        est = ceiling_estimates(gt, gt_dense, t, model=load_unit_model(unit))
        lo, hi = ceiling_band(est)

        print(f"  -- unit '{unit.name}' --")
        print(f"     repeated coords {n_rep} ({dof} dof) | pooled noise std {pooled:.2f}")
        for k, v in est.items():
            print(f"     ceiling[{k:9s}] r2={v['r2']:.3f} rmse={v['rmse']:.2f}  ({v['detail']})")
        print(f"     => r2_sparse band {lo:.3f}–{hi:.3f}")

        if rep.empty:
            print("     NOTE: no repeated coordinates — noise cannot be estimated; "
                  "skipping figure.")
            continue

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

        # (a) the fan
        ax = axes[0]
        ax.axhline(0, color="0.7", lw=1)
        ax.scatter(rep["_mean"], rep["_dev"], s=14, alpha=0.55, color=BLUE,
                   edgecolor="none")
        c, s = binned_noise(rep["_mean"].values, rep["_dev"].values)
        if len(c):
            ax.plot(c, s, "-", color=VERMILLION, lw=2, label="±1 binned noise std")
            ax.plot(c, -s, "-", color=VERMILLION, lw=2)
        ax.set_xlabel(axis_label(mod, f"coordinate mean {t}"))
        ax.set_ylabel(axis_label(mod, "deviation of single measurement"))
        ax.set_title(f"(a) replicate spread\n{n_rep} repeated coords, "
                     f"pooled std {fmt_value(mod, pooled)}", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)

        # (b) noise vs signal
        ax = axes[1]
        multi = gt[gt[f"{t}_count"] > 1]
        ax.scatter(multi[f"{t}_mean"], multi[f"{t}_std"], s=14, alpha=0.5,
                   color=BLUE, edgecolor="none", label="per-coord std")
        if len(c):
            ax.plot(c, s, "-o", color=VERMILLION, lw=2, ms=5, label="binned pooled std")
        ax.axhline(pooled, color=GREY, ls="--", lw=1.2,
                   label=f"single global std ({fmt_value(mod, pooled)})")
        ax.set_xlabel(axis_label(mod, f"coordinate mean {t}"))
        ax.set_ylabel(axis_label(mod, "within-coordinate std"))
        ax.set_title("(b) noise vs signal\nis one noise number defensible?", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        # (c) the ceiling
        ax = axes[2]
        ax.axhspan(lo, hi, color=GREY, alpha=0.2, linewidth=0,
                   label=f"noise ceiling {lo:.2f}–{hi:.2f}")
        for k, v in est.items():
            ax.axhline(v["r2"], color=GREY, ls=":", lw=1)
            ax.text(0.02, v["r2"], f" {k} {v['r2']:.3f}", fontsize=7,
                    va="bottom", transform=ax.get_yaxis_transform())
        mcsv = mod.analysis_dir / "cycle_metrics.csv"
        if mcsv.exists():
            m = pd.read_csv(mcsv)
            last = m.loc[m.groupby(["family", "replicate"])["cycle"].idxmax()]
            fam_r2 = last.groupby("family")["r2_sparse"].mean().sort_values()
            ax.scatter(range(len(fam_r2)), fam_r2.values, s=70, color=VERMILLION,
                       zorder=3, label="achieved (final cycle)")
            ax.set_xticks(range(len(fam_r2)))
            ax.set_xticklabels(fam_r2.index, rotation=20, ha="right", fontsize=8)
            ax.set_xlim(-0.6, len(fam_r2) - 0.4)
        else:
            ax.set_xticks([])
        ax.set_ylabel("$R^2$ vs sparse GT")
        ax.set_title("(c) how much is achievable?\nsmooth model vs noisy measurement",
                     fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.25, axis="y")

        fig.suptitle(f"{mod.name} — measurement noise budget"
                     + (f" [{unit.name}]" if unit.name != "_pooled_" else ""),
                     fontsize=13)
        fig.tight_layout()
        mod.figures_dir.mkdir(parents=True, exist_ok=True)
        suffix = "" if unit.name == "_pooled_" else f"_{unit.name}"
        out = mod.figures_dir / f"noise_budget{suffix}.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"     Saved {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Measurement-noise budget diagnostic")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--modality")
    g.add_argument("--all", action="store_true")
    p.add_argument("--ext", default="svg", help="figure format (svg/png/pdf)")
    args = p.parse_args()

    mods = load_config().values() if args.all else [get_modality(args.modality)]
    for mod in mods:
        if mod.families:
            run(mod, args.ext)


if __name__ == "__main__":
    main()
