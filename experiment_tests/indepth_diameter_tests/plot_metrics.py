#!/usr/bin/env python3
"""
Stage 4 — Plots per modality.

(A) Metric-vs-cycle:  RMSE and R2 (dense & sparse) against cycle, one line per
    FAMILY.  When a family has multiple replicates (pooled modalities) the line
    is their mean with a +/-1 std band; single-replicate families (e.g. per-salt
    particle-count) are a single labelled line.
    -> figures/<modality>/metrics_vs_cycle.<ext>

(B) Milestone correlation scatters:  at start / middle / final cycle, the
    family-mean model prediction vs that family's GT (y=x line, R2 annotated).
    Produced as two SEPARATE figures per modality (sparse / dense).
    For gt_scope=per_family each family is scored against its OWN GT.
    -> figures/<modality>/scatter_milestones_{sparse,dense}.<ext>

Inputs : analysis/<modality>/cycle_metrics.csv + each GT unit's
         {ground_truth.csv, gt_predictions.npy} + the pulled predictions.
Usage:
    python plot_metrics.py --modality diameter
    python plot_metrics.py --all --ext png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Polygon
from sklearn.metrics import r2_score

from _common import (FAMILY_COLORS, Modality, axis_label, fmt_value, get_modality,
                     load_config)
from compute_cycle_metrics import load_prediction
from noise import ceiling_estimates, load_unit_model

METRIC_PANELS = [
    ("rmse_dense", "RMSE vs dense GT"),
    ("rmse_sparse", "RMSE vs sparse GT"),
    ("mae_dense", "MAE vs dense GT"),
    ("mae_sparse", "MAE vs sparse GT"),
    ("r2_dense", "R$^2$ vs dense GT"),
    ("r2_sparse", "R$^2$ vs sparse GT"),
]

# x-axis choices.  n_points ("how accuracy improves with added data") is an exact
# linear relabelling of cycle here -- every replicate validates a fixed batch, so
# n_points = batch * (cycle + 1) -- but it is the axis the model-quality question
# is actually about, so it is offered as a first-class choice rather than a
# second figure showing the same curve.
X_AXES = {
    "cycle": "cycle",
    "n_points": "validated training points",
}


def family_colors(families):
    return {fam: FAMILY_COLORS[i % len(FAMILY_COLORS)]
            for i, fam in enumerate(sorted(families))}


# ---------------------------------------------------------------- (A) metrics
def load_ceiling(mod: Modality) -> pd.DataFrame | None:
    p = mod.analysis_dir / "noise_ceiling.csv"
    return pd.read_csv(p) if p.exists() else None


def shade_ceiling(ax, metric: str, ceil: pd.DataFrame | None) -> bool:
    """Shade the noise-limited ceiling band on a *_sparse panel.

    Only the sparse metrics have a ceiling: there the reference is raw noisy
    measurement, which a smooth prediction can never reproduce.  The dense
    reference IS the surrogate, so its ceiling is a trivial 1.0 and shading it
    would be meaningless.  Drawn as a band across the estimates rather than a
    single line -- see noise.py for why none of them is authoritative.
    """
    # MAE is deliberately NOT shaded: noise_ceiling.csv carries an RMSE and an R2
    # ceiling, and converting either to an MAE floor needs a distributional
    # assumption (E|e| = sigma*sqrt(2/pi) only for Gaussian noise).  The RMSE/MAE
    # ratio measured here (~1.47, vs 1.25 for Gaussian) says that assumption does
    # not hold, so an MAE band would be an invented number.
    if ceil is None or not metric.endswith("_sparse") or metric.startswith("mae"):
        return False
    col = "r2_ceiling" if metric.startswith("r2") else "rmse_ceiling"
    lo, hi = ceil[col].min(), ceil[col].max()
    ax.axhspan(lo, hi, color="0.45", alpha=0.18, linewidth=0, zorder=0)
    ax.axhline(hi if metric.startswith("r2") else lo, color="0.35", ls=":", lw=1, zorder=1)
    return True


def plot_metrics_vs_cycle(mod: Modality, df: pd.DataFrame, out_path, x="cycle"):
    colors = family_colors(df["family"].unique())
    ceil = load_ceiling(mod)
    panels = [p for p in METRIC_PANELS if p[0] in df.columns]
    nrow = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(11, 4 * nrow), sharex=True,
                             squeeze=False)
    flat = axes.ravel()

    shaded = False
    for ax, (metric, title) in zip(flat, panels):
        for fam, fam_df in df.groupby("family"):
            g = fam_df.groupby(x)[metric].agg(["mean", "std"]).reset_index()
            std = g["std"].fillna(0.0)
            ax.plot(g[x], g["mean"], "-o", ms=3, color=colors[fam],
                    label=mod.family_label(fam))
            if (std > 0).any():
                ax.fill_between(g[x], g["mean"] - std, g["mean"] + std,
                                color=colors[fam], alpha=0.18, linewidth=0)
        shaded |= shade_ceiling(ax, metric, ceil)
        ax.set_title(title)
        # RMSE and MAE are magnitudes and carry the reporting unit; R2 is
        # dimensionless and must NOT be labelled with one.
        name = metric.split("_")[0].upper()
        ax.set_ylabel("R$^2$" if metric.startswith("r2") else axis_label(mod, name))
        ax.grid(alpha=0.25)
    for ax in flat[len(panels):]:      # odd panel count -> blank the leftover
        ax.axis("off")
    for ax in flat[max(0, len(panels) - 2):len(panels)]:
        ax.set_xlabel(X_AXES[x])
    handles, labels = flat[0].get_legend_handles_labels()
    if shaded:
        handles.append(Patch(facecolor="0.45", alpha=0.18))
        lab = "noise ceiling (sparse)"
        if ceil is not None:
            lab += (f" — RMSE floor {fmt_value(mod, float(ceil['rmse_ceiling'].min()))}"
                    f"–{fmt_value(mod, float(ceil['rmse_ceiling'].max()))}")
        labels.append(lab)
    flat[0].legend(handles, labels, title="campaign", fontsize=8)
    fig.suptitle(f"{mod.name} — model quality vs {X_AXES[x]} "
                 f"(mean ± std across replicates where available)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ------------------------------------------------------------ (B) scatters
def pick_milestones(cycles: np.ndarray) -> list[int]:
    cycles = np.sort(np.unique(cycles))
    if len(cycles) == 0:
        return []
    if len(cycles) <= 3:
        return [int(c) for c in cycles]
    return [int(cycles[0]), int(cycles[len(cycles) // 2]), int(cycles[-1])]


def family_predictions(reps, cycle, pred_offset, n_pool, unit=None):
    """Each replicate's prediction at `cycle` -- NOT averaged.

    Replicate surfaces are not averaged before scoring: independent noisy
    surfaces cancel each other's errors, so the mean surface would outscore
    every replicate that actually ran and disagree with metrics_vs_cycle (which
    averages per-replicate R2).  No campaign produced the mean surface, so the
    replicates themselves are plotted.
    """
    return [p for rep in reps
            if (p := load_prediction(rep, cycle + pred_offset, unit)) is not None
            and p.shape[0] == n_pool]


def sparse_noise_std(unit) -> float | None:
    """Measurement-noise std to draw as a +/-1 sigma band around y=x.

    Uses the SAME pooled within-coordinate std that produces the `direct` R2
    ceiling, so the band and the reported ceiling tell one story: a point inside
    the band is indistinguishable from a perfect prediction given measurement
    error.  Noise is actually proportional (~11-16% CV), so a constant-width band
    is an approximation -- but matching the reported ceiling matters more here
    than tracking the heteroscedasticity, which diagnose_noise.py already shows.
    """
    try:
        gt = pd.read_csv(unit.analysis_dir / "ground_truth.csv")
        dense = np.load(unit.analysis_dir / "gt_predictions.npy")
        est = ceiling_estimates(gt, dense, unit.target_col,
                                model=load_unit_model(unit))
    except (FileNotFoundError, KeyError):
        return None
    return est["direct"]["noise_std"] if "direct" in est else None


# The two shaded regions in the sparse scatters encode different KINDS of thing
# and overlap in the lower-left corner, so they must be told apart at a glance:
#   * noise band -> neutral GREY, soft, no edge: a statistical tolerance corridor.
#   * threshold  -> light VIOLET + a dashed violet edge: a hard categorical
#                   exclusion.
#
# This was a 45 deg hatch, which separated the two by fill FORM and survived
# greyscale print -- but matplotlib writes hatches as SVG <pattern> defs and
# Illustrator drops them, leaving the region empty.  A flat fill is the portable
# choice.  Export to PDF instead of SVG if a hatch is ever wanted back.
#
# Violet is the one hue free here: it is far from all four Okabe-Ito family
# colours (blue / orange / green / sky) so it cannot be mistaken for a campaign,
# and it is chromatic, so it separates from the neutral grey band on hue rather
# than on lightness -- the two composite to #E2DCEC and #E9E9E9 on white, which
# is a deliberately small lightness step: chrome must not out-shout the data.
# That step alone is too small under CVD, which is fine because identity here is
# never colour-alone -- the regions differ in SHAPE (axis-aligned L vs diagonal
# corridor) and the violet one carries a dashed chromatic edge.
THRESHOLD_FILL = "#7B5EA7"      # violet: not a family colour, not neutral
THRESHOLD_ALPHA = 0.13          # low: a background wash, never a data layer.
                                # 0.22 was tried and is too strong: it out-shouts
                                # the points and swamps the grey band in the corner
                                # where the two regions overlap.
NOISE_FILL = "0.45"
NOISE_ALPHA = 0.16


def shade_threshold(ax, thr):
    """Mark the region below the classification threshold on BOTH axes.

    The image-analysis pipeline does not classify an object below
    `thr` as a coacervate, so:
      * on the GT axis the band is structurally EMPTY -- no measurement can land
        there (a well with nothing above threshold is recorded as 0, not as a
        small diameter), which is why the truth is 0-or->=thr with a gap;
      * on the prediction axis it is the model's implicit "no coacervate here"
        region -- a prediction inside it is the surrogate reproducing the same
        decision, not an error of magnitude.
    Annotation only: no metric in this pipeline is altered by the threshold.

    CALL THIS LAST, after every artist that should set the scale.  The region is
    drawn as ONE L-shaped patch in AXES coordinates, which fixes two defects of
    the obvious axvspan/axhspan pair:

      * spans live in DATA coordinates, so they feed the autoscaler and quietly
        drag both limits out to the span's own corner (~0.5 um of empty margin
        here).  An axes-coordinate patch cannot touch the data limits, and the
        limits are frozen below before it is added, so the region ends exactly
        at the spines and the plotted range is the data's.
      * two overlapping spans double the fill's opacity where they cross, so
        the corner came out darker than the arms.  One path = one flat tone.
    """
    if not thr:
        return False
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xlim(x0, x1)          # freeze: nothing added after this rescales
    ax.set_ylim(y0, y1)
    fx = min(max((thr - x0) / (x1 - x0), 0.0), 1.0)
    fy = min(max((thr - y0) / (y1 - y0), 0.0), 1.0)
    if fx <= 0.0 and fy <= 0.0:  # threshold off-panel: nothing to mark
        return False
    # The excluded set is the whole panel MINUS the quadrant above thr on both
    # axes, i.e. this L traced anticlockwise from the bottom-left corner.
    verts = [(0, 0), (1, 0), (1, fy), (fx, fy), (fx, 1), (0, 1)]
    # zorder 1: above the noise band (0) so the wash stays legible where the two
    # regions overlap, below the data points (2+) so it never obscures them.
    ax.add_patch(Polygon(verts, closed=True, transform=ax.transAxes,
                         facecolor=THRESHOLD_FILL, edgecolor="none",
                         alpha=THRESHOLD_ALPHA, linewidth=0, zorder=1))
    ax.axhline(thr, color=THRESHOLD_FILL, ls=(0, (4, 3)), lw=0.9, zorder=1)
    ax.axvline(thr, color=THRESHOLD_FILL, ls=(0, (4, 3)), lw=0.9, zorder=1)
    return True


def plot_scatter_milestones(mod, df, flavour, out_path, pred_offset):
    """flavour in {'sparse', 'dense'}. Each family scored vs its own GT unit."""
    families = sorted(df["family"].unique())
    colors = family_colors(families)
    milestones = {fam: pick_milestones(df[df["family"] == fam]["cycle"].values)
                  for fam in families}
    ncols = max((len(m) for m in milestones.values()), default=0)
    if ncols == 0:
        print(f"  No cycles to plot for {flavour} scatter.")
        return

    fig, axes = plt.subplots(len(families), ncols,
                             figsize=(3.2 * ncols, 3.2 * len(families)),
                             squeeze=False)

    # Defined up front so the caption below is well-defined even if every family
    # is skipped; noise/n_zero are then overwritten per family (identical across
    # families under gt_scope=pooled, which shares one GT).
    noise, n_zero = None, 0
    thr = mod.detection_threshold

    for r, fam in enumerate(families):
        unit = mod.unit_for_family(fam)
        gt = pd.read_csv(unit.analysis_dir / "ground_truth.csv")
        gt_dense = np.load(unit.analysis_dir / "gt_predictions.npy")
        sparse_idx = gt["row_idx"].values.astype(int)
        sparse_val = gt[f"{unit.target_col}_mean"].values
        n_pool = gt_dense.shape[0]
        reps = [rep for rep in unit.replicates if rep.family == fam]

        noise = sparse_noise_std(unit) if flavour == "sparse" else None
        thr = unit.detection_threshold
        # Censored points: the pipeline found no object above the classification
        # threshold, so GT=0 means "no coacervate", NOT "a particle of size 0".
        # They are drawn as their own category rather than as ordinary points at
        # y=0, because the quantity plotted on the x axis is a classification
        # outcome there and a diameter everywhere else.
        censored = (sparse_val <= 0) if flavour == "sparse" else None
        n_zero = int(censored.sum()) if censored is not None else 0

        cyc_list = milestones[fam]
        for c in range(ncols):
            ax = axes[r][c]
            if c >= len(cyc_list):
                ax.axis("off")
                continue
            cyc = cyc_list[c]
            preds = family_predictions(reps, cyc, pred_offset, n_pool, unit)
            if not preds:
                ax.axis("off")
                continue

            if flavour == "sparse":
                x_true = sparse_val
                y_reps = [p[sparse_idx] for p in preds]
            else:
                x_true = gt_dense
                y_reps = list(preds)

            r2s = [r2_score(x_true, y) for y in y_reps]
            y_pred = np.concatenate(y_reps)
            x_all = np.tile(x_true, len(y_reps))
            lo = float(min(x_true.min(), y_pred.min()))
            hi = float(max(x_true.max(), y_pred.max()))
            # Censoring is a property of the RAW measurements, so it applies to
            # the sparse flavour only; the dense reference is the continuous
            # surrogate and has no censored points.
            cens = censored if censored is not None else np.zeros(len(x_true), bool)
            cens_all = np.tile(cens, len(y_reps))
            # Noise band FIRST, so points read against it rather than over it.
            # Inside the band = indistinguishable from perfect, given measurement
            # error.  Without it a reader scores the vertical spread as model
            # failure when much of it is irreducible.
            if noise:
                ax.fill_between([lo, hi], [lo - noise, hi - noise],
                                [lo + noise, hi + noise],
                                color=NOISE_FILL, alpha=NOISE_ALPHA,
                                linewidth=0, zorder=0)
            # All replicates overlaid: the visible vertical spread at a given GT
            # value is the real replicate-to-replicate disagreement, which the
            # averaged surface concealed.
            ax.scatter(x_all[~cens_all], y_pred[~cens_all], s=7, alpha=0.28,
                       color=colors[fam], edgecolor="none", zorder=2)
            # Censored coords: open downward triangles, so they read as "no
            # coacervate" rather than as measurements sitting on the axis.  Only
            # their y (the model's prediction) carries a magnitude.
            if cens_all.any():
                ax.scatter(x_all[cens_all], y_pred[cens_all], s=14, marker="v",
                           facecolor="none", edgecolor=colors[fam], linewidths=0.5,
                           alpha=0.45, zorder=4)
            ax.plot([lo, hi], [lo, hi], "k--", lw=1, zorder=3)
            # LAST: freezes the limits and fills to the spines (see docstring).
            shade_threshold(ax, thr)
            # CAUTION: read "% within noise" as a RELATIVE progress measure only.
            # Do NOT compare it to the ~68% a perfect model would score under
            # Gaussian noise: the band is constant-width while the real noise is
            # proportional (~11-16% CV), so it over-covers the low-diameter
            # region where most points sit, and the sparse truth is a pooled MEAN
            # (variance sigma^2/n) at replicated coordinates.  Both inflate this
            # number.  It is meaningful across cycles, not against 68%.
            # Censored points are excluded here: their x is a classification
            # outcome, not a diameter, so a residual against it is not a
            # measurement error and the noise band does not apply.
            inside = (np.abs(y_pred[~cens_all] - x_all[~cens_all]) <= noise).mean() \
                if noise and (~cens_all).any() else None
            # How often the surrogate reproduces the image analysis' decision
            # rule at the coords where no coacervate formed.  This is the right
            # score for those points -- they are a yes/no outcome, and asking a
            # regression to hit "0" on them is asking the wrong question.
            recovered = (y_pred[cens_all] < thr).mean() \
                if (thr and cens_all.any()) else None
            # Report R2 the same way metrics_vs_cycle does -- mean +/- std of the
            # PER-REPLICATE scores -- so the two figures cannot disagree, and add
            # the worst replicate, which is the number the seed-model argument
            # actually rests on.
            title = (f"{mod.family_label(fam)} — cycle {cyc}  "
                     f"(n={len(r2s)} reps)\n"
                     f"$R^2$={np.mean(r2s):.3f}±{np.std(r2s):.3f}  "
                     f"worst {min(r2s):.3f}")
            if inside is not None:
                title += f"  ·  {inside:.0%} in noise"
            if recovered is not None:
                title += (f"\n{recovered:.0%} of {n_zero} no-coacervate coords "
                          f"predicted < {fmt_value(mod, thr)}")
            ax.set_title(title, fontsize=8)
            if r == len(families) - 1:
                ax.set_xlabel(axis_label(mod, f"GT ({flavour})"))
            if c == 0:
                ax.set_ylabel(axis_label(mod, "model prediction"))

    # Name the features a reader will otherwise mis-read: the x=0 stripe (a
    # classification outcome, not a measured diameter of zero), the shaded band
    # (structurally unreachable on the GT axis), and the compression at high
    # values (the GP declining to chase noise spikes, not systematic bias).
    sub = []
    if noise:
        sub.append(f"grey band = ±1σ measurement noise ({fmt_value(mod, noise)})")
    if thr:
        sub.append(f"violet = below the {fmt_value(mod, thr)} classification threshold "
                   f"(nothing smaller is called a coacervate)")
    if n_zero:
        sub.append(f"open ▽ = {n_zero} coords where no coacervate formed "
                   f"(GT=0 is that outcome, not a measured diameter)")
    fig.suptitle(f"{mod.name} — prediction vs GT ({flavour}) at milestone cycles "
                 f"(all replicates overlaid)"
                 + ("\n" + "\n".join(sub) if sub else ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {out_path}")


def run(mod: Modality, ext: str, pred_offset: int, x_axes: list[str]) -> None:
    print(f"\n=== Plots: {mod.name} ===")
    metrics_csv = mod.analysis_dir / "cycle_metrics.csv"
    if not metrics_csv.exists():
        raise SystemExit(f"Missing {metrics_csv}; run compute_cycle_metrics.py first.")
    df = pd.read_csv(metrics_csv)
    mod.figures_dir.mkdir(parents=True, exist_ok=True)

    for x in x_axes:
        plot_metrics_vs_cycle(mod, df, mod.figures_dir / f"metrics_vs_{x}.{ext}", x=x)
    plot_scatter_milestones(mod, df, "sparse",
                            mod.figures_dir / f"scatter_milestones_sparse.{ext}", pred_offset)
    plot_scatter_milestones(mod, df, "dense",
                            mod.figures_dir / f"scatter_milestones_dense.{ext}", pred_offset)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot per-cycle metrics and milestone scatters")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--modality")
    g.add_argument("--all", action="store_true")
    p.add_argument("--ext", default="svg", help="figure format (svg/png/pdf)")
    p.add_argument("--pred-offset", type=int, default=1,
                   help="Must match compute_cycle_metrics.py (default 1).")
    p.add_argument("--x-axis", choices=list(X_AXES) + ["both"], default="both",
                   help="Plot metrics against cycle, validated-point count, or both.")
    args = p.parse_args()

    x_axes = list(X_AXES) if args.x_axis == "both" else [args.x_axis]
    mods = load_config().values() if args.all else [get_modality(args.modality)]
    for mod in mods:
        if mod.families:
            run(mod, args.ext, args.pred_offset, x_axes)


if __name__ == "__main__":
    main()
