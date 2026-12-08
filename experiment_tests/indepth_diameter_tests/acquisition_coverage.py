#!/usr/bin/env python3
"""
Diagnostic — where each campaign family SAMPLED, and how well it predicts there.

Motivation
----------
Families in a targeted campaign do not explore the landscape uniformly: a
targeted acquisition concentrates its budget near its own target value, so a
family aiming at a low target spends most of its points in a low-signal region.
Global RMSE/R2 is computed over the WHOLE design space and therefore charges a
family for regions its acquisition deliberately never visited.  This script makes
that explicit by stratifying both quantities on the same bands of true target
value:

  (a) sampling density -- % of a family's validated points falling in each band
  (b) predictive error -- RMSE/MAE of its FINAL model, restricted to each band

Read them together.  A family whose error is high only in bands it barely
sampled is under-informed, not broken.  A family whose error is high in a band it
sampled heavily is a genuine model failure -- and the diameter data shows both
patterns, so do NOT assume the first without checking.

Bands default to quintiles of the GT (generalises across modalities); pass
--bands for explicit edges when the physical scale is meaningful.  When the
modality declares a `detection_threshold`, the default gains that threshold as
its first edge, so the "no coacervate" region is never averaged together with
real diameters -- they are different kinds of outcome and one RMSE over both
means nothing.

Reads stage-1/2/3 outputs; run build_ground_truth.py, fit_gt_model.py and
compute_cycle_metrics.py first.  Changes nothing the pipeline consumes.

Usage:
    python acquisition_coverage.py --modality diameter
    # µm bands placing each campaign target (3 / 6 / 9 µm) in its own band,
    # with everything below the classification threshold separated out:
    python acquisition_coverage.py --modality diameter --bands 0,2,4.5,7.5,10.5,1e9
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import Modality, GTUnit, axis_label, get_modality, load_config
from compute_cycle_metrics import cycle_folders, load_prediction, load_validated

# Okabe-Ito subset, chosen for all-pairs CVD separation (worst dE 21.1 under
# deuter/protan, worst normal-vision dE 18.4).  Sky blue's contrast on white is
# 2.31, below the 3.0 floor for graphical objects, so bars carry direct value
# labels and the same numbers are written to CSV -- identity and magnitude are
# never conveyed by colour alone.
FAMILY_COLORS = ["#0072B2", "#D55E00", "#009E73", "#56B4E9"]
GREY = "0.45"


def band_edges(y: np.ndarray, spec: str | None, thr: float | None = None) -> np.ndarray:
    if spec:
        return np.array([float(v) for v in spec.split(",")], dtype=float)
    edges = np.quantile(y, np.linspace(0, 1, 6))
    if thr:
        # Quantiles of a left-censored variable can straddle the threshold,
        # pooling "no coacervate formed" with genuine small diameters into one
        # band.  Forcing the threshold in as an edge keeps the two separable.
        edges = np.append(edges, thr)
    return np.unique(edges)


def _fmt_edge(v: float) -> str:
    """Edge label that survives non-integer edges (e.g. a 4.5 µm band bound)."""
    return f"{v:g}" if abs(v - round(v)) > 1e-9 else f"{v:.0f}"


def band_labels(edges: np.ndarray) -> list[str]:
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        out.append(f"{_fmt_edge(lo)}+" if hi >= 1e8
                   else f"{_fmt_edge(lo)}-{_fmt_edge(hi)}")
    return out


def family_validated(unit: GTUnit, fam: str) -> pd.DataFrame:
    """Every validated coordinate this family measured, pooled over reps/cycles."""
    frames = []
    for rep in (r for r in unit.replicates if r.family == fam and r.path.exists()):
        for _, cpath in cycle_folders(rep):
            v = load_validated(cpath, unit.target_col)
            if not v.empty and all(c in v.columns for c in unit.coord_cols):
                frames.append(v[unit.coord_cols].dropna())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def final_prediction(unit: GTUnit, fam: str, n_pool: int):
    """Family-mean prediction from the last cycle that has one."""
    reps = [r for r in unit.replicates if r.family == fam and r.path.exists()]
    cycles = [c for rep in reps for c, _ in cycle_folders(rep)]
    if not cycles:
        return None
    for cyc in sorted(set(cycles), reverse=True):
        preds = [p for rep in reps
                 if (p := load_prediction(rep, cyc, unit)) is not None
                 and p.shape[0] == n_pool]
        if preds:
            return np.mean(np.stack(preds), axis=0)
    return None


def run_unit(unit: GTUnit, bands_spec: str | None) -> pd.DataFrame:
    gt = pd.read_csv(unit.analysis_dir / "ground_truth.csv")
    dense = np.load(unit.analysis_dir / "gt_predictions.npy")
    idx = gt["row_idx"].values.astype(int)
    y = gt[f"{unit.target_col}_mean"].values
    coords_gt = gt[unit.coord_cols].values

    edges = band_edges(y, bands_spec, unit.detection_threshold)
    labels = band_labels(edges)
    gt_band = np.clip(np.digitize(y, edges[1:-1]), 0, len(labels) - 1)

    rows = []
    for fam in sorted({r.family for r in unit.replicates}):
        pred = final_prediction(unit, fam, dense.shape[0])
        V = family_validated(unit, fam)
        if pred is None or V.empty:
            print(f"     WARNING: {fam}: no prediction or no validated points (skipped)")
            continue
        p_sparse = pred[idx]
        # Assign each validated point to the band of its NEAREST GT coordinate.
        # Using the pooled GT mean rather than the point's own single reading
        # keeps the banding stable -- a single noisy measurement would otherwise
        # scatter points across bands.
        d = np.sqrt(((V.values[:, None, :] - coords_gt[None, :, :]) ** 2).sum(-1))
        samp_band = gt_band[d.argmin(1)]

        for b, lab in enumerate(labels):
            m = gt_band == b
            if not m.any():
                continue
            err = p_sparse[m] - y[m]
            rows.append({
                "unit": unit.name, "family": fam, "band": lab,
                "band_lo": edges[b], "band_hi": edges[b + 1],
                "n_gt": int(m.sum()),
                "n_sampled": int((samp_band == b).sum()),
                "pct_sampled": 100.0 * np.mean(samp_band == b),
                "rmse": float(np.sqrt(np.mean(err ** 2))),
                "mae": float(np.mean(np.abs(err))),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        print(f"  -- unit '{unit.name}' --")
        # reindex on `labels`, not the pivot's alphabetical sort, which would
        # print "10.5+" between "0-2" and "2-4.5".
        print(df.pivot(index="band", columns="family", values="pct_sampled")
                .reindex([b for b in labels if b in set(df["band"])])
                .round(1).to_string())
    return df


def plot_unit(df: pd.DataFrame, unit_name: str, out_path, mod=None) -> None:
    fams = sorted(df["family"].unique())
    bands = list(dict.fromkeys(df["band"]))
    colors = {f: FAMILY_COLORS[i % len(FAMILY_COLORS)] for i, f in enumerate(fams)}
    x = np.arange(len(bands))
    w = 0.8 / len(fams)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (col, title, ylab) in zip(axes, [
        ("pct_sampled", "(a) where each campaign SAMPLED", "% of campaign's validated points"),
        ("rmse", "(b) where each campaign is ACCURATE",
         axis_label(mod, "RMSE of final model") if mod else "RMSE of final model"),
    ]):
        for i, fam in enumerate(fams):
            sub = df[df["family"] == fam].set_index("band").reindex(bands)
            vals = sub[col].values
            pos = x + (i - (len(fams) - 1) / 2) * w
            ax.bar(pos, vals, w * 0.92, color=colors[fam],
                   label=(mod.family_label(fam) if mod else fam),
                   edgecolor="white", linewidth=1.2)
            for xp, v in zip(pos, vals):
                if np.isfinite(v):
                    # RMSE is now ~1-3 in reporting units, so "%.0f" would
                    # collapse every bar to the same label; percentages stay 0dp.
                    lab = f"{v:.0f}" if col == "pct_sampled" else f"{v:.2f}"
                    ax.text(xp, v, lab, ha="center", va="bottom",
                            fontsize=6.5, color="0.25")
        # Headroom so the direct value labels are never clipped by the axes box.
        ax.set_ylim(0, np.nanmax(df[col].values) * 1.12)
        ax.set_xticks(x)
        ax.set_xticklabels(bands, fontsize=9)
        ax.set_xlabel(axis_label(mod, "true target value band") if mod
                      else "true target value band")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25, axis="y")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    # n_gt annotation: how much of the landscape each band actually represents.
    counts = df.drop_duplicates("band").set_index("band").reindex(bands)["n_gt"]
    axes[0].legend(title="campaign", fontsize=8, frameon=False)
    axes[1].set_xlabel((axis_label(mod, "true target value band") if mod
                        else "true target value band") + "\n"
                       + "  ".join(f"n={int(c)}" for c in counts))

    fig.suptitle(f"acquisition coverage vs predictive error"
                 + (f" [{unit_name}]" if unit_name != "_pooled_" else ""), fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"     Saved {out_path}")


def run(mod: Modality, bands_spec, ext) -> None:
    print(f"\n=== Acquisition coverage: {mod.name} ===")
    frames = []
    for unit in mod.gt_units():
        df = run_unit(unit, bands_spec)
        if df.empty:
            continue
        frames.append(df)
        mod.figures_dir.mkdir(parents=True, exist_ok=True)
        suffix = "" if unit.name == "_pooled_" else f"_{unit.name}"
        plot_unit(df, unit.name, mod.figures_dir / f"acquisition_coverage{suffix}.{ext}", mod)
    if frames:
        out = mod.analysis_dir / "acquisition_coverage.csv"
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
        print(f"  Saved {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Sampling density vs error, by target band")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--modality")
    g.add_argument("--all", action="store_true")
    p.add_argument("--bands", default=None,
                   help="Explicit band edges in reporting units, e.g. for diameter "
                        "'0,2,4.5,7.5,10.5,1e9' (µm; one band per campaign target). "
                        "Default: quintiles of the GT.")
    p.add_argument("--ext", default="svg", help="figure format (svg/png/pdf)")
    args = p.parse_args()

    mods = load_config().values() if args.all else [get_modality(args.modality)]
    for mod in mods:
        if mod.families:
            run(mod, args.bands, args.ext)


if __name__ == "__main__":
    main()
