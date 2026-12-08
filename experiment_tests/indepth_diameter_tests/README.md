# In-depth analysis of the mean-diameter campaigns (SI)

Supplementary analysis for the paper, run on the **real SDL campaigns** that optimize
coacervate mean diameter. It checks how good the campaigns' Gaussian-process surrogate
models were, cycle by cycle, and how much of the remaining error is just measurement noise.

## What was done

1. **Ground truth (GT).** All measured points from every selected replicate are pooled
   into one GT over the shared 2D design space (Lys / Asp concentration, 6561 points).
   Measurements at the same coordinate are averaged. Diameters are converted from pixels
   to µm (`target_scale` in `config.yaml`).
2. **GT surrogate.** A GPR is fit on the pooled GT to get a dense reference landscape
   over the whole design space. `log_transform` is requested in `config.yaml` but is
   switched off automatically, because some GT values are 0 (no coacervate found). The
   fit is therefore on a linear scale, with predictions clipped at 0.
3. **Per-cycle metrics.** For each replicate and cycle, the campaign's stored model
   prediction is scored with RMSE / R² / MAE in two ways:
   - *dense*: against the GT surrogate over the full design space
   - *sparse*: against the raw pooled measurements only
4. **Plots.** Metrics vs cycle and vs number of points, one line per campaign family
   (mean ± std over replicates). Also prediction-vs-GT scatters at the first, middle and
   final cycle.
5. **Diagnostics.**
   - *Noise budget*: replicate spread, and the noise ceiling on sparse R²/RMSE
     (`noise.py`, `diagnose_noise.py`)
   - *ARD length scales*: per-axis variable relevance (`ard_relevance.py`)
   - *Acquisition coverage*: where each family sampled, and its error in those regions
     (`acquisition_coverage.py`)

Campaign families (defined in `config.yaml`):

| Family       | Campaign                                    | Replicates used |
|--------------|---------------------------------------------|-----------------|
| `general`    | RoboLab065: maximize diameter               | R4, R5, R6      |
| `target_3um` | RoboLab074: target 3 µm                     | R1, R2, R3      |
| `target_6um` | RoboLab075: target 6 µm                     | R2, R3, R4      |
| `target_9um` | RoboLab076: target 9 µm                     | R1, R2, R3      |

Replicates left out of the analysis are commented out in `config.yaml`. The `particles` and `uptake`
blocks in `config.yaml` are unused templates.

## Folder layout

```
indepth_diameter_tests/
├── config.yaml                # modalities, families, replicates, units
├── _common.py                 # shared utilities
├── pull_experiments.sh        # copies the needed files of each campaign into data/
├── inspect_pull.py            # lists pulled dirs/columns (helps fill config.yaml)
├── build_ground_truth.py      # stage 1
├── fit_gt_model.py            # stage 2
├── compute_cycle_metrics.py   # stage 3
├── plot_metrics.py            # stage 4
├── noise.py / diagnose_noise.py
├── ard_relevance.py
├── acquisition_coverage.py
├── data/diameter/             # raw campaign data (NOT tracked, see below)
├── analysis/diameter/         # pipeline outputs (CSV, GT predictions)
└── figures/diameter/          # figures used in the SI (PNG + PDF)
```

Not tracked in git (see `.gitignore`):
- `data/diameter/*`: raw campaign data (see "Data provenance")
- `analysis/diameter/gt_model.pkl`: the fitted GT surrogate (~4 MB)
- `figures/diameter/*.svg`: SVG versions of the figures (up to ~37 MB each)

## Reproducing

```bash
# 1. get the campaign data into data/diameter/ (see "Data provenance")
./pull_experiments.sh <SRC_BASE> 'RoboLab065_*' diameter   # repeat for 074, 075, 076

# 2. run the pipeline
python build_ground_truth.py    --modality diameter
python fit_gt_model.py          --modality diameter
python compute_cycle_metrics.py --modality diameter
python plot_metrics.py          --modality diameter

# 3. diagnostics (optional)
python diagnose_noise.py       --modality diameter
python ard_relevance.py        --modality diameter
python acquisition_coverage.py --modality diameter
```

### Regenerating the untracked outputs

`gt_model.pkl` is needed by `compute_cycle_metrics.py` and `diagnose_noise.py` for the
noise-ceiling estimate. It does **not** need the raw data: stage 2 only reads
`analysis/diameter/ground_truth.csv` and `analysis/diameter/design_space.csv`, which are
in the repository. The fit is seeded (`random_state=13`), so this rebuilds the same model:

```bash
python fit_gt_model.py --modality diameter
```

This also rewrites `gt_predictions.npy` / `gt_predictions_std.npy`.

The SVG figures come from the plotting scripts (`plot_metrics.py`, `diagnose_noise.py`,
`acquisition_coverage.py`). SVG is their default format; pass `--ext png` or
`--ext pdf` for the other formats. `plot_metrics.py` reads the campaigns' stored
predictions, so it needs `data/diameter/` in place.

Scripts use the repository's environment (`coacervopti` / `activereg`, numpy, pandas,
scikit-learn, matplotlib, pyyaml).

## Data provenance

The raw campaign data is **not included in this repository**, to keep it small. The
experimental data is available as described in the **Data Availability** section of the
paper:

> W. van den Hout *et al.*, *Self-Driving Laboratory for the Optimization of Coacervate
> Morphology and Cargo Partitioning*, ChemRxiv (2026).
> DOI: [10.26434/chemrxiv.15012687/v1](https://doi.org/10.26434/chemrxiv.15012687/v1)

The analysis expects each campaign in `data/diameter/<campaign_name>/`, keeping the
original folder name. Only these subfolders are needed (this is what
`pull_experiments.sh` copies):

```
<campaign_name>/
├── dataset/                           # base + per-cycle CSVs
└── cycles/cycle_*/machine_learning/   # stored predictions, validated points, config
```

Campaign folders used for this analysis (17 in total; ✱ = included in `config.yaml`):

```
RoboLab065_Lys100_Asp100_OptimizeDiameter_R1
RoboLab065_Lys100_Asp100_OptimizeDiameter_R2
RoboLab065_Lys100_Asp100_OptimizeDiameter_R3
RoboLab065_Lys100_Asp100_OptimizeDiameter_R4            ✱
RoboLab065_Lys100_Asp100_OptimizeDiameter_R5            ✱
RoboLab065_Lys100_Asp100_OptimizeDiameter_R6            ✱
RoboLab074_Lys100_Asp100_OptimizeDiameter_too_3um_R1    ✱
RoboLab074_Lys100_Asp100_OptimizeDiameter_too_3um_R2    ✱
RoboLab074_Lys100_Asp100_OptimizeDiameter_too_3um_R3    ✱
RoboLab075_Lys100_Asp100_OptimizeDiameter_too_6um_R1
RoboLab075_Lys100_Asp100_OptimizeDiameter_too_6um_R2    ✱
RoboLab075_Lys100_Asp100_OptimizeDiameter_too_6um_R3    ✱
RoboLab075_Lys100_Asp100_OptimizeDiameter_too_6um_R4    ✱
RoboLab075_Lys100_Asp100_OptimizeDiameter_too_6um_R5
RoboLab076_Lys100_Asp100_OptimizeDiameter_too_9um_R1    ✱
RoboLab076_Lys100_Asp100_OptimizeDiameter_too_9um_R2    ✱
RoboLab076_Lys100_Asp100_OptimizeDiameter_too_9um_R3    ✱
```
