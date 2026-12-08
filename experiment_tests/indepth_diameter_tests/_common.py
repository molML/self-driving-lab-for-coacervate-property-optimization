#!/usr/bin/env python3
"""
Shared utilities for the in-depth analysis pipeline.

Keeps the individual stage scripts (build_ground_truth / fit_gt_model /
compute_cycle_metrics / plot_metrics) thin and consistent.  Only external
dependency is `activereg` (shared environment) plus numpy/pandas/pyyaml.

Ground-truth scope
------------------
A modality builds its GT either:
  * gt_scope: pooled      — ONE GT over all families + reps (e.g. diameter).
                            Families are separate averaged lines in the plots.
  * gt_scope: per_family  — one GT PER family (e.g. particle-count vs salt,
                            where each salt is a different landscape and has a
                            single replicate). Each family = its own labelled
                            line, scored against its own GT.

Both modes are expressed as a list of GTUnit objects (see Modality.gt_units),
so the stage scripts only ever loop over units.

Target units
------------
A modality may declare `target_scale` / `target_unit` in config.yaml when the
instrument reports the measured value in something other than the unit we want
to publish (diameter is recorded in pixels; the paper needs micrometres).  The
scale is applied ONCE, at every point where raw instrument numbers enter the
pipeline -- `scale_target()` below -- so every artifact downstream (ground
truth, surrogate, cycle metrics, noise ceiling, figures) is already in
`target_unit` and no conversion factor is ever applied a second time.

The two ingestion points are:
  * build_ground_truth.load_measured()      -- the dataset CSVs
  * compute_cycle_metrics.load_prediction() -- the campaign's stored .npy
                                               predictions over the design space
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import yaml

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
ANALYSIS_DIR = HERE / "analysis"
FIGURES_DIR = HERE / "figures"
# Override with REVIEWER_CONFIG=/path/to/other.yaml (useful for testing).
CONFIG_PATH = Path(os.environ.get("REVIEWER_CONFIG", HERE / "config.yaml"))

POOLED = "pooled"
PER_FAMILY = "per_family"
_POOLED_UNIT = "_pooled_"

# Shared categorical palette so every figure in the folder identifies a family
# with the SAME colour.  Okabe-Ito subset selected for all-pairs colour-vision
# separation (worst OKLab dE 21.1 under deuteranopia/protanopia, worst
# normal-vision dE 18.4) -- matplotlib's default tab10 is not validated and its
# blue/orange pair is weak under CVD.  Sky blue's contrast on white is 2.31,
# below the 3.0 floor for graphical objects, so any figure using it must also
# carry direct labels or a companion table (never colour alone).
FAMILY_COLORS = ["#0072B2", "#D55E00", "#009E73", "#56B4E9"]

_REP_RE = re.compile(r"_R(\d+)$")


@dataclass
class Replicate:
    family: str
    replicate: str          # e.g. "R1"
    dirname: str            # basename under data/<modality>/
    path: Path              # absolute path to the experiment directory


@dataclass
class FamilySpec:
    name: str
    dirs: list[str]
    label: str | None = None              # display name for figures (mathtext OK)
    coord_cols: list[str] | None = None   # per-family override (e.g. salt column)
    target_col: str | None = None


@dataclass
class GTUnit:
    """A single ground-truth reference: its replicates, columns and I/O dir."""
    name: str                    # "_pooled_" or a family name
    analysis_dir: Path           # where this unit's GT artifacts live
    replicates: list[Replicate]
    coord_cols: list[str]
    target_col: str
    log_transform: bool
    design_ref: Path             # dir whose base CSV defines the design space
    target_scale: float = 1.0    # multiply raw instrument values by this
    target_unit: str | None = None
    detection_threshold: float | None = None   # in target_unit; annotation only


@dataclass
class Modality:
    name: str
    target_col: str
    coord_cols: list[str]
    target_scale: float = 1.0
    target_unit: str | None = None
    detection_threshold: float | None = None
    log_transform: bool = False
    gt_scope: str = POOLED
    design_space_ref: str | None = None
    families: dict[str, FamilySpec] = field(default_factory=dict)

    # ---- paths ----
    @property
    def data_dir(self) -> Path:
        return DATA_DIR / self.name

    @property
    def analysis_dir(self) -> Path:
        return ANALYSIS_DIR / self.name

    @property
    def figures_dir(self) -> Path:
        return FIGURES_DIR / self.name

    # ---- replicate / family resolution ----
    def replicates(self, family: str | None = None) -> Iterator[Replicate]:
        fams = [family] if family else list(self.families)
        for fam in fams:
            for dirname in self.families[fam].dirs:
                m = _REP_RE.search(dirname)
                rep = f"R{m.group(1)}" if m else "R1"
                yield Replicate(fam, rep, dirname, self.data_dir / dirname)

    def coords_for(self, family: str) -> list[str]:
        return self.families[family].coord_cols or self.coord_cols

    def target_for(self, family: str) -> str:
        return self.families[family].target_col or self.target_col

    def _design_ref(self, family: str | None) -> Path:
        if self.design_space_ref:
            return self.data_dir / self.design_space_ref
        rep = next(self.replicates(family), None)
        if rep is None:
            raise ValueError(
                f"Modality '{self.name}'"
                + (f" family '{family}'" if family else "")
                + " has no configured dirs; fill config.yaml before running."
            )
        return rep.path

    # ---- GT units ----
    def gt_units(self) -> list[GTUnit]:
        if self.gt_scope == PER_FAMILY:
            return [
                GTUnit(
                    name=fam,
                    analysis_dir=self.analysis_dir / fam,
                    replicates=list(self.replicates(fam)),
                    coord_cols=self.coords_for(fam),
                    target_col=self.target_for(fam),
                    log_transform=self.log_transform,
                    design_ref=self._design_ref(fam),
                    target_scale=self.target_scale,
                    target_unit=self.target_unit,
                    detection_threshold=self.detection_threshold,
                )
                for fam in self.families
            ]
        return [
            GTUnit(
                name=_POOLED_UNIT,
                analysis_dir=self.analysis_dir,
                replicates=list(self.replicates()),
                coord_cols=self.coord_cols,
                target_col=self.target_col,
                log_transform=self.log_transform,
                design_ref=self._design_ref(None),
                target_scale=self.target_scale,
                target_unit=self.target_unit,
                detection_threshold=self.detection_threshold,
            )
        ]

    def family_label(self, family: str) -> str:
        """Display name for a family; falls back to the machine key.

        Figures show this; every path, CSV column and lookup keeps using the key,
        so a label change never invalidates a computed artifact.
        """
        spec = self.families.get(family)
        return (spec.label if spec and spec.label else family)

    def unit_for_family(self, family: str) -> GTUnit:
        """The GT unit that scores a given family (per-family: itself; pooled: the pool)."""
        units = {u.name: u for u in self.gt_units()}
        if self.gt_scope == PER_FAMILY:
            return units[family]
        return units[_POOLED_UNIT]


def load_config(path: Path = CONFIG_PATH) -> dict[str, Modality]:
    with open(path) as f:
        raw = yaml.safe_load(f)
    modalities: dict[str, Modality] = {}
    for name, cfg in (raw.get("modalities") or {}).items():
        families = {}
        for fam, spec in (cfg.get("families") or {}).items():
            families[fam] = FamilySpec(
                name=fam,
                dirs=list(spec.get("dirs") or []),
                coord_cols=spec.get("coord_cols"),
                target_col=spec.get("target_col"),
                label=spec.get("label"),
            )
        modalities[name] = Modality(
            name=name,
            target_col=cfg["target_col"],
            coord_cols=list(cfg["coord_cols"]),
            target_scale=float(cfg.get("target_scale", 1.0)),
            target_unit=cfg.get("target_unit"),
            detection_threshold=(
                None if cfg.get("detection_threshold") is None
                else float(cfg["detection_threshold"])
            ),
            log_transform=bool(cfg.get("log_transform", False)),
            gt_scope=cfg.get("gt_scope", POOLED),
            design_space_ref=cfg.get("design_space_ref"),
            families=families,
        )
    return modalities


def get_modality(name: str, path: Path = CONFIG_PATH) -> Modality:
    cfg = load_config(path)
    if name not in cfg:
        raise KeyError(f"Modality '{name}' not in {path}. Have: {list(cfg)}")
    return cfg[name]


# ---------------------------------------------------------------- units
def scale_target(values, unit_or_mod):
    """Convert raw instrument values into the modality's reporting unit.

    Call this at -- and ONLY at -- the points where raw instrument numbers enter
    the pipeline (the dataset CSVs and the campaign's stored .npy predictions).
    Everything written to analysis/ and figures/ is already converted, so a
    second application would silently square the factor.

    Accepts a GTUnit or a Modality (both carry `target_scale`).  A scale of 1.0
    short-circuits, so modalities that declare no unit are untouched.
    """
    scale = getattr(unit_or_mod, "target_scale", 1.0) or 1.0
    if scale == 1.0:
        return values
    return values * scale


def unit_suffix(unit_or_mod) -> str:
    """' (µm)' for a modality that declares a unit, '' otherwise."""
    u = getattr(unit_or_mod, "target_unit", None)
    return f" ({u})" if u else ""


def axis_label(unit_or_mod, base: str) -> str:
    """Axis/label text carrying the reporting unit, e.g. 'RMSE (µm)'.

    Dimensionless quantities (R2, ratios, fractions of ceiling) must NOT be
    passed through here -- they carry no unit and labelling them with one would
    be wrong.
    """
    return f"{base}{unit_suffix(unit_or_mod)}"


def fmt_value(unit_or_mod, value: float, prec: int = 2) -> str:
    """A measured magnitude formatted with its unit, e.g. '1.76 µm'."""
    u = getattr(unit_or_mod, "target_unit", None)
    return f"{value:.{prec}f} {u}" if u else f"{value:.{prec}f}"


def base_dataset_csv(exp_dir: Path) -> Path:
    """Path to the full-design-space base CSV inside an experiment directory."""
    return exp_dir / "dataset" / f"{exp_dir.name}.csv"
