"""Eight astrocyte marker genes across six stages, with observed values as dots.

Reads from this folder (the first three are drawn, the last is checked against):
``astro_mixed_panels.csv`` astrocyte curves; ``pfc_astro_panels.csv`` control curves;
``observed_spread.csv`` observed spread (``sd_donors`` is the bar); ``drawn_values.csv`` the
values drawn, recomputed from the three CSVs, with any mismatch refused.

Writes ``pfc_astro_markers.svg`` and ``.png``: the observed astrocyte mean per stage is a grey
dot with +-1 SD across donor means, ``ddof=1`` (donors per stage, Gestation to Adulthood: 3, 2,
6, 6, 6, 4). Blue is the training side, red the held-out libraries; solid is astrocytes (mean and
+-1 s.e.m. over the three fits), dashed the RNA-only non-astrocyte control. Panels come from
``plot_pfc_astro``.

Run from any directory (numpy, pandas, matplotlib; rendered with matplotlib 3.11.1)::

    python plot_astro_markers.py [--out-dir DIR]

The figure is written next to this script, or to ``--out-dir``.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.text import Text  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_pfc_astro as pa  # noqa: E402

logger = logging.getLogger(__name__)

STEM = "pfc_astro_markers"
SEEDS = (22, 44, 88)
#: Figure size and text scale.
FIGSIZE = (16.0, 12.6 * 1.45 / 2.45)
TEXT_SCALE = 1.4
TITLE = "Astrocyte maturation"
YLABEL = "expression level"
#: The panel script's y labels, which :data:`YLABEL` replaces (checked before replacing).
YLABEL_FROM = ("immature programme\n(z, global per gene)", "mature programme\n(z, global per gene)")
LEGEND_ORDER = ("train astrocytes", "held-out astrocytes", "observed astrocytes",
                "train control", "held-out control")
LETTERS = "ab"
CONTROL_COLS = ("model_control_mean", "model_control_sd")
KEY = ["seed", "gene", "regime", "stage_idx"]
ATOL = 1e-6
#: The panels carry ``obs_within`` at 4 decimals; the spread table's pooled mean must agree.
OBS_TOL = 1e-4
#: The observed dots and bars.
OBS_STYLE = dict(fmt="o", color="0.35", ms=5, elinewidth=1.0, capsize=2.5, capthick=1.0,
                 zorder=6)


def rna_only_controls(panels: pd.DataFrame, rna: pd.DataFrame) -> pd.DataFrame:
    """Replace the control curves of ``panels`` with the RNA-only cohort's.

    Parameters
    ----------
    panels : pandas.DataFrame
        ``astro_mixed_panels.csv``.
    rna : pandas.DataFrame
        ``pfc_astro_panels.csv``.

    Returns
    -------
    pandas.DataFrame
        The rows of ``panels``, with :data:`CONTROL_COLS` taken from ``rna``.

    Raises
    ------
    RuntimeError
        If a row has no RNA-only counterpart, or the two CSVs disagree on the observed curve.
    """
    m = panels.merge(rna[KEY + ["obs_within", *CONTROL_COLS]], on=KEY, how="left",
                     suffixes=("", "_rna"), validate="one_to_one")
    if m["obs_within_rna"].isna().any():
        raise RuntimeError("RNA-only panels do not cover every mixed-cohort row")
    if not (m["obs_within"] == m["obs_within_rna"]).all():
        raise RuntimeError("the two cohorts' CSVs disagree on the observed curve")
    for c in CONTROL_COLS:
        m[c] = m[f"{c}_rna"]
    return m[panels.columns]


def check(panels: pd.DataFrame, rna: pd.DataFrame, drawn: pd.DataFrame,
          spread: pd.DataFrame) -> None:
    """Recompute what is drawn and compare it with ``drawn_values.csv``.

    Parameters
    ----------
    panels, rna, drawn, spread : pandas.DataFrame
        The four input CSVs.

    Raises
    ------
    RuntimeError
        If the seeds are not :data:`SEEDS`, any drawn value differs by more than :data:`ATOL`,
        or a pooled mean of ``observed_spread.csv`` differs from the observed curve by more than
        :data:`OBS_TOL`.
    """
    for name, df in (("astro_mixed_panels.csv", panels), ("pfc_astro_panels.csv", rna)):
        if tuple(sorted(df["seed"].unique())) != SEEDS:
            raise RuntimeError(f"{name}: seeds {sorted(df['seed'].unique())}, not {SEEDS}")
        if df.duplicated(KEY).any():
            raise RuntimeError(f"{name}: a (seed, gene, regime, stage) row is repeated")
    key = ["gene", "regime", "stage_idx"]
    a = panels.groupby(key)["model_cognate_mean"]
    got = pd.DataFrame({"astro_mean": a.mean(),
                        "astro_sem": a.std(ddof=1) / np.sqrt(len(SEEDS)),
                        "control_mean": rna.groupby(key)["model_control_mean"].mean(),
                        "observed": panels.groupby(key)["obs_within"].first()})
    sp = spread.set_index(["gene", "stage_idx"])
    if sp.index.duplicated().any():
        raise RuntimeError("observed_spread.csv: a (gene, stage) row is repeated")
    at = pd.MultiIndex.from_arrays([got.index.get_level_values("gene"),
                                    got.index.get_level_values("stage_idx")])
    if not at.isin(sp.index).all():
        raise RuntimeError("observed_spread.csv does not cover every observed point")
    got["observed_sd_donors"] = sp["sd_donors"].reindex(at).values
    off = np.abs(sp["mean"].reindex(at).values - got["observed"].values).max()
    if off > OBS_TOL:
        raise RuntimeError(f"observed_spread.csv: pooled means off the observed curve by {off:.2g}")
    want = drawn.set_index(key)[got.columns]
    if not got.index.sort_values().equals(want.index.sort_values()):
        raise RuntimeError("drawn_values.csv does not list the drawn curves")
    diff = (got - want.loc[got.index]).abs().max()
    if (diff > ATOL).any():
        raise RuntimeError(f"drawn values differ from drawn_values.csv: {diff.to_dict()}")
    logger.info("checked %d drawn points against drawn_values.csv (max |diff| %.1e)",
                len(got), float(diff.max()))


def scale_text(fig: plt.Figure, k: float) -> None:
    """Multiply the size of every text in the figure by ``k``, once each.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    k : float
    """
    done = set()
    for ax in fig.findobj(Axes):
        for axis in (ax.xaxis, ax.yaxis):
            labels = axis.get_ticklabels()
            if labels:
                axis.set_tick_params(labelsize=labels[0].get_fontsize() * k)
                done.update(id(t) for t in labels)
    for t in fig.findobj(Text):
        if id(t) not in done:
            t.set_fontsize(t.get_fontsize() * k)
            done.add(id(t))


def observed_as_dots(axes: np.ndarray, panels: pd.DataFrame, spread: pd.DataFrame,
                     handles: list, labels: list) -> list:
    """Replace each panel's dotted observed line by grey dots with +-1 SD across donors.

    Each line is checked first: one per panel, dotted, and equal to that gene's ``obs_within``.

    Parameters
    ----------
    axes : numpy.ndarray of matplotlib.axes.Axes
        The 2 x 4 panels, each titled with its gene first.
    panels : pandas.DataFrame
        ``astro_mixed_panels.csv``.
    spread : pandas.DataFrame
        ``observed_spread.csv``.
    handles, labels : list
        The legend handles and labels of :func:`plot_pfc_astro.draw_panels`.

    Returns
    -------
    list
        ``handles`` with the observed line's handle replaced by the dots'.

    Raises
    ------
    RuntimeError
        If a panel's observed line is missing, repeated, not dotted or not ``obs_within``, or
        the spread table's pooled mean is off it by more than :data:`OBS_TOL`.
    """
    obs_handle = None
    for ax in axes.flat:
        gene = ax.get_title().split()[0]
        lines = [ln for ln in ax.get_lines() if ln.get_label() == "observed astrocytes"]
        if len(lines) != 1 or lines[0].get_linestyle() != ":":
            raise RuntimeError(f"{gene}: expected one dotted observed line")
        x, y = lines[0].get_xdata(), lines[0].get_ydata()
        want = panels[(panels.gene == gene) & (panels.seed == SEEDS[0]) &
                      (panels.regime == "train")].sort_values("stage_idx").obs_within.values
        if not np.array_equal(y, want):
            raise RuntimeError(f"{gene}: the observed line is not obs_within")
        lines[0].remove()
        g = spread[spread.gene == gene].sort_values("stage_idx")
        if np.abs(g["mean"].values - y).max() >= OBS_TOL:
            raise RuntimeError(f"{gene}: observed_spread.csv is off the observed curve")
        yerr = g["sd_donors"].values
        eb = ax.errorbar(x, y, yerr=yerr, **OBS_STYLE)
        if ax is axes[1, 0]:
            obs_handle = eb
    return [obs_handle if lab == "observed astrocytes" else hh
            for hh, lab in zip(handles, labels)]


def figure(out_dir: Path) -> None:
    """Draw and write the figure.

    Parameters
    ----------
    out_dir : pathlib.Path
        Destination folder.
    """
    panels = pd.read_csv(HERE / "astro_mixed_panels.csv")
    rna = pd.read_csv(HERE / "pfc_astro_panels.csv")
    spread = pd.read_csv(HERE / "observed_spread.csv")
    check(panels, rna, pd.read_csv(HERE / "drawn_values.csv"), spread)
    data: Dict[str, pd.DataFrame] = {"panels": rna_only_controls(panels, rna)}

    fig = plt.figure(figsize=FIGSIZE, layout="constrained")
    with plt.rc_context(pa.RC):
        axes = fig.subplots(2, 4, sharex=True)
        h, l = pa.draw_panels(axes, data, letters=LETTERS)
        for ax, old in zip(axes[:, 0], YLABEL_FROM, strict=True):
            if ax.get_ylabel() != old:
                raise RuntimeError(f"unexpected y label {ax.get_ylabel()!r}")
            ax.set_ylabel(YLABEL, fontsize=8)
        h = observed_as_dots(axes, panels, spread, h, l)
        if sorted(l) != sorted(LEGEND_ORDER):
            raise RuntimeError(f"unexpected legend: {l}")
        by_label = dict(zip(l, h))
        fig.suptitle(TITLE, fontweight="bold", fontsize=11)
        fig.legend([by_label[k] for k in LEGEND_ORDER], list(LEGEND_ORDER),
                   loc="outside lower center", ncol=5, fontsize=8, frameon=False)
    scale_text(fig, TEXT_SCALE)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(out_dir / f"{STEM}.{ext}", dpi=300, format=ext)
        logger.info("wrote %s", out_dir / f"{STEM}.{ext}")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    """Draw the figure.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments.

    Returns
    -------
    int
        Exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    figure(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
