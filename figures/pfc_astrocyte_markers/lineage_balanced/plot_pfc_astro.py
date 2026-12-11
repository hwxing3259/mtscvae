"""Eight astrocyte marker genes across six stages: the panels of ``plot_astro_markers.py``.

:func:`draw_panels` draws four genes per row (immature programme, then mature programme) onto a
given 2 x 4 axes array. Blue is the model on training libraries and red on held-out libraries.
Solid is astrocytes (mean over seeds, band +-1 s.e.m. across seeds), dashed is the non-astrocyte
control through the same pipeline, dotted is the observed astrocyte curve. The table rows fix
every order: genes and programmes by first appearance, stages by ``stage_idx``, seeds sorted.
Drawing stops if a gene's observed curve differs across seeds.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

#: Matplotlib rc settings.
RC = {"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10}
STYLE = {"train": ("#1b6ca8", "train"), "heldout": ("#c0392b", "held-out")}
ARROW = {"down": "↓", "up": "↑"}


def layout(panels: pd.DataFrame) -> Tuple[List[Tuple[str, List[str], str]], List[str], List[int]]:
    """Programmes, stages and seeds, in the CSV's order.

    Parameters
    ----------
    panels : pandas.DataFrame
        ``pfc_astro_panels.csv``.

    Returns
    -------
    tuple
        ``(rows, stages, seeds)``: one ``(programme, genes, arrow)`` per row,
        the stage labels by ``stage_idx``, and the sorted seeds.
    """
    rows = []
    for prog, sub in panels.groupby("program", sort=False):
        direction = sub["expected_dir"].unique()
        if len(direction) != 1:
            raise RuntimeError(f"{prog}: genes disagree on the expected direction")
        rows.append((prog, list(dict.fromkeys(sub["gene"])), ARROW[direction[0]]))
    stages = (panels.drop_duplicates("stage_idx").sort_values("stage_idx")["stage"].tolist())
    seeds = sorted(panels["seed"].unique())
    return rows, stages, seeds


def curves(panels: pd.DataFrame, gene: str,
           regime: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack one gene's per-seed curves for one regime.

    Parameters
    ----------
    panels : pandas.DataFrame
        ``pfc_astro_panels.csv``.
    gene : str
        Gene symbol.
    regime : {"train", "heldout"}
        Training libraries or held-out libraries.

    Returns
    -------
    tuple of numpy.ndarray
        ``(cognate, control, observed)``; the first two are ``(n_seeds, 6)``,
        observed is ``(6,)``.

    Raises
    ------
    ValueError
        If the observed curve is not identical across seeds.
    """
    sub = panels[(panels["gene"] == gene) & (panels["regime"] == regime)]
    sub = sub.sort_values(["seed", "stage_idx"])
    cog = np.stack([g["model_cognate_mean"].values for _, g in sub.groupby("seed")])
    ctl = np.stack([g["model_control_mean"].values for _, g in sub.groupby("seed")])
    obs = np.stack([g["obs_within"].values for _, g in sub.groupby("seed")])
    if not np.allclose(obs, obs[0]):
        raise ValueError(f"{gene}/{regime}: observed curve differs across seeds")
    return cog, ctl, obs[0]


def draw_panels(axes: np.ndarray, data: Dict[str, pd.DataFrame],
                letters: str) -> Tuple[list, List[str]]:
    """Draw the eight gene panels onto a 2 x 4 axes array.

    Parameters
    ----------
    axes : numpy.ndarray
        ``(2, 4)`` axes, rows sharing x.
    data : dict of str to pandas.DataFrame
        ``panels``: the panel rows, with the columns of ``pfc_astro_panels.csv``.
    letters : str
        One panel letter per row, printed on the row's first panel.

    Returns
    -------
    tuple
        Legend handles and labels, from the first panel of row 2.
    """
    panels = data["panels"]
    rows, stages, seeds = layout(panels)
    # Band is the standard error of the across-seed mean, sd / sqrt(n), with n
    # the number of SEEDS: each per-seed curve is already a mean over the SDE
    # rollouts, which share a fitted model and are not replicates of seeds.
    band_n = len(seeds)
    x = np.arange(len(stages))
    for row, (_, genes, arrow) in enumerate(rows):
        for col, gene in enumerate(genes):
            ax = axes[row, col]
            for regime in ("train", "heldout"):
                cog, ctl, obs = curves(panels, gene, regime)
                colour, label = STYLE[regime]
                mean, sd = cog.mean(0), cog.std(0, ddof=1)
                band = sd / np.sqrt(band_n)
                ax.plot(x, mean, "-o", color=colour, lw=2, ms=4, label=f"{label} astrocytes")
                ax.fill_between(x, mean - band, mean + band, color=colour, alpha=0.18, lw=0)
                ax.plot(x, ctl.mean(0), "--", color=colour, lw=1.2, alpha=0.75,
                        label=f"{label} control")
                if regime == "train":
                    ax.plot(x, obs, ":", color="0.35", lw=1.6, label="observed astrocytes")
            ax.set_xticks(x)
            ax.set_xticklabels(stages, fontsize=7, rotation=45)
            ax.set_title(f"{gene}  ({arrow})")
            ax.axhline(0.0, color="0.85", lw=0.8, zorder=0)
            ax.tick_params(labelsize=7)
    for row, (prog, _, _) in enumerate(rows):
        axes[row, 0].set_ylabel(f"{prog} programme\n(z, global per gene)", fontsize=8)
    for row, letter in zip(range(len(rows)), letters):
        axes[row, 0].text(-0.02, 1.02, f"({letter})", transform=axes[row, 0].transAxes,
                          fontsize=13, fontweight="bold", va="bottom", ha="left")
    return axes[1, 0].get_legend_handles_labels()
