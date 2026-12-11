"""Benchmark metrics of our model by sampling scheme, and of uniPort, as a bar panel.

Panel (a) of ``plot_sampling_raw_umap_5bar.py``, which imports this module. Reads from this
folder:
  label_sensitivity_values.csv  per tier, weighting and endpoint: the mean of three seeds (bar)
  label_sensitivity_seeds.csv   each seed's value, to check the bars (not drawn)
  competitors.csv               competitor scores; uniPort's full-split rows are drawn

Per endpoint, five bars side by side: ours on the full training split with lineage-balanced
draws (labels) and with uniform draws (no labels), then the same two at the matched 8k + 8k
cells, then uniPort on the full split, the only competitor that reaches it; uniform bars carry a
white hatch. Each bar of ours is recomputed from its seeds before drawing, and every bar is read
back from the axes before the figure is written.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent

#: Colours: ours, its matched tint, ink and the endpoint-family shading.
OURS, MATCHED_TINT, EDGE = "#1f4e9c", "#9aafd2", "#333333"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
FAMILY_COLOUR: Dict[str, str] = {
    "temporal consistency": "#f2e8dc", "latent structure": "#e4ecf4",
    "cross-modal transfer": "#e6f0e8", "rare-type resolution": "#f4e9ef"}
#: Bars per endpoint, left to right: (tier, weighting, colour, hatched).
BARS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("full", "balanced", OURS, False), ("full", "uniform", OURS, True),
    ("n8000", "balanced", MATCHED_TINT, False), ("n8000", "uniform", MATCHED_TINT, True))
#: The seeds each bar is the mean of (checked, not drawn).
SEEDS: Tuple[int, ...] = (22, 44, 88)
HATCH = "////"
#: uniPort's colour, and the five bar centres.
UNIPORT = "#7ba98a"
OFFSETS_5: Tuple[float, ...] = (-0.32, -0.16, 0.0, 0.16, 0.32)
WIDTH_5 = 0.16
UNIPORT_LABEL = "uniPort, full training split (one fit)"
#: Legend labels of our bars. The full split's pair fills the left column, the 8k pair the right.
LABELS: Dict[Tuple[str, str], str] = {
    ("full", "balanced"): "full training split, lineage-balanced draws (labels)",
    ("full", "uniform"): "full training split, uniform draws (no labels; released fits)",
    ("n8000", "balanced"): "matched 8k + 8k cells, lineage-balanced draws (labels)",
    ("n8000", "uniform"): "matched 8k + 8k cells, uniform draws (no labels; released fits)"}


def style() -> None:
    """Recessive axes, thin marks, text in ink."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
        "axes.labelsize": 8, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "lines.linewidth": 1.6, "svg.fonttype": "none", "savefig.bbox": "tight",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "hatch.linewidth": 0.8,
    })


def load() -> pd.DataFrame:
    """Read the two CSVs and check the bars against their seeds.

    Returns
    -------
    pandas.DataFrame
        The bars (``label_sensitivity_values.csv``).

    Raises
    ------
    RuntimeError
        If a bar is not the mean of its three seeds, or a tier, weighting or seed is missing.
    """
    values = pd.read_csv(HERE / "label_sensitivity_values.csv")
    seeds = pd.read_csv(HERE / "label_sensitivity_seeds.csv")
    for (tier, weighting, metric), g in seeds.groupby(["tier", "weighting", "metric"]):
        r = values[(values.tier == tier) & (values.weighting == weighting)
                   & (values.metric == metric)]
        if len(r) != 1 or sorted(g.seed) != list(SEEDS):
            raise RuntimeError(f"{tier} {weighting} {metric}: rows or seeds missing")
        if abs(float(pd.Series(list(g.sort_values("seed").value)).mean())
               - float(r["mean"].iloc[0])) > 1e-12:
            raise RuntimeError(f"{tier} {weighting} {metric}: bar is not its seeds' mean")
    if {(t, w) for t, w, _, _ in BARS} != set(zip(values.tier, values.weighting)):
        raise RuntimeError("the CSV's tiers and weightings are not the four bars")
    return values


def load_uniport(values: pd.DataFrame) -> pd.Series:
    """uniPort's scores on the full training split, from ``competitors.csv``.

    Parameters
    ----------
    values : pandas.DataFrame
        From :func:`load`; fixes the endpoints.

    Returns
    -------
    pandas.Series
        Score per endpoint, indexed by metric.

    Raises
    ------
    RuntimeError
        Unless there is exactly one uniPort full-split score for every endpoint.
    """
    c = pd.read_csv(HERE / "competitors.csv")
    u = c[(c.tier == "full") & (c.method == "uniPort")]
    metrics = list(dict.fromkeys(values.metric))
    if sorted(u.metric) != sorted(metrics) or u.metric.duplicated().any():
        raise RuntimeError("competitors.csv: not one uniPort full-split score per endpoint")
    return u.set_index("metric")["value"].astype(float)


def draw(ax: plt.Axes, values: pd.DataFrame,
         uniport: pd.Series) -> List[Tuple[float, Rectangle]]:
    """Draw the five bars per endpoint, side by side, onto ``ax``.

    Call :func:`style` before creating ``ax``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    values : pandas.DataFrame
        From :func:`load`.
    uniport : pandas.Series
        From :func:`load_uniport`: uniPort on the full training split, the fifth bar per
        endpoint.

    Returns
    -------
    list of (float, matplotlib.patches.Rectangle)
        Each drawn bar with its expected height, for :func:`read_back`.
    """
    metrics: List[str] = list(dict.fromkeys(values.metric))
    fam = [values.loc[values.metric == m, "family"].iloc[0] for m in metrics]
    x = np.arange(len(metrics))
    for i, f in enumerate(fam):
        ax.axvspan(i - 0.5, i + 0.5, color=FAMILY_COLOUR[f], lw=0, zorder=0)
    drawn: List[Tuple[float, Rectangle]] = []
    offsets, width = OFFSETS_5, WIDTH_5
    for (tier, weighting, colour, hatched), off in zip(BARS, offsets):
        v = values[(values.tier == tier) & (values.weighting == weighting)].set_index("metric")
        h = [float(v.loc[m, "mean"]) for m in metrics]
        bars = ax.bar(x + off, h, width=width, color=colour, edgecolor=EDGE, linewidth=0.5,
                      hatch=HATCH if hatched else None, hatchcolor="white", zorder=3)
        drawn += list(zip(h, bars.patches))
    h = [float(uniport[m]) for m in metrics]
    bars = ax.bar(x + offsets[len(BARS)], h, width=width, color=UNIPORT, edgecolor=EDGE,
                  linewidth=0.5, zorder=3)
    drawn += list(zip(h, bars.patches))
    i = 0
    while i < len(fam):            # one family label per run of equal families
        j = i
        while j + 1 < len(fam) and fam[j + 1] == fam[i]:
            j += 1
        ax.text((i + j) / 2, 0.985, fam[i].replace(" ", "\n", 1), ha="center", va="top",
                fontsize=6.0, color=INK_2, transform=ax.get_xaxis_transform())
        i = j + 1
    ax.set_xticks(x, metrics, rotation=30, ha="right")
    ax.set_xlim(-0.5, len(metrics) - 0.5)
    top = max(0.85, float(values["mean"].max()) + 0.1)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="white", linewidth=0.7, zorder=1)
    ax.set_ylabel("score (higher is better)")
    handles = []
    for tier, weighting, colour, hatched in BARS:
        handles.append(Rectangle((0, 0), 1, 1, facecolor=colour, edgecolor=EDGE, lw=0.5,
                                 hatch=HATCH if hatched else None, hatchcolor="white",
                                 label=LABELS[(tier, weighting)]))
    handles.append(Rectangle((0, 0), 1, 1, facecolor=UNIPORT, edgecolor=EDGE, lw=0.5,
                             label=UNIPORT_LABEL))
    title = "ours: mean of seeds 22, 44, 88"
    # columns fill top to bottom: the full split's pair | the 8k pair
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2,
              frameon=False, fontsize=6.4, handlelength=1.6, columnspacing=1.6,
              title=title, title_fontsize=6.6, alignment="left")
    return drawn


def read_back(drawn: List[Tuple[float, Rectangle]]) -> None:
    """Refuse to write a figure whose bars differ from the CSV.

    Parameters
    ----------
    drawn : list of (float, matplotlib.patches.Rectangle)
        From :func:`draw`.

    Raises
    ------
    RuntimeError
    """
    exp = np.array([h for h, _ in drawn])
    got = np.array([p.get_height() for _, p in drawn])
    if exp.shape != (35,) or not np.allclose(got, exp, rtol=0, atol=1e-12):
        raise RuntimeError("bars: drawn values differ from the CSV")
