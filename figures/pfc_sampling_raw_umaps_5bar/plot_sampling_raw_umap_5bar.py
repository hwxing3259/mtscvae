"""Appendix figure: benchmark metrics by sampling scheme, and UMAPs of the raw inputs.

(a) The seven benchmark metrics on PFC: our model at the matched 8k + 8k nuclei and on the full
training split, each with uniform and with lineage-balanced sampling (mean of seeds 22, 44, 88),
and uniPort on the full training split (one fit). (b, c) The raw snRNA-seq and snATAC-seq encoder
inputs, each in its own cosine UMAP, coloured by the 16 cell types.

Reads from this folder:
  label_sensitivity_values.csv, competitors.csv   panel (a), drawn
  label_sensitivity_seeds.csv                     panel (a), checked
  raw_umap_{rna,atac}_coords.csv, cell_types.csv, umap_settings.csv
                                                  panels (b, c), drawn
Writes ``pfc_sampling_raw_umaps_5bar.png`` and ``.svg``. Panel (a) is drawn by
``plot_label_sensitivity.py`` and (b, c) by ``plot_raw_umap.py``, each running its own checks.
This script owns the layout, panel letters and titles, legend labels and the text scale.

Run from any directory (rendered with matplotlib 3.11.1)::

    python plot_sampling_raw_umap_5bar.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.text import Text  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_label_sensitivity as LS  # noqa: E402
import plot_raw_umap as RU  # noqa: E402  (sets rcParams)

STEM = "pfc_sampling_raw_umaps_5bar"
#: Text scale per panel: the panels' own sizes differ (the bar panel was made for a 7.2 in
#: figure, the UMAPs for 13 in), so each is scaled to a common size.
SCALE_A, SCALE_BC = 1.5, 1.3
TITLE_SIZE = 13.0
#: Labels. (a) has no legend title; its legend labels name the sampling scheme.
A_TITLE = "Benchmarking metrics"
A_LEGEND = {
    LS.LABELS[("full", "balanced")]: "full data, lineage-balanced",
    LS.LABELS[("full", "uniform")]: "full data, uniform",
    LS.LABELS[("n8000", "balanced")]: "8k subset, lineage-balanced",
    LS.LABELS[("n8000", "uniform")]: "8k subset, uniform",
    LS.UNIPORT_LABEL: "uniPort, full data"}
#: The panel's legend title, checked and then dropped.
A_LEGEND_TITLE = "ours: mean of seeds 22, 44, 88"
#: Gap between (a)'s tick labels and its legend, in points.
A_LEGEND_GAP = 4.0
#: (b, c): short titles.
BC_TITLE = {"rna": "UMAP: raw snRNA-seq", "atac": "UMAP: raw snATAC-seq"}
#: Type names as in the cell-type tables, without stars.
TABLE_NAME = {"PV_SCUBE3": "PV-SCUBE3"}


def check(what: str, ok: bool) -> None:
    """Refuse to write when a label or value is not what this script expects."""
    if not ok:
        raise RuntimeError(f"{what}: not as expected")


def scale_text(objs: Sequence[Axes], k: float, done: set) -> None:
    """Multiply the size of every text of the given axes (and their legends) by ``k``, once each.

    Tick labels are scaled through each axis's tick parameters, so ticks made at draw time get
    the new size too.

    Parameters
    ----------
    objs : sequence of matplotlib.axes.Axes
    k : float
    done : set
        Ids of texts already scaled (shared across calls).
    """
    for ax in objs:
        for axis in (ax.xaxis, ax.yaxis):
            labels = axis.get_ticklabels()
            if labels:
                axis.set_tick_params(labelsize=labels[0].get_fontsize() * k)
                done.update(id(t) for t in labels)
        for t in ax.findobj(Text):
            if id(t) not in done:
                t.set_fontsize(t.get_fontsize() * k)
                done.add(id(t))


def relabel_a(ax: Axes) -> None:
    """(a)'s legend: the Methods' words for the sampling, in three columns (ours on the full data,
    ours at 8k, uniPort); each label is checked before it changes."""
    leg = ax.get_legend()
    labels = [t.get_text() for t in leg.get_texts()]
    for lab in labels:
        check(f"(a) legend label {lab!r}", lab in A_LEGEND)
    check("(a) legend order", labels == list(A_LEGEND))
    check("(a) legend title", leg.get_title().get_text() == A_LEGEND_TITLE)
    handles = leg.legend_handles
    leg.remove()
    # three columns, filled top to bottom: the full data's pair | the 8k pair | uniPort
    ax.legend(handles=handles, labels=[A_LEGEND[lab] for lab in labels], loc="upper center",
              ncol=3, frameon=False, fontsize=6.4, handlelength=1.6, columnspacing=1.2,
              alignment="left")


def place_a_legend(fig: plt.Figure, ax: Axes) -> None:
    """Hang (a)'s legend just below its (rotated) tick labels, after the text is scaled."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    y0 = ax.xaxis.get_tightbbox(r).y0 - A_LEGEND_GAP * fig.dpi / 72
    y = ax.transAxes.inverted().transform((0, y0))[1]
    ax.get_legend().set_bbox_to_anchor((0.5, y), transform=ax.transAxes)


def relabel_bc(axes: Sequence[Axes], handles: List, data: Dict, letters: str) -> None:
    """(b, c): short titles and type names without stars; each label checked first."""
    st = data["settings"].set_index("modality")
    for ax, m, letter in zip(axes, RU.MODS, letters):
        old = (f"$\\bf{{{letter}}}$  {RU.TITLE[m]}\n{int(st.loc[m, 'n_features']):,} "
               f"{RU.FEATURES[m]}, {int(st.loc[m, 'n_nuclei']):,} nuclei, "
               f"{st.loc[m, 'metric']} UMAP")
        check(f"({letter}) title", ax.get_title(loc="left") == old)
        ax.set_title(f"$\\bf{{{letter}}}$  {BC_TITLE[m]}", loc="left", color=LS.INK, pad=6)
    types = data["types"]
    star = dict(zip(types["cell_type"], types["starred"].astype(bool)))
    for h, t in zip(handles, types["cell_type"]):
        check(f"(b, c) legend label of {t}", h.get_label() == RU.name(t, star[t]))
        h.set_label(TABLE_NAME.get(t, t))
    check("(b, c) legend: one entry per type", len(handles) == len(types))


def figure() -> plt.Figure:
    """Draw the row of three panels.

    Returns
    -------
    matplotlib.figure.Figure
    """
    values = LS.load()
    uniport = LS.load_uniport(values)
    data = RU.load(HERE)
    RU.verify(data)
    fig = plt.figure(figsize=(20, 7.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1, 1], height_ratios=[1, 0.24],
                          wspace=0.1, hspace=0.05)
    # (a) under the bar panel's own style (its rcParams apply to its axes and bars only)
    with plt.rc_context():
        LS.style()
        ax_a = fig.add_subplot(gs[0, 0])
        drawn = LS.draw(ax_a, values, uniport=uniport)
    LS.read_back(drawn)
    check("(a) five bars per endpoint", len(drawn) == 5 * values.metric.nunique())
    relabel_a(ax_a)
    ax_a.set_title(f"$\\bf{{a}}$  {A_TITLE}", loc="left", color=LS.INK, pad=6)
    # (b, c) under the raw-UMAP script's rcParams (set when it was imported)
    ax_b, ax_c = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    handles = RU.draw_panels([ax_b, ax_c], data, letters="bc")
    relabel_bc([ax_b, ax_c], handles, data, "bc")
    lax = fig.add_subplot(gs[1, 1:])
    lax.axis("off")
    # eight columns of two: each class pair stays together (16 types)
    lax.legend(handles=handles, loc="upper center", ncol=8, fontsize=8, handletextpad=0.3,
               columnspacing=1.2, labelspacing=0.5, borderaxespad=0)
    done: set = set()
    scale_text([ax_a], SCALE_A, done)
    scale_text([ax_b, ax_c, lax], SCALE_BC, done)
    for ax in (ax_a, ax_b, ax_c):
        ax.title.set_fontsize(TITLE_SIZE)
        ax._left_title.set_fontsize(TITLE_SIZE)
    place_a_legend(fig, ax_a)
    return fig


def main() -> None:
    """Draw the figure and write it as .png and .svg next to this script."""
    fig = figure()
    for ext in (".png", ".svg"):
        fig.savefig(HERE / f"{STEM}{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
