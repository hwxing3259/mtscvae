"""Cosine UMAP panels of the raw PFC inputs, coloured by the 16 cell types.

Panels (b, c) of ``plot_sampling_raw_umap_5bar.py``, which imports this module; importing it sets
the panels' matplotlib rcParams. :func:`load` reads from the folder it is given:
  raw_umap_rna_coords.csv   x, y, cell_type: every RNA nucleus of the 16 types
  raw_umap_atac_coords.csv  x, y, cell_type: every ATAC nucleus of the 16 types
  cell_types.csv            the 16 types in order: class, cosine, starred; n_rna, n_atac
  umap_settings.csv         per modality: input, nuclei, features and UMAP settings (titles)

One panel is the raw snRNA-seq and the other the raw snATAC-seq encoder input, each embedded by a
cosine UMAP independent of any fit. Colours are tab20 by rank in the order of ``cell_types.csv``;
* marks the three types with the lowest cosine. Before drawing, the per-type counts, the nuclei
per modality and the starred set are recomputed; any mismatch stops it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MODS = ("rna", "atac")
INK, AXIS = "#0b0b0b", "#c3c2b7"
#: Display names.
DISPLAY = {"L2-3": "L2/3", "L5-6": "L5/6", "Oligo": "ODC", "PV_SCUBE3": "PV-SCUBE3"}
TITLE = {"rna": "raw snRNA-seq", "atac": "raw snATAC-seq"}
FEATURES = {"rna": "z-scored genes", "atac": "peaks"}
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 10, "axes.edgecolor": AXIS,
                     "axes.linewidth": 0.8, "legend.frameon": False})


def load(here: Path) -> Dict[str, pd.DataFrame]:
    """Read the CSVs.

    Parameters
    ----------
    here : pathlib.Path
        Folder holding the CSVs.

    Returns
    -------
    dict of str to pandas.DataFrame
        ``rna``, ``atac`` (coordinates), ``types`` and ``settings``.
    """
    return {"rna": pd.read_csv(here / "raw_umap_rna_coords.csv"),
            "atac": pd.read_csv(here / "raw_umap_atac_coords.csv"),
            "types": pd.read_csv(here / "cell_types.csv"),
            "settings": pd.read_csv(here / "umap_settings.csv")}


def check(what: str, ok: bool) -> None:
    """Refuse to draw when a recomputed value differs from its CSV."""
    if not ok:
        raise RuntimeError(f"{what}: drawn values differ from the CSV")


def verify(data: Dict[str, pd.DataFrame]) -> None:
    """Recompute the per-type counts, the nuclei and the starred set; refuse on mismatch.

    Parameters
    ----------
    data : dict of str to pandas.DataFrame
        Output of :func:`load`.
    """
    types = data["types"]
    order = list(types["cell_type"])
    st = data["settings"].set_index("modality")
    lowest = set(types.nsmallest(3, "cosine_mean")["cell_type"])
    check("starred set (three lowest cosines)",
          lowest == set(types.loc[types["starred"].astype(bool), "cell_type"]))
    for m in MODS:
        c = data[m]
        counts = c["cell_type"].value_counts()
        check(f"{m}: types", set(counts.index) == set(order))
        check(f"{m}: per-type counts",
              (counts.reindex(order).to_numpy() == types[f"n_{m}"].to_numpy()).all())
        check(f"{m}: nuclei in the settings", int(st.loc[m, "n_nuclei"]) == len(c))


def palette(types: pd.DataFrame) -> Dict[str, tuple]:
    """tab20 by rank in the order of ``cell_types.csv``."""
    return {t: plt.get_cmap("tab20")(i % 20) for i, t in enumerate(types["cell_type"])}


def name(t: str, starred: bool) -> str:
    """A type's display name, with * for the three lowest cosines."""
    return DISPLAY.get(t, t) + ("*" if starred else "")


def draw_panels(axes: Sequence[plt.Axes], data: Dict[str, pd.DataFrame],
                letters: str) -> List[Line2D]:
    """Draw the raw RNA and the raw ATAC panel onto two given axes.

    Parameters
    ----------
    axes : sequence of matplotlib.axes.Axes
        Two axes.
    data : dict of str to pandas.DataFrame
        Output of :func:`load`, already passed through :func:`verify`.
    letters : str
        Panel letters, one per axes.

    Returns
    -------
    list of matplotlib.lines.Line2D
        Legend handles: one per type, in the order of ``cell_types.csv``.
    """
    types = data["types"]
    order, pal = list(types["cell_type"]), palette(types)
    star = dict(zip(types["cell_type"], types["starred"].astype(bool)))
    st = data["settings"].set_index("modality")
    for ax, m, letter in zip(axes, MODS, letters):
        c = data[m]
        for t in order:
            s = c[c["cell_type"] == t]
            ax.scatter(s["x"], s["y"], s=1.0, lw=0, alpha=0.5, color=pal[t], rasterized=True,
                       zorder=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"$\\bf{{{letter}}}$  {TITLE[m]}\n{int(st.loc[m, 'n_features']):,} "
                     f"{FEATURES[m]}, {int(st.loc[m, 'n_nuclei']):,} nuclei, "
                     f"{st.loc[m, 'metric']} UMAP", loc="left", color=INK, pad=6)
    handles = [Line2D([], [], marker="o", ls="", markersize=5.5, color=pal[t],
                      label=name(t, star[t])) for t in order]
    return handles
