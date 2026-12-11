"""SDE developmental trajectories in place of Herring et al.'s hand-drawn arrows (PFC).

Reads from this folder:
  map_nuclei.csv               x, y, modality, cell_type, log_age: one fixed UMAP of the latent
  paths.csv                    median SDE paths per Gestation cohort and end type, with share
  herring_scorecard.csv        Herring's arrows and the share of the origin cohort reaching them
  agreement_vs_resolution.csv  per mature type: SDE and stage-to-stage OT agreement, ATAC resolution
  cell_types.csv               the 16 types in order, with their class
  type_centroids.csv           each type's RNA and ATAC centroid on the map
  resolution_stats.csv         Spearman statistics of agreement vs resolution (checked, not drawn)
  settings.csv                 the map's seed

Writes ``pfc_sde_trajectories.svg`` and ``.png``: (a) the map coloured by cell type, with each
type's RNA and ATAC centroids; (b) the same map coloured by sample age, with an arrow for every
type whose own Gestation cells reach it, along their median SDE path (width: the share that
reach it); (c) each mature type's agreement with Herring, for the SDE and for stage-to-stage OT,
against its ATAC resolution.

Before drawing, the script recomputes what it draws and refuses on any mismatch with the CSVs:
the paths' Herring flags, the centroids, each type's SDE agreement from the scorecard, its
lineage against its class, the drawn points, and the Spearman statistics (not drawn).

Run from any directory (numpy, pandas, scipy, matplotlib; rendered with matplotlib 3.11.1)::

    python plot_sde_traj.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import splev, splprep
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MIN_SHARE = 0.05
#: A path ends when it first reaches the region its cohort settles in (within ARRIVE of the
#: map's diagonal of the settled mean, at most a quarter of the path's net displacement), then
#: goes to that mean. It is smoothed by a cubic smoothing spline along arc length (tolerance
#: SPLINE_TOL of the diagonal) and drawn as one arrow.
ARRIVE, SPLINE_TOL = 0.03, 0.015
#: Arrowheads: open chevrons drawn by hand. The tip is the path's end; legs HEAD_LEG[0] +
#: HEAD_LEG[1] * line width points long (at least HEAD_LEG_MIN) at HEAD_ANGLE degrees to the
#: path, line width HEAD_LW of the shaft's (at least HEAD_LW_MIN points); the shaft stops inside
#: the chevron, where its inner edges are as far apart as the shaft is wide, so no shaft end
#: shows beyond the tip.
HEAD_LEG, HEAD_LEG_MIN, HEAD_ANGLE = (2.2, 0.9), 3.2, 30.0
HEAD_LW, HEAD_LW_MIN = 0.5, 0.8
#: Labels also keep off each shaft's last END_CLEAR leg lengths, so no label sits on an arrow's end.
END_CLEAR = 2.5
#: A mature type's label sits at its adult nuclei when the map holds at least this many.
ADULT_LABEL_MIN = 20
AGE_TICKS = ((-0.345, "ga22"), (0.0, "birth"), (1.0, "1 yr"), (6.0, "6 yr"), (20.0, "20 yr"),
             (40.0, "40 yr"))
#: Printed type names, where they differ from the data's.
TRIM_DISPLAY = {"PV_SCUBE3": "PV-SCUBE3"}
#: Text scale of the figure: every theme text size and each panel's own (``fs``), times this.
#: Applied at draw time, so the label placement sees the final sizes.
TEXT_SCALE = 1.3
#: Scale of the cell-type labels on the trajectory map (smaller than TEXT_SCALE).
MAP_LABEL_SCALE = 1.15
TEXT_RC = ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize")
HALO = [pe.withStroke(linewidth=2.6, foreground="white")]
#: Glial types, whose root cohort is their own Gestation nuclei (other types use ``dev:<type>``).
GLIA_ROOTS = ("Astro", "OPC", "Oligo", "Micro")
#: Centroid markers: each type's RNA and ATAC centroid.
MOD_MARKER = {"RNA": ("o", 46), "ATAC": ("^", 56)}
MIN_CENTROID = 10
#: The OT setting drawn in the agreement panel (the sharpest tested); the others stay in the CSV.
OT_DRAWN = "agreement_ot_001"
#: Lineage of a type -> its class in ``cell_types.csv``, checked before drawing.
CLASS_OF_LINEAGE = {"astro": "glia", "oligo": "glia", "micro": "glia", "excitatory": "excitatory",
                    "inhibitory": "interneuron"}
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 10, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": AXIS,
                     "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK2, "xtick.major.size": 3, "ytick.major.size": 0,
                     "legend.frameon": False})


def load() -> dict:
    """Read the package CSVs."""
    names = ("map_nuclei", "paths", "herring_scorecard", "agreement_vs_resolution",
             "cell_types", "type_centroids", "resolution_stats", "settings")
    return {k: pd.read_csv(HERE / f"{k}.csv") for k in names}


def check(what: str, ok: bool) -> None:
    """Refuse to draw when a recomputed value differs from its CSV."""
    if not ok:
        raise RuntimeError(f"{what}: drawn values differ from the CSV")


def herring_pairs(score: pd.DataFrame) -> set:
    """Every (root cohort, end type) that one of Herring's arrows joins, from the scorecard."""
    return {(o, e) for o, dest in zip(score.origin, score.destinations) for e in dest.split()}


def herring_own(score: pd.DataFrame) -> set:
    """The (root cohort, end type) of Herring's own arrows only.

    The scorecard's rows that are not progenitor summaries: each type's developing sub-clusters
    (the glia: the type's Gestation nuclei; LAMP5-NOS1: MGE_dev) to its target. The progenitor
    cohorts' branches to the same targets are left out.
    """
    own = score[~score.summary.astype(bool)]
    return {(o, e) for o, dest in zip(own.origin, own.destinations) for e in dest.split()}


def own_reach(score: pd.DataFrame, seed: int) -> dict:
    """The reach of each type's own Gestation cells on the map's seed.

    Parameters
    ----------
    score : pandas.DataFrame
        ``herring_scorecard.csv``.
    seed : int
        The map's seed.

    Returns
    -------
    dict of (str, str) to float
        ``(root cohort, end type)`` -> share of the cohort ending there (the scorecard's rollout:
        <= 300 cells, 3 sampled paths each), for the arrows whose root cohort is a type's own
        Gestation cells (``dev:<type>`` or a glial type); progenitor roots are left out.
    """
    s = score[(score.arm == "lineage") & ~score.summary.astype(bool) & (score.seed == seed)]
    s = s[s.origin.str.startswith("dev:") | s.origin.isin(GLIA_ROOTS)]
    check("herring_scorecard.csv: one target per own arrow on the map's seed",
          bool(s.destinations.str.split().str.len().eq(1).all())
          and not s.duplicated(["origin", "destinations"]).any())
    return {(o, e): float(v) for o, e, v in zip(s.origin, s.destinations, s.share)}


def scorecard_agreement(score: pd.DataFrame, t: str) -> float:
    """A mature type's agreement recomputed from the scorecard.

    The 3-seed mean share of the type's root cohort (its developing sub-clusters when the
    scorecard has them, else its own Gestation cohort) reaching it; OPC counts OPC or ODC, the
    sum of the "OPC -> ODC" and "OPC maturation" rows.
    """
    s = score[(score.arm == "lineage") & ~score.summary.astype(bool)]
    root = f"dev:{t}" if (s.origin == f"dev:{t}").any() else t
    rows = s[(s.origin == root) & s.destinations.isin({"OPC", "Oligo"} if t == "OPC" else {t})]
    if rows.empty:
        raise RuntimeError(f"herring_scorecard.csv: no row scores {t}")
    return float(rows.groupby("seed").share.sum().mean())


def tidy(ax) -> None:
    """Recessive chrome: no top/right spines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def title(ax, letter: str, text: str, pad: float = 6) -> None:
    """Panel letter in bold, title in ink."""
    ax.set_title(f"$\\bf{{{letter}}}$  {text}", loc="left", color=INK, pad=pad)


def repel(ax, texts: list, iters: int = 80) -> None:
    """Nudge overlapping text labels apart vertically (display space)."""
    if not texts:
        return
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for _ in range(iters):
        bbs = [t.get_window_extent(r).expanded(1.06, 1.2) for t in texts]
        moved = False
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if bbs[i].overlaps(bbs[j]):
                    ci, cj = bbs[i].y0 + bbs[i].height / 2, bbs[j].y0 + bbs[j].height / 2
                    sgn = 1.0 if ci >= cj else -1.0
                    shift = 0.35 * max(bbs[i].height, bbs[j].height)
                    for t, s in ((texts[i], sgn), (texts[j], -sgn)):
                        x, y = ax.transData.transform(t.get_position())
                        t.set_position(ax.transData.inverted().transform((x, y + s * shift)))
                    moved = True
        if not moved:
            break


def avoid_heads(ax, texts: list, boxes: list, iters: int = 40) -> None:
    """Move island labels off every arrowhead and arrow end (display space).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    texts : list of matplotlib.text.Text
    boxes : list of tuple
        ``(x0, y0, x1, y1)`` in display pixels: each chevron, and boxes along the last stretch
        of each shaft (``arrow_end_boxes``).
    iters : int
    """
    if not texts or not boxes:
        return
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    def hits(bb, skip=None) -> int:
        """Heads and other labels a label box overlaps."""
        n = sum(not (bb.x1 < x0 or bb.x0 > x1 or bb.y1 < y0 or bb.y0 > y1)
                for x0, y0, x1, y1 in boxes)
        for o in texts:
            if o is not skip and bb.overlaps(o.get_window_extent(rend).expanded(1.04, 1.1)):
                n += 1
        return n

    for _ in range(iters):
        moved = False
        for t in texts:
            bb = t.get_window_extent(rend).expanded(1.08, 1.25)
            over = [b for b in boxes
                    if not (bb.x1 < b[0] or bb.x0 > b[2] or bb.y1 < b[1] or bb.y0 > b[3])]
            if not over:
                continue
            x0, y0, x1, y1 = over[0]
            # the four shifts that clear this head; keep the smallest that clears everything
            cands = [(0.0, y1 - bb.y0 + 1), (0.0, y0 - bb.y1 - 1),
                     (x1 - bb.x0 + 1, 0.0), (x0 - bb.x1 - 1, 0.0)]
            best = min(cands, key=lambda s: (hits(bb.translated(*s), skip=t), np.hypot(*s)))
            x, y = ax.transData.transform(t.get_position())
            t.set_position(ax.transData.inverted().transform((x + best[0], y + best[1])))
            moved = True
        if not moved:
            break


def arrow_cut(xy: np.ndarray, diag: float) -> tuple:
    """Where ``arrow_path`` cuts a median path.

    Parameters
    ----------
    xy : numpy.ndarray
        ``(T, 2)`` map positions in time order.
    diag : float
        The map's diagonal.

    Returns
    -------
    leave, first : int
        The first index outside the start region, and the first index of arrival.
    start, end : numpy.ndarray
        The start region's mean and the settled mean.
    """
    r = min(ARRIVE * diag, 0.25 * float(np.hypot(*(xy[-1] - xy[0]))))
    d = np.hypot(*(xy - xy[-1]).T)
    stay = next(i for i in range(len(xy)) if d[i:].max() < r)     # settled from here on
    end = xy[stay:].mean(0)
    first = next(i for i in range(len(xy)) if np.hypot(*(xy[i] - end)) < r)
    # Symmetrically at the start: dwelling within r of the start is replaced by its mean.
    d0 = np.hypot(*(xy - xy[0]).T)
    leave = next((i for i in range(len(xy)) if d0[i] > r), len(xy))
    start = xy[:leave].mean(0)
    return leave, first, start, end


def arrow_path(xy: np.ndarray, diag: float) -> np.ndarray:
    """A median path as drawn: cut at its first arrival where the cohort settles, smoothed.

    Parameters
    ----------
    xy : numpy.ndarray
        ``(T, 2)`` map positions in time order.
    diag : float
        The map's diagonal.

    Returns
    -------
    numpy.ndarray
        ``(n, 2)`` vertices from the start to the settled mean.
    """
    leave, first, start, end = arrow_cut(xy, diag)
    pts = np.vstack([start, xy[leave:first], end]) if first > leave else np.vstack([start, end])
    pts = pts[np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 1e-9]]
    if len(pts) < 4:
        return np.linspace(pts[0], pts[-1], 50)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    u = np.linspace(0.0, s[-1], 80)                                  # uniform in arc length
    pts = np.c_[np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])]
    tck, _ = splprep(pts.T, s=len(pts) * (SPLINE_TOL * diag) ** 2, k=3)
    return np.column_stack(splev(np.linspace(0.0, 1.0, 240), tck))


def arrow_geometry(ax, v: np.ndarray, lw: float):
    """The shaft and the chevron of one arrow, in data coordinates (built in display space).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes with final limits and position.
    v : numpy.ndarray
        ``(n, 2)`` path vertices from ``arrow_path``, tip last.
    lw : float
        Shaft line width (points).

    Returns
    -------
    shaft : numpy.ndarray
        The path cut where the chevron's inner edges are a shaft width apart.
    chevron : numpy.ndarray
        ``(3, 2)``: leg end, tip, leg end.
    head_lw : float
        Chevron line width (points).
    """
    px = ax.figure.dpi / 72.0
    to_px, to_d = ax.transData.transform, ax.transData.inverted().transform
    V = to_px(v)
    n = len(V)
    back = np.r_[0.0, np.cumsum(np.hypot(*np.diff(V[::-1], axis=0).T))]  # distance from the tip

    def behind(dist: float):
        """The point ``dist`` pixels behind the tip along the path, and the vertex before it."""
        j = int(np.searchsorted(back, dist))
        if j >= n:
            return V[0], 0
        a, b = V[n - j], V[n - 1 - j]               # a nearer the tip, b farther
        f = (dist - back[j - 1]) / max(back[j] - back[j - 1], 1e-9) if j else 0.0
        return a + (b - a) * f, n - 1 - j

    th = np.radians(HEAD_ANGLE)
    head_lw = max(HEAD_LW * lw, HEAD_LW_MIN)
    leg = max(HEAD_LEG[0] + HEAD_LEG[1] * lw, HEAD_LEG_MIN) * px
    tip = V[-1]
    q, _ = behind(0.8 * leg)                        # the chord over the head's own length
    u = (tip - q) / max(float(np.hypot(*(tip - q))), 1e-9)
    rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    chevron = np.vstack([tip - leg * (rot(th) @ u), tip, tip - leg * (rot(-th) @ u)])
    stop, i = behind((lw / 2 + head_lw / (2 * np.cos(th))) / np.tan(th) * px)
    shaft = np.vstack([V[: i + 1], stop]) if i > 0 else np.vstack([V[0], stop])
    return to_d(shaft), to_d(chevron), head_lw


def arrow_end_boxes(ax, shaft: np.ndarray, chevron: np.ndarray, lw: float,
                    head_lw: float) -> list:
    """Display boxes a label must not cover: the chevron and the shaft's last stretch.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    shaft, chevron : numpy.ndarray
        From ``arrow_geometry``, data coordinates.
    lw, head_lw : float
        Shaft and chevron line widths (points).

    Returns
    -------
    list of tuple
        ``(x0, y0, x1, y1)`` in display pixels.
    """
    px = ax.figure.dpi / 72.0
    to_px = ax.transData.transform
    c = to_px(chevron)
    pad = ((head_lw + 1.8) / 2 + 1.5) * px                 # the outline, and a small gap
    boxes = [(c[:, 0].min() - pad, c[:, 1].min() - pad, c[:, 0].max() + pad, c[:, 1].max() + pad)]
    s = to_px(shaft)[::-1]                                  # from the shaft's end backwards
    back = np.r_[0.0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
    reach = END_CLEAR * float(np.hypot(*(c[0] - c[1])))     # this many leg lengths
    h = ((lw + 1.8) / 2 + 1.5) * px
    for x, y in s[back <= reach][::3]:
        boxes.append((x - h, y - h, x + h, y + h))
    return boxes


LABEL_TYPES = ["PN_dev", "L2-3", "L4", "L5-6", "MGE_dev", "CGE_dev", "PV", "PV_SCUBE3", "SST",
               "VIP", "ID2", "LAMP5", "Astro", "OPC", "Oligo", "Micro"]


def label_anchor(m: pd.DataFrame, t: str):
    """Where a type's island label sits on the map, or None (fewer than 50 RNA nuclei).

    A mature type is labelled where its adult nuclei are, which is where its arrows end; the
    progenitors (all fetal) where all their nuclei are.

    Parameters
    ----------
    m : pandas.DataFrame
        The map's nuclei (``map_nuclei.csv``).
    t : str
        The type.

    Returns
    -------
    tuple of float or None
    """
    adult = m.log_age >= np.log1p(20.0)            # Herring's adult stage, >= 20 years
    s = m[(m.cell_type == t) & (m.modality == "RNA")]
    if len(s) < 50:
        return None
    sa = s[adult.loc[s.index]]
    if not t.endswith("_dev") and len(sa) >= ADULT_LABEL_MIN:
        s = sa
    return s.x.median(), s.y.median()


def draw_arrow(ax, g: pd.DataFrame, diag: float, col: str, lw: float) -> list:
    """One arrow: its shaft and chevron.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes with final limits and position.
    g : pandas.DataFrame
        One branch of ``paths.csv``, in time order.
    diag : float
        The map's diagonal.
    col : str
        Colour.
    lw : float
        Shaft line width (points).

    Returns
    -------
    list of tuple
        Display boxes labels must not cover (``arrow_end_boxes``).
    """
    xy = g[["x", "y"]].values
    v = arrow_path(xy, diag)
    shaft, chev, hlw = arrow_geometry(ax, v, lw)
    halo = [pe.Stroke(linewidth=lw + 1.8, foreground="white"), pe.Normal()]
    ax.plot(*shaft.T, color=col, lw=lw, solid_capstyle="butt", solid_joinstyle="round",
            zorder=5, path_effects=halo)
    # the chevron's white outline under the shafts, the chevron itself above the labels
    ax.plot(*chev.T, color="white", lw=hlw + 1.8, solid_capstyle="round",
            solid_joinstyle="miter", zorder=4.9)
    ax.plot(*chev.T, color=col, lw=hlw, solid_capstyle="round", solid_joinstyle="miter",
            zorder=8)
    return arrow_end_boxes(ax, shaft, chev, lw, hlw)


def draw_map(ax, d: dict, fig, drop_ticks: tuple = (), names: dict = TRIM_DISPLAY,
             age_title: str = "sample age of the observed nuclei", fs: float = 1.0,
             label_fs: float | None = None) -> None:
    """Age-coloured map, island labels, the SDE version of Herring's arrows.

    An arrow is drawn for every type whose own Gestation cells (its developing sub-clusters;
    glia: all its Gestation nuclei) reach it, along the median path of those that do, when they
    are at least ``MIN_SHARE`` of the cohort; refuses if one is missing.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    d : dict
        The package CSVs.
    fig : matplotlib.figure.Figure
    drop_ticks : tuple of str
        Labels of ``AGE_TICKS`` left off the colour bar.
    names : dict
        Printed type names.
    age_title : str
        The colour bar's title.
    fs : float
        Multiplies every text size drawn here.
    label_fs : float, optional
        Multiplies the cell-type labels' size (default ``fs``).
    """
    m = d["map_nuclei"].sort_values("log_age")
    sc = ax.scatter(m.x, m.y, c=m.log_age, cmap="viridis", s=1.0, lw=0, alpha=0.65,
                    rasterized=True)
    seed = int(d["settings"].seed_map.iloc[0])
    rch = own_reach(d["herring_scorecard"], seed)
    texts = []
    for t in LABEL_TYPES:
        xy = label_anchor(m, t)
        if xy is None:
            continue
        texts.append(ax.text(xy[0], xy[1], names.get(t, t),
                             fontsize=8.5 * (fs if label_fs is None else label_fs),
                             weight="bold", color=INK, ha="center", va="center",
                             path_effects=HALO, zorder=7))
    p = d["paths"]
    pairs = herring_pairs(d["herring_scorecard"])
    first = p.drop_duplicates(["cohort", "end_type"])
    check("paths.csv: Herring flags", all(bool(h) == ((c, e) in pairs) for c, e, h in
                                          zip(first.cohort, first.end_type, first.herring)))
    check("paths.csv: one share per branch",
          bool((p.groupby(["cohort", "end_type"]).share.nunique() == 1).all()))
    p = p[p.herring.astype(bool)]                       # Herring's arrows only
    own = herring_own(d["herring_scorecard"])           # no progenitor cohorts
    p = p[[(c, e) in own for c, e in zip(p.cohort, p.end_type)]]
    p = p[[(c, e) in rch for c, e in zip(p.cohort, p.end_type)]]   # own Gestation cells only
    diag = float(np.hypot(np.ptp(m.x), np.ptp(m.y)))
    # The arrows are built in display space, so the limits are fixed first.
    ax.autoscale_view()
    ax.set_xlim(ax.get_xlim()); ax.set_ylim(ax.get_ylim())
    fig.canvas.draw()
    keep_off = []                                   # display boxes labels must not cover
    for (c, e), g in p.groupby(["cohort", "end_type"], sort=False):
        g = g.sort_values("t")
        share = float(g.share.iloc[0])
        if share < MIN_SHARE:
            continue
        lw = 0.9 + 3.2 * share
        keep_off += draw_arrow(ax, g, diag, INK, lw)
    avoid_heads(ax, texts, keep_off)
    repel(ax, texts)
    avoid_heads(ax, texts, keep_off)                # the label-label nudges may land on a head
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    cax = ax.inset_axes([0.66, 0.07, 0.31, 0.02])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cbt = [t for t in AGE_TICKS if t[1] != "birth" and t[1] not in drop_ticks]
    cb.set_ticks([np.log1p(a) for a, _ in cbt], labels=[lab for _, lab in cbt])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5 * fs, length=2, color=INK2)
    cb.ax.set_title(age_title, fontsize=8 * fs, color=INK2, loc="left")
    drawn = {(c, e) for (c, e), g in p.groupby(["cohort", "end_type"])
             if float(g.share.iloc[0]) >= MIN_SHARE}
    # the rule: every type its own cells reach
    check("every type whose own Gestation cells reach it has an arrow",
          all(v == 0 or k in drawn for k, v in rch.items()))


def palette(types: pd.DataFrame) -> dict:
    """tab20 by rank in the order of ``cell_types.csv``."""
    return {t: plt.get_cmap("tab20")(i % 20) for i, t in enumerate(types["cell_type"])}


def draw_types(ax, d: dict, fs: float = 1.0) -> None:
    """The map coloured by cell type, with each type's RNA and ATAC centroids.

    The legend (one entry per type in ``cell_types.csv`` order, then the two centroid markers)
    is drawn inside ``ax``, split over its two lower corners.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    d : dict
        The package CSVs.
    fs : float
        Multiplies the legend's text size.
    """
    m, types = d["map_nuclei"], d["cell_types"]
    pal = palette(types)
    if set(m.cell_type) - set(types.cell_type):
        raise RuntimeError("a map nucleus has a type that Table 1 does not list")
    for t in types.cell_type:
        s = m[m.cell_type == t]
        ax.scatter(s.x, s.y, s=1.0, lw=0, alpha=0.45, color=pal[t], rasterized=True, zorder=2)
    # Connectors join each type's two centroids; their length is not a measure of alignment.
    cen = {}
    for t in types.cell_type:
        s = m[m.cell_type == t]
        by = {mod: s.loc[s.modality == mod, ["x", "y"]].values for mod in ("RNA", "ATAC")}
        if min(len(v) for v in by.values()) >= MIN_CENTROID:
            cen[t] = {mod: (len(v), v.mean(0)) for mod, v in by.items()}
    got = [(t, mod, n, *xy) for t, c in cen.items() for mod, (n, xy) in c.items()]
    ref = list(d["type_centroids"][["cell_type", "modality", "n", "x", "y"]]
               .itertuples(index=False, name=None))
    check("type_centroids.csv", len(got) == len(ref) and all(
        (t, mod, n) == (rt, rm, rn) and abs(x - rx) <= 5e-4 + 1e-9 and abs(y - ry) <= 5e-4 + 1e-9
        for (t, mod, n, x, y), (rt, rm, rn, rx, ry) in zip(got, ref)))
    for t, c in cen.items():
        rc, ac = c["RNA"][1], c["ATAC"][1]
        ax.plot([rc[0], ac[0]], [rc[1], ac[1]], color="0.2", lw=1.0, zorder=5)
        for mod, xy in (("RNA", rc), ("ATAC", ac)):
            marker, size = MOD_MARKER[mod]
            ax.scatter(*xy, marker=marker, s=size, color=pal[t], edgecolors="k", linewidths=0.8,
                       zorder=6)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    handles = [Patch(facecolor=pal[t], edgecolor="none", label=TRIM_DISPLAY.get(t, t))
               for t in types.cell_type]
    handles += [Line2D([], [], color="k", ls="", marker="o", ms=5, label="RNA centroid"),
                Line2D([], [], color="k", ls="", marker="^", ms=5.5, label="ATAC centroid")]
    # Legend inside the map, split over its two empty lower corners: progenitors and
    # excitatory types in one column at lower left; the rest and the two keys at lower right.
    cls = types.cell_class.values
    n_left = int(np.isin(cls, ("progenitor", "excitatory")).sum())
    check("cell_types.csv: progenitors and excitatory types lead Table 1's order",
          bool(np.isin(cls[:n_left], ("progenitor", "excitatory")).all()))
    kw = dict(fontsize=7.5 * fs, handlelength=1.2, columnspacing=0.9, labelspacing=0.35,
              borderaxespad=0.2, alignment="left")
    ax.add_artist(ax.legend(handles=handles[:n_left], loc="lower left", ncol=1, **kw))
    ax.legend(handles=handles[n_left:], loc="lower right", ncol=2, **kw)


def clear_labels(ax, texts: list, rows: list, marks: list, xs: list, gap: float = 2.2) -> None:
    """Move a type label that touches another type's marks to the left of its own point.

    A label whose box touches another type's filled or open marker, or the connector between
    them, is right-aligned ``gap`` to the left of its own point. Refuses if a label then still
    touches another type's marks or another label.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    texts : list of matplotlib.text.Text
        The type labels, after ``repel``.
    rows : list of int
        Each label's index into ``marks``.
    marks : list of tuple
        Per type: (x, SDE agreement, OT agreement), in data units.
    xs : list of float
        Each label's own point's x.
    gap : float
        Data units between a point and its label.
    """
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pad = np.sqrt(34) / 2 * fig.dpi / 72                # a marker's radius, in pixels

    def hits(k: int) -> bool:
        bb = texts[k].get_window_extent(rend)
        for j, (mx, my, mo) in enumerate(marks):
            if j == rows[k]:
                continue
            (px, p0), (_, p1) = ax.transData.transform([(mx, my), (mx, mo)])
            lo, hi = min(p0, p1), max(p0, p1)
            if bb.x0 - pad <= px <= bb.x1 + pad and bb.y0 <= hi + pad and bb.y1 >= lo - pad:
                return True
        return False

    for k, t in enumerate(texts):
        if hits(k):
            t.set_position((xs[k] - gap, t.get_position()[1]))
            t.set_horizontalalignment("right")
    check("(c) type labels clear of the other types' marks", not any(hits(k) for k in
                                                                    range(len(texts))))
    bbs = [t.get_window_extent(rend) for t in texts]
    check("(c) type labels clear of each other",
          not any(bbs[i].overlaps(bbs[j]) for i in range(len(bbs)) for j in range(i + 1, len(bbs))))


def draw_resolution(ax, d: dict, fs: float = 1.0) -> None:
    """Agreement with Herring vs how well chromatin separates the type.

    One marker shape for every type: solid for the SDE, hollow for stage-to-stage OT. The
    Spearman statistics are recomputed and checked against ``resolution_stats.csv``, not drawn.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    d : dict
        The package CSVs.
    fs : float
        Multiplies every text size drawn here, before the type labels are placed.
    """
    # A type needs both values; LAMP5-NOS1 has a resolution but no root cohort of its own.
    r = d["agreement_vs_resolution"].dropna(subset=["atac_resolution", "agreement"])
    mk = dict.fromkeys(CLASS_OF_LINEAGE, "o")   # one shape; fill alone tells SDE from OT
    nm = TRIM_DISPLAY                           # printed type names
    x, y = r.atac_resolution * 100, r.agreement * 100
    yo = r[OT_DRAWN] * 100                     # stage-to-stage OT, same rule (open markers)
    cls = d["cell_types"].set_index("cell_type").cell_class
    check("agreement_vs_resolution.csv: lineage vs Table 1's class",
          all(cls[t] == CLASS_OF_LINEAGE[lin] for t, lin in zip(r.cell_type, r.lineage)))
    check("agreement_vs_resolution.csv: SDE agreement vs the scorecard",
          all(abs(a - scorecard_agreement(d["herring_scorecard"], t)) <= 2e-4
              for t, a in zip(r.cell_type, r.agreement)))
    drawn = {"open": [], "filled": []}
    for xx, yy, oo, lin in zip(x, y, yo, r.lineage):
        ax.plot([xx, xx], [yy, oo], color=MUTED, lw=0.9, zorder=2)
        drawn["open"].append(ax.scatter(xx, oo, marker=mk[lin], s=30, facecolor="white",
                                        edgecolor=INK, lw=0.9, zorder=3).get_offsets()[0])
        drawn["filled"].append(ax.scatter(xx, yy, marker=mk[lin], s=34, color=INK,
                                          edgecolor="white", lw=1.0, zorder=4).get_offsets()[0])
    check("(c) markers", np.allclose(np.array(drawn["filled"], float), np.c_[x, y], atol=1e-9)
          and np.allclose(np.array(drawn["open"], float), np.c_[x, yo], atol=1e-9))
    glia = r.lineage.isin(["astro", "oligo", "micro"]).values
    texts = [ax.text(xx + 2.2, yy, nm.get(c, c), fontsize=7.5 * fs, color=INK2, va="center",
                     zorder=4) for xx, yy, c, g in zip(x, y, r.cell_type, glia) if not g]
    if glia.any():   # to the left of the glia points
        ax.text(x[glia].min() - 2.5, y[glia].mean(), ", ".join(nm.get(c, c) for c in
                r.cell_type[glia]), fontsize=7.5 * fs, color=INK2, va="center", ha="right",
                zorder=4)
    repel(ax, texts, iters=60)
    clear_labels(ax, texts, [i for i, g in enumerate(glia) if not g],
                 list(zip(x, y, yo)), [xx for xx, g in zip(x, glia) if not g])
    neu = r[r.lineage.isin(["excitatory", "inhibitory"])]
    st = d["resolution_stats"].set_index(["method", "types"])
    for lab, col in (("SDE", "agreement"), ("OT ", OT_DRAWN)):
        rho, p = spearmanr(r.atac_resolution, r[col])
        rho_n, p_n = spearmanr(neu.atac_resolution, neu[col])
        for kind, g, rr, pp in (("all", r, rho, p), ("neuronal", neu, rho_n, p_n)):
            ref = st.loc[(lab.strip(), kind)]
            check(f"resolution_stats.csv: {lab.strip()}, {kind} types",
                  ref.column == col and int(ref.n) == len(g) and abs(rr - ref.rho) <= 1e-9
                  and abs(pp - ref.p) <= 1e-6 * pp + 1e-15)
    ax.set_xlim(-4, 118); ax.set_ylim(-4, 112)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    tidy(ax)
    ax.set_ylabel("Agreement with Herring (%)")
    ax.set_xlabel("ATAC resolution of the type (%)")
    # legend markers as drawn: scatter s is the marker's area in points^2, so ms = sqrt(s)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec="white", mew=1.0,
                              ms=np.sqrt(34), label="SDE"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.9,
                              ms=np.sqrt(30), label="Stage-to-stage OT")],
              loc="lower right", fontsize=7.2 * fs, handletextpad=0.2, borderaxespad=0.2)


def trim_figure(d: dict) -> None:
    """The figure: cell-type map, SDE trajectory map and agreement vs ATAC resolution.

    Writes ``pfc_sde_trajectories.svg`` and ``.png`` next to this script.

    Parameters
    ----------
    d : dict
        The package CSVs.
    """
    with plt.rc_context({key: plt.rcParams[key] * TEXT_SCALE for key in TEXT_RC}):
        _trim_figure(d)


def _trim_figure(d: dict) -> None:
    """``trim_figure``'s drawing, under the scaled theme sizes."""
    # One row of three panels; the height fixes the maps' size and shape.
    fig = plt.figure(figsize=(20, 8.6 * 2 / (2 + 0.06) / 1.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.82], wspace=0.12)
    ax_t = fig.add_subplot(gs[0, 0])                # cell types
    ax_a = fig.add_subplot(gs[0, 1])                # SDE trajectories
    ax_c = fig.add_subplot(gs[0, 2])
    # The trajectory map is drawn first: it fixes the frame that the cell-type map copies.
    draw_map(ax_a, d, fig, drop_ticks=("40 yr",),
             names=TRIM_DISPLAY, age_title="Sample age", fs=TEXT_SCALE,
             label_fs=MAP_LABEL_SCALE)
    title(ax_a, "b", "UMAP: SDE trajectories")
    # Cell types, with the type legend inside the map (``draw_types``).
    draw_types(ax_t, d, fs=TEXT_SCALE)
    ax_t.set_xlim(ax_a.get_xlim()); ax_t.set_ylim(ax_a.get_ylim())
    title(ax_t, "a", "UMAP: cell types")
    ax_c.set_box_aspect(1.0)
    ax_c.set_anchor("N")
    draw_resolution(ax_c, d, fs=TEXT_SCALE)
    title(ax_c, "c", "Trajectory agreement vs ATAC resolution")
    for ext in (".svg", ".png"):
        fig.savefig(HERE / f"pfc_sde_trajectories{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Draw and save the figure."""
    d = load()
    # Cell types, SDE trajectories, agreement vs ATAC resolution. The map shows one seed of three.
    trim_figure(d)


if __name__ == "__main__":
    main()
