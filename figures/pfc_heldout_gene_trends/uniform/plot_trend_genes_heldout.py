"""Herring et al.'s gene trends in held-out PFC libraries, with the SDE's predictions overlaid.

One row per cell type (the glial trajectories merged into one row), one column per trend class:
the held-out values of the class's genes as one dot per library (mean, ± 1 SD across genes) and
the SDE's mean with a band of ± 1 SD.

Reads the CSVs next to this script:
  rows.csv           per Herring trajectory: big type, status (SDE or not), seeded from MGE
                     progenitors or not
  big_types_glia.csv per trajectory: its row in the figure
  stages.csv         the six stages and their SDE times (x axis: stages evenly spaced)
  donors.csv         per trajectory and stage: the held-out library, its SDE time, nuclei
  data.csv           per trajectory and trend gene: Herring's trend and the held-out values,
                     z-scored across the held-out libraries (empty: none at that stage, or constant)
  sde.csv            the same genes under the SDE: paths from the held-out root nuclei (both
                     modalities, 50 per nucleus) that end in the target type, decoded and averaged
                     over the seed models with enough paths, at the held-out ages (p_<stage>) and
                     on the SDE's own time (t<time>), z-scored the same way
  trend_r.csv, gene_r.csv, class_courses.csv
                     r of predicted vs observed trends and genes, class courses
  drawn_values_glia.csv
                     per row: pooled class r and median gene r of each predictor
Before drawing, the script recomputes every SDE r, the class courses and each row's values, checks
each row's trajectories against TYPE_MEMBERS_GLIA, and refuses on a mismatch. The Gestation
library seeds the SDE: it is drawn but not scored. The figure prints no r.
Writes pfc_trend_genes_heldout_types_glia_band.{svg,png}.

Run: python plot_trend_genes_heldout.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple

HERE = Path(__file__).resolve().parent
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
BLUE = "#2a78d6"
STAGE_SHORT = ("Ges", "Neo", "Inf", "Chi", "Ado", "Adu")
#: Predictors.
PREDS = ("sde", "gp_matched", "line")
#: The row names, on two lines.
TYPE_NAMES_TWO_LINE = {"excitatory neurons": "Excitatory\nneuron",
                       "MGE interneurons": "Interneuron\n(MGE)",
                       "CGE interneurons": "Interneuron\n(CGE)", "glia": "Glia"}
#: The figure's rows.
TYPES_GLIA = ("excitatory neurons", "MGE interneurons", "CGE interneurons", "glia")
#: The trajectories merged into its glia row.
GLIA_KEYS = ("Astro", "OPC", "ODC", "Micro")
#: Per neuron row: the trajectories pooled (with an SDE), those left out (no SDE), and those
#: seeded from MGE progenitors.
#: Uniform sampling: L5-6-TLE4, LAMP5 and ID2 have too few paths, as PV-SCUBE3 has (rows.csv
#: status), so they are listed as left out.
TYPE_MEMBERS = {
    "excitatory neurons": (["L2-3", "L4", "L5-6_THEMIS"], ["L5-6_TLE4"], []),
    "MGE interneurons": (["SST", "PV"], ["PV_SCUBE3", "LAMP5"], ["SST", "PV"]),
    "CGE interneurons": (["VIP"], ["ID2"], []),
}
#: The same for every row: the glia row pools all four glial trajectories.
TYPE_MEMBERS_GLIA = {**{k: TYPE_MEMBERS[k] for k in TYPES_GLIA[:3]},
                     "glia": (["Astro", "OPC", "ODC", "Micro"], [], [])}
TYPES_TITLE = "Model predictions on held-out data"
#: The SDE (mean, band, key) is drawn in blue.
TYPES_GLIA_SDE_COLOR = BLUE
#: The y tick labels (z-scores), on the left column.
Y_TICKS = (-2, 0, 2)
CLASS_OF = {**{f"G{i}": "up" for i in range(1, 5)}, **{f"G{i}": "trans_up" for i in range(5, 8)},
            **{f"G{i}": "trans_down" for i in range(8, 10)},
            **{f"G{i}": "down" for i in range(10, 15)}}
TREND_CLASSES = (("up", "rising", "G1–G4"), ("trans_up", "transient up", "G5–G7"),
                 ("trans_down", "transient down", "G8–G9"), ("down", "falling", "G10–G14"))
LATER = ("Neonatal", "Infancy", "Childhood", "Adolescence", "Adulthood")
TOL_R, TOL_GENE, TOL_MED = 1e-3, 2e-3, 1e-6
#: Tolerance for the all-library SDE r: stored at 6 dp, tight enough to catch one Gestation
#: value changed by 0.5 (r moves by 2e-4).
TOL_R_ALL = 1e-5
BAND_ALPHA = 0.2
#: The observed snapshots: dot size (points), bar width, cap length.
SNAP_MS, SNAP_LW, SNAP_CAP = 3.2, 0.8, 1.6
YL = 2.7
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.linewidth": 0.6,
                     "legend.frameon": False, "svg.hashsalt": "trend_genes_heldout"})


def load() -> dict:
    """Read the CSVs next to this script."""
    d = {k: pd.read_csv(HERE / f"{k}.csv") for k in ("rows", "stages", "donors", "data", "sde",
                                                    "trend_r", "gene_r", "class_courses",
                                                    "big_types_glia", "drawn_values_glia")}
    d["rows"]["big_type"] = d["rows"]["big_type"].fillna("").astype(str)
    d["big_types_glia"]["big_type"] = d["big_types_glia"]["big_type"].fillna("").astype(str)
    return d


def glia_view(d: dict) -> dict:
    """The data as seen by the figure: big types from big_types_glia.csv.

    Raises
    ------
    RuntimeError
        If big_types_glia.csv does not list rows.csv's trajectories in order, or differs from
        rows.csv's big_type other than by putting :data:`GLIA_KEYS` in "glia".
    """
    rows, g = d["rows"], d["big_types_glia"]
    if list(g.key) != list(rows.key):
        raise RuntimeError("big_types_glia.csv: not rows.csv's trajectories in order")
    want = np.where(rows.key.isin(GLIA_KEYS), "glia", rows.big_type)
    if list(g.big_type) != list(want):
        raise RuntimeError(f"big_types_glia.csv differs from rows.csv beyond the glia merge: "
                           f"{list(g.big_type)} vs {list(want)}")
    return {**d, "rows": rows.assign(big_type=g.big_type.values),
            "drawn_values": d["drawn_values_glia"]}


def check_type_values(d: dict, types: tuple) -> None:
    """Recompute each big type's pooled class r and median per-gene r; refuse on a mismatch.

    Raises
    ------
    RuntimeError
        If a value is missing from, or differs from, ``d["drawn_values"]``.
    """
    dv = d["drawn_values"]
    for bt in types:
        for item, val in type_values(d, bt).items():
            ref = dv[(dv.key == bt) & (dv.item == item)].value
            if len(ref) != 1:
                raise RuntimeError(f"{bt} {item}: no drawn value")
            ref = float(ref.iloc[0])
            if np.isnan(ref) != np.isnan(val) or (not np.isnan(ref) and abs(ref - val) > TOL_MED):
                raise RuntimeError(f"{bt} {item}: {val:.6f} differs from {ref:.6f}")


def time_cols(df: pd.DataFrame) -> tuple[list, np.ndarray]:
    """The curve columns (t<time>) and their times."""
    cols = [c for c in df.columns if c[0] == "t" and c[1:2].isdigit()]
    return cols, np.array([float(c[1:]) for c in cols])


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r of two courses (NaN when either is constant)."""
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rez(X: np.ndarray) -> np.ndarray:
    """Re-z-score each row (gene) across its columns; NaN for a constant row.

    z-scoring is invariant to each gene's affine transform, so re-z-scoring the stored values
    over the scored libraries equals z-scoring the raw values over them.
    """
    sd = X.std(1, keepdims=True)
    out = np.full(X.shape, np.nan)
    ok = (sd[:, 0] > 0) & ~np.isnan(sd[:, 0])
    out[ok] = (X[ok] - X[ok].mean(1, keepdims=True)) / sd[ok]
    return out


def donor_stages(d: dict, key: str) -> pd.DataFrame:
    """A trajectory's held-out libraries in stage order, with their x position."""
    dn = d["donors"][d["donors"].key == key].copy()
    st = d["stages"]
    dn["x"] = np.interp(dn.tau.values, st.tau.values, np.arange(6.0))
    return dn.set_index("stage").reindex([s for s in st.stage if s in set(dn.stage)])


def scored(d: dict, key: str) -> list:
    """The stages of a trajectory's scored held-out libraries (all but Gestation)."""
    return [s for s in donor_stages(d, key).index if s != "Gestation"]


def type_keys(d: dict, bt: str) -> list:
    """A big type's trajectories with an SDE (the pooled ones)."""
    r = d["rows"]
    return r[(r.big_type == bt) & (r.status == "ok")].key.tolist()


def pooled_course(cc: pd.DataFrame, keys: list, cls: str, pred: str) -> np.ndarray:
    """A big type's class course: the gene-weighted mean of its trajectories' class courses."""
    x = cc[(cc.key.isin(keys)) & (cc.trend_class == cls) & (cc.predictor == pred)]
    V = x[list(LATER)].values
    w = np.where(np.isnan(V), 0.0, x.n_genes.values[:, None].astype(float))
    with np.errstate(invalid="ignore"):
        return np.nansum(np.nan_to_num(V) * w, 0) / w.sum(0)


def type_values(d: dict, bt: str) -> dict:
    """The values stored for one big type, recomputed from class_courses.csv and gene_r.csv."""
    keys, cc, out = type_keys(d, bt), d["class_courses"], {}
    for cls, _n, _g in TREND_CLASSES:
        obs = pooled_course(cc, keys, cls, "observed")
        for p in PREDS:
            pr = pooled_course(cc, keys, cls, p)
            ok = ~np.isnan(obs) & ~np.isnan(pr)
            out[f"class_r:{cls}:{p}"] = (float(np.corrcoef(pr[ok], obs[ok])[0, 1])
                                         if ok.sum() > 2 else np.nan)
    gr = d["gene_r"][d["gene_r"].key.isin(keys)]
    for p in PREDS:
        out[f"type_gene_{p}"] = float(np.median(gr[f"r_{p}"].dropna()))
    cls_of = gr.trend.map(CLASS_OF)
    for cls, _n, _g in TREND_CLASSES:
        for p in PREDS:
            v = gr[cls_of == cls][f"r_{p}"].dropna()
            out[f"class_gene:{cls}:{p}"] = float(np.median(v)) if len(v) else np.nan
    return out


def check(d: dict) -> None:
    """Recompute every SDE r and the class courses; refuse on any mismatch.

    Raises
    ------
    RuntimeError
        If a trend's SDE and observed genes differ, a recomputed SDE trend r (gene r) differs
        from trend_r.csv (gene_r.csv) by more than 1e-3 (2e-3; the curves carry 4 decimals), the
        recomputed all-library trend r (Gestation included) from r_sde_all by more than
        :data:`TOL_R_ALL`, or a recomputed class course from class_courses.csv by more than 1e-3.
    """
    data, sde, gr = d["data"][d["data"].drawn], d["sde"][d["sde"].drawn], d["gene_r"]
    for r in d["trend_r"].itertuples():
        D = data[(data.key == r.key) & (data.trend == r.trend)]
        S = sde[(sde.key == r.key) & (sde.trend == r.trend)]
        if len(D) != r.n_genes:
            raise RuntimeError(f"{r.key} {r.trend}: {len(D)} observed genes, not {r.n_genes}")
        if np.isnan(r.r_sde):
            if len(S):
                raise RuntimeError(f"{r.key} {r.trend}: SDE curves without an r")
            continue
        if list(S.gene) != list(D.gene):
            raise RuntimeError(f"{r.key} {r.trend}: the SDE and observed genes differ")
        stg = scored(d, r.key)
        Ps, Ds = rez(S[[f"p_{s}" for s in stg]].values), rez(D[stg].values)
        got = corr(np.nanmean(Ps, 0), np.nanmean(Ds, 0))
        if abs(got - r.r_sde) > TOL_R:
            raise RuntimeError(f"{r.key} {r.trend}: r {got:.4f} differs from {r.r_sde:.4f}")
        every = list(donor_stages(d, r.key).index)   # Gestation too: its dot is drawn
        got = corr(np.nanmean(rez(S[[f"p_{s}" for s in every]].values), 0),
                   np.nanmean(rez(D[every].values), 0))
        if abs(got - r.r_sde_all) > TOL_R_ALL:
            raise RuntimeError(f"{r.key} {r.trend}: all-library r {got:.6f} differs from "
                               f"{r.r_sde_all:.6f}")
        ref = gr[(gr.key == r.key) & (gr.trend == r.trend)].set_index("gene").r_sde
        for gene, a, b in zip(S.gene, S[[f"p_{s}" for s in stg]].values, D[stg].values):
            want, got = ref[gene], corr(a, b)
            if np.isnan(want) != np.isnan(got) or (not np.isnan(want) and
                                                   abs(want - got) > TOL_GENE):
                raise RuntimeError(f"{r.key} {gene}: gene r {got} differs from {want}")
    # class courses (observed and SDE) from the genes
    data, cc = d["data"], d["class_courses"]
    for r in d["rows"][d["rows"].status == "ok"].itertuples():
        stg = scored(d, r.key)
        for cls, _n, _g in TREND_CLASSES:
            for pred, X in (("observed", data[data.key == r.key]),
                            ("sde", d["sde"][d["sde"].key == r.key])):
                X = X[X.trend.map(CLASS_OF) == cls]
                if not len(X):
                    continue
                cols = stg if pred == "observed" else [f"p_{s}" for s in stg]
                got = np.nanmean(rez(X[cols].values), 0)
                ref = cc[(cc.key == r.key) & (cc.trend_class == cls) &
                         (cc.predictor == pred)][stg].values[0]
                if np.max(np.abs(got - ref)) > TOL_R:
                    raise RuntimeError(f"{r.key} {cls} {pred}: class course differs by "
                                       f"{np.max(np.abs(got - ref)):.4f}")


def type_stage_x(d: dict, keys: list) -> tuple[list, np.ndarray]:
    """The held-out stages of a big type's trajectories and their x positions.

    Raises
    ------
    RuntimeError
        If two of the type's trajectories have different held-out libraries at a stage.
    """
    dn = d["donors"][d["donors"].key.isin(keys)]
    st = d["stages"]
    x = {}
    for s_, g in dn.groupby("stage"):
        if g.donor.nunique() != 1:
            raise RuntimeError(f"{keys} {s_}: the held-out libraries differ between trajectories")
        x[s_] = float(np.interp(g.tau.iloc[0], st.tau.values, np.arange(6.0)))
    stg = [s_ for s_ in st.stage if s_ in x]
    return stg, np.array([x[s_] for s_ in stg])


def type_panel(ax: plt.Axes, D: np.ndarray, xo: np.ndarray, S: np.ndarray, xs: np.ndarray,
               sde_color: str) -> ErrorbarContainer:
    """One big type and trend class: pooled held-out genes, their mean, the SDE overlaid.

    The observed genes are drawn as one dot per library, their mean, with a vertical bar of ± 1 SD
    across genes, unjoined; Gestation, the seed library, is drawn the same way but not scored.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    D : numpy.ndarray
        (genes, stages) held-out values, z-scored per gene across its trajectory's held-out
        libraries; NaN where a trajectory has no held-out library at that stage.
    xo : numpy.ndarray
        (stages,) x positions.
    S : numpy.ndarray
        (genes, grid) the SDE's z-scored curves: their mean is drawn as a line, the mean ± 1 SD
        across them shaded.
    xs : numpy.ndarray
        (grid,) x positions of the grid.
    sde_color : str
        Colour of the SDE's mean and band.

    Returns
    -------
    matplotlib.container.ErrorbarContainer
        The dots' container (the key's observed entry).
    """
    S = S[~np.isnan(S).any(1)]
    mu, sd = S.mean(0), S.std(0)
    ax.fill_between(xs, mu - sd, mu + sd, color=sde_color, alpha=BAND_ALPHA, lw=0, zorder=3)
    ax.plot(xs, mu, color=sde_color, lw=1.6, solid_capstyle="round", zorder=5)
    mean = np.nanmean(D, 0)
    # one dot per library, ± 1 SD across genes, unjoined; every dot solid, Gestation's too
    eb = ax.errorbar(xo, mean, yerr=np.nanstd(D, 0), fmt="o", ecolor=INK2,
                     elinewidth=SNAP_LW, capsize=SNAP_CAP, capthick=SNAP_LW, ms=SNAP_MS,
                     mew=0.8, mec=INK2, mfc=INK2, zorder=6)
    ax.set_xlim(-0.25, 5.25)
    ax.set_ylim(-YL, YL)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axhline(0, color=GRID, lw=0.5, zorder=1)
    return eb


def check_type_members(d: dict, types: tuple, members: dict) -> None:
    """Refuse if a row's trajectories differ from ``members``.

    Parameters
    ----------
    d : dict
        The loaded data, as :func:`glia_view` returns it.
    types : tuple of str
        The figure's rows.
    members : dict
        Per row (pooled, left out, seeded from MGE progenitors), as :data:`TYPE_MEMBERS_GLIA`.

    Raises
    ------
    RuntimeError
        If a big type's pooled trajectories, its trajectories without an SDE, or those seeded
        from MGE progenitors differ from ``members``, or a trajectory with a big type is in no
        row.
    """
    rows = d["rows"].set_index("key")
    for bt in types:
        keys = type_keys(d, bt)
        left_out = [k for k in rows[rows.big_type == bt].index if k not in keys]
        moved = [k for k in keys if rows.heldout_root[k]]
        if (keys, left_out, moved) != tuple(members[bt]):
            raise RuntimeError(f"{bt}: pooled {keys}, left out {left_out}, seeded from MGE "
                               f"progenitors {moved}; expected {members[bt]}")
    extra = set(rows[rows.big_type != ""].big_type) - set(types)
    if extra:
        raise RuntimeError(f"big types in no row: {sorted(extra)}")


def build_types(d: dict, types: tuple, members: dict, stem: str, sde_color: str,
                names: dict) -> None:
    """Summary: cell types x four trend classes, held-out only, the SDE overlaid.

    Observed genes as dots with ± 1 SD bars (:func:`type_panel`), a two-entry key, and the title
    centred over the panels, as the key is.

    Parameters
    ----------
    d : dict
        The loaded data, as :func:`glia_view` returns it.
    types : tuple of str
        The rows, top to bottom (:data:`TYPES_GLIA`).
    members : dict
        The expected members per row (:func:`check_type_members`).
    stem : str
        File name of the figure, without extension.
    sde_color : str
        Colour of the SDE's mean, band and key entry (:data:`TYPES_GLIA_SDE_COLOR`).
    names : dict
        Row names (:data:`TYPE_NAMES_TWO_LINE`).
    """
    check_type_members(d, types, members)
    cols, tv = time_cols(d["sde"])
    st = d["stages"]
    xs = np.interp(tv, st.tau.values, np.arange(6.0))
    data, sde = d["data"], d["sde"]
    W, left, right = 7.4, 1.42, 0.06
    step = (W - left - right) / 4
    pw, ph, gap = step - 0.14, 0.9, 0.34
    top, bottom = 0.85, 0.5
    H = top + len(types) * (ph + gap) - gap + bottom
    fig = plt.figure(figsize=(W, H))

    def at(x: float, y: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    obs_handle = None
    for i, bt in enumerate(types):
        keys = type_keys(d, bt)
        stg, xo = type_stage_x(d, keys)
        y0 = top + i * (ph + gap)
        for j, (cls, cname, grange) in enumerate(TREND_CLASSES):
            x0 = left + j * step
            Dm = data[data.key.isin(keys) & (data.trend.map(CLASS_OF) == cls)]
            Sm = sde[sde.key.isin(keys) & (sde.trend.map(CLASS_OF) == cls)]
            ax = at(x0, y0, pw, ph)
            eb = type_panel(ax, Dm[stg].values, xo, Sm[cols].values, xs, sde_color)
            obs_handle = eb if obs_handle is None else obs_handle
            if i == 0:
                fig.text((x0 + pw / 2) / W, 1 - (top - 0.22) / H, cname.capitalize(),
                         ha="center", va="bottom", fontsize=8.5, color=INK)
                fig.text((x0 + pw / 2) / W, 1 - (top - 0.06) / H, grange, ha="center",
                         va="bottom", fontsize=6.5, color=INK2)
            if i == len(types) - 1:
                ax.set_xticks(range(6))
                ax.set_xticklabels(STAGE_SHORT, fontsize=5, color=INK2)
                ax.tick_params(axis="x", length=0, pad=1.5)
            if j == 0:  # every panel shares the z-score scale (+/- YL): labels on the left only
                ax.set_yticks(Y_TICKS)
                ax.set_yticklabels([f"{v:g}".replace("-", "−") for v in Y_TICKS],
                                   fontsize=5, color=INK2)
                ax.tick_params(axis="y", length=0, pad=1.5)
        fig.text((left - 0.24) / W, 1 - (y0 + ph / 2) / H, names[bt], ha="right",
                 va="center", fontsize=8.5, color=INK, multialignment="center")
    fig.text((left + (W - left - right) / 2) / W, 1 - 0.1 / H, TYPES_TITLE, fontsize=10,
             color=INK, ha="center", va="top")
    hs = [obs_handle,
          (Patch(color=sde_color, alpha=BAND_ALPHA, lw=0),
           Line2D([], [], color=sde_color, lw=1.6))]
    fig.legend(hs, ["Observed", "SDE prediction"],   # the band is not keyed
               handler_map={tuple: HandlerTuple(ndivide=1)}, loc="lower center",
               bbox_to_anchor=((left + (W - left - right) / 2) / W, 0.005), ncol=2,
               fontsize=6.8, handlelength=1.8, columnspacing=2.0)
    for ext in (".svg", ".png"):
        fig.savefig(HERE / f"{stem}{ext}", dpi=200,
                    metadata={"Date": None} if ext == ".svg" else None)
    plt.close(fig)


def main() -> None:
    """Check, then draw the figure."""
    d = load()
    check(d)                                    # every check runs before any figure is written
    dg = glia_view(d)
    check_type_values(dg, TYPES_GLIA)
    build_types(dg, TYPES_GLIA, TYPE_MEMBERS_GLIA, "pfc_trend_genes_heldout_types_glia_band",
                TYPES_GLIA_SDE_COLOR, names=TYPE_NAMES_TWO_LINE)


if __name__ == "__main__":
    main()
