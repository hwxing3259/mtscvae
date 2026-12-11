"""Gene-trend table: how well predicted gene trends match held-out PFC libraries.

Predictors are the SDE, a matched GP and a linear regression on log age; the score is the median
per-gene Pearson r. Reads from this folder:
  rows.csv, gene_r.csv         SDE seeded from held-out root cells of both modalities, GP, linear
  atac_rows.csv, atac_gene_r.csv   SDE seeded from held-out chromatin only
  atac_lowroots_gene_r.csv, atac_lowroots_paths.csv   chromatin-only seeding below the path bar
  big_types_glia.csv           big types with the glial trajectories merged into one
  table_main_glia.csv          the precomputed table
The script checks the glia merge and the below-bar seeding, recomputes every number of the table
and refuses to write on a mismatch. Writes trend_table_main_glia.tex: a LaTeX body without
caption, four cell types (glia merged) by trend class; the best of SDE, GP and linear regression
is bold.
Needs numpy and pandas. Run: ``python make_trend_tables.py``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
log = logging.getLogger("make_trend_tables")

#: (class key, column header); "all" pools every class.
CLASSES = (("up", "rising"), ("trans_up", "transient up"), ("trans_down", "transient down"),
           ("down", "falling"), ("all", "all classes"))
#: The linear baseline is a least-squares regression on log age (``r_linear``); gene_r.csv also
#: carries the endpoint line (``r_line``).
PREDS = ("sde", "sde_atac", "gp_matched", "linear")
#: The matched GP (``gp_matched``, fitted to the labels the SDE uses) is printed "GP".
PRED_NAME = {"sde": "SDE", "gp_matched": "GP", "linear": "Linear regression"}
#: Printed layout: the first two columns are named, headers and labels are capitalised, and
#: the chromatin-only label takes two lines of one cell (a nested tabular). CLASSES keeps the
#: lowercase names, which key the CSVs.
CLASS_HEAD = {"rising": "Rising", "transient up": "Transient up",
              "transient down": "Transient down", "falling": "Falling",
              "all classes": "All classes"}
TEX_ATAC_LINES = ("SDE, ATAC-only", "initial cohorts")
#: The predictors compared for bold (chromatin-only seeding is a different input).
BOLD_AMONG = ("sde", "gp_matched", "linear")
#: Types of the table (glia merged) and their printed names.
TYPES_GLIA = ("excitatory neurons", "MGE interneurons", "CGE interneurons", "glia")
SHOW_GLIA = {"excitatory neurons": "Excitatory neuron", "MGE interneurons": "Interneuron (MGE)",
             "CGE interneurons": "Interneuron (CGE)", "glia": "Glia"}
#: The trajectories merged into its glia row.
GLIA_KEYS = ("Astro", "OPC", "ODC", "Micro")
TOL = 1e-12
#: Marks on a chromatin-only line.
MARKS = {"dagger": r"$^\dagger$", "ddagger": r"$^\ddagger$"}


def load() -> dict:
    """Read the CSVs next to this script."""
    d = {k: pd.read_csv(HERE / f"{k}.csv") for k in ("rows", "gene_r", "atac_rows", "atac_gene_r",
                                                    "table_main_glia", "big_types_glia",
                                                    "atac_lowroots_gene_r",
                                                    "atac_lowroots_paths")}
    return d


def class_of(trend: pd.Series) -> pd.Series:
    """Herring et al.'s trend (G1-G14) -> class key."""
    n = trend.str[1:].astype(int)
    return pd.Series(np.select([n <= 4, n <= 7, n <= 9], ["up", "trans_up", "trans_down"], "down"),
                     index=trend.index)


def sources(d: dict) -> dict:
    """Per predictor: its per-gene r table (key, trend, r) and the trajectories that have it.

    The chromatin-only source also holds the trajectories seeded below the path bar
    (``atac_lowroots_gene_r.csv``).
    """
    ok = set(d["rows"][d["rows"].status == "ok"].key)
    aok = set(d["atac_rows"][d["atac_rows"].status == "ok"].key)
    gr, agr = d["gene_r"], d["atac_gene_r"]
    atac = agr[["key", "trend", "r_sde"]]
    lo = d["atac_lowroots_gene_r"].rename(columns={"r_sde_atac": "r_sde"})
    atac = pd.concat([atac[~atac.key.isin(lo.key)], lo[["key", "trend", "r_sde"]]],
                     ignore_index=True)       # replaces the empty rows
    aok = aok | set(lo.key)
    return {"sde": (gr[["key", "trend", "r_sde"]], ok),
            "sde_atac": (atac, aok),
            "gp_matched": (gr[["key", "trend", "r_gp_matched"]], None),
            "linear": (gr[["key", "trend", "r_linear"]], None)}


def cell(tab: pd.DataFrame, keys: list, cls: str) -> tuple:
    """Genes, median and mean per-gene r of some trajectories in one class."""
    y = tab[tab.key.isin(keys)]
    if cls != "all":
        y = y[class_of(y.trend) == cls]
    v = y.iloc[:, 2].dropna()
    return len(y), float(np.median(v)), float(v.mean())


def same(want: float, got: float) -> bool:
    """Equal, or both missing."""
    return (np.isnan(want) and np.isnan(got)) or (not np.isnan(want) and not np.isnan(got)
                                                  and abs(want - got) <= TOL)


def glia_rows(d: dict) -> pd.DataFrame:
    """rows.csv with the four-type big types of big_types_glia.csv.

    Raises
    ------
    RuntimeError
        If big_types_glia.csv does not list rows.csv's trajectories in order, or differs from
        rows.csv's big_type other than by putting :data:`GLIA_KEYS` in "glia".
    """
    rows, g = d["rows"], d["big_types_glia"]
    if list(g.key) != list(rows.key):
        raise RuntimeError("big_types_glia.csv: not rows.csv's trajectories in order")
    have = rows.big_type.fillna("").astype(str)
    want = np.where(rows.key.isin(GLIA_KEYS), "glia", have)
    if list(g.big_type.fillna("").astype(str)) != list(want):
        raise RuntimeError("big_types_glia.csv differs from rows.csv beyond the glia merge")
    return rows.assign(big_type=g.big_type.values)


def check_main(d: dict, table: pd.DataFrame, rows: pd.DataFrame, types: tuple, name: str) -> None:
    """Recompute a main table (types x classes x predictors) from the per-gene r; refuse on a
    mismatch.

    Parameters
    ----------
    d : dict
        The package CSVs.
    table : pandas.DataFrame
        ``table_main_glia.csv``.
    rows : pandas.DataFrame
        rows.csv with the big types that table uses.
    types : tuple of str
        The table's types, in order.
    name : str
        The table's file name (for messages).

    Raises
    ------
    RuntimeError
        If the table has the wrong number of cells, other types, or a count, median or mean
        that differs from the recomputed one.
    """
    src, cls_name = sources(d), dict(CLASSES)
    want = len(types) * len(CLASSES) * len(PREDS)
    if len(table) != want:
        raise RuntimeError(f"{name}: {len(table)} rows, not {want}")
    if list(dict.fromkeys(table.big_type)) != list(types):
        raise RuntimeError(f"{name}: types {list(dict.fromkeys(table.big_type))}, not {types}")
    for r in table.itertuples():
        tab, have = src[r.predictor]
        keys = [k for k in rows[(rows.big_type == r.big_type) & (rows.status == "ok")].key
                if have is None or k in have]
        cls = {v: k for k, v in cls_name.items()}[r.trend_class]
        n, med, mean = cell(tab, keys, cls) if keys else (0, np.nan, np.nan)
        if n != r.n_genes or not same(r.median, med) or not same(r.mean, mean):
            raise RuntimeError(f"{name} {r.big_type} {r.trend_class} {r.predictor}: "
                               f"({n}, {med}, {mean}) differs from the table")


def check_lowroots(d: dict) -> None:
    """Refuse unless the below-bar chromatin seeding covers glial or excitatory trajectories
    only, none of which passes the bar, with gene_r.csv's genes.

    Raises
    ------
    RuntimeError
        If a trajectory of ``atac_lowroots_gene_r.csv`` is neither glial nor excitatory,
        already has a chromatin line (status or any r in ``atac_gene_r.csv``), lists other
        genes than
        ``gene_r.csv``, or its paths file disagrees with ``atac_rows.csv``'s root count.
    """
    lo, gr, a = d["atac_lowroots_gene_r"], d["gene_r"], d["atac_rows"].set_index("key")
    # glial and excitatory trajectories may be seeded below the path bar
    bt = d["big_types_glia"].set_index("key").big_type
    allowed = set(bt[bt.isin(("glia", "excitatory neurons"))].index)
    for k in dict.fromkeys(lo.key):
        if k not in allowed or a.status[k] == "ok":
            raise RuntimeError(f"atac_lowroots: {k} is not glial or excitatory, or already "
                               "passes the path bar")
        if list(lo[lo.key == k].gene) != list(gr[gr.key == k].gene):
            raise RuntimeError(f"atac_lowroots {k}: genes differ from gene_r.csv")
        if d["atac_gene_r"][d["atac_gene_r"].key == k].r_sde.notna().any():
            raise RuntimeError(f"atac_gene_r.csv has chromatin r for {k}")
        pr = d["atac_lowroots_paths"]
        if set(pr[pr.key == k].roots) != {int(a.heldout_roots[k])}:
            raise RuntimeError(f"atac_lowroots {k}: roots differ from atac_rows.csv")


def check(d: dict) -> None:
    """Check the below-bar seeding and the glia merge, then recompute every number of the
    table; refuse on any mismatch.

    Raises
    ------
    RuntimeError
        If :func:`check_lowroots` or :func:`glia_rows` refuses, or a gene count, a median or a
        mean differs from the table, or the table misses a cell.
    """
    check_lowroots(d)
    check_main(d, d["table_main_glia"], glia_rows(d), TYPES_GLIA, "table_main_glia.csv")
    log.info("checked: main (glia merged) %d cells", len(d["table_main_glia"]))


def num(v: float) -> str:
    """A median as printed."""
    s = f"{v:.2f}"
    return s.replace("-", "$-$")


def bold(s: str) -> str:
    """Bold in LaTeX."""
    return rf"\textbf{{{s}}}"


def cap(s: str) -> str:
    """The text with its first letter capitalised (a printed reason)."""
    return s[:1].upper() + s[1:]


def header(lead: tuple) -> str:
    """A table's header row: the named leading columns, then the class columns, capitalised.

    Parameters
    ----------
    lead : tuple of str
        Names of the columns before the classes.

    Returns
    -------
    str
        The header row.
    """
    cells = list(lead) + [CLASS_HEAD[c] for _k, c in CLASSES]
    return " & ".join(cells) + r" \\"


def block(tab: pd.DataFrame, chromatin_reason: str, mark: str) -> list:
    """Rows of one block (one row per predictor) as lists of cells.

    Parameters
    ----------
    tab : pandas.DataFrame
        The block's cells: one row per (trend_class, predictor) with n_genes and median.
    chromatin_reason : str
        Why the chromatin row is empty ("" when it has values).
    mark : str
        Mark on the chromatin row: "dagger" (its genes differ from the other rows'),
        "ddagger" (seeded below the path bar) or "".

    Returns
    -------
    list of list of str
        [label, cell per class] per row; [label, None, reason] for a chromatin row without
        values.
    """
    v = tab.set_index(["trend_class", "predictor"])
    names = [c for _k, c in CLASSES]
    out = []
    best = {c: max(v.loc[(c, p), "median"] for p in BOLD_AMONG) for c in names}
    for p in PREDS:
        sign = MARKS[mark] if p == "sde_atac" and mark else ""
        if p == "sde_atac":          # two lines in one cell
            label = (r"\begin{tabular}[c]{@{}l@{}}" + TEX_ATAC_LINES[0] + r"\\"
                     + TEX_ATAC_LINES[1] + sign + r"\end{tabular}")
        else:
            label = PRED_NAME[p] + sign
        if p == "sde_atac" and chromatin_reason:
            out.append([label, None, cap(chromatin_reason)])
            continue
        cells = []
        for c in names:
            m = v.loc[(c, p), "median"]
            s = num(m)
            cells.append(bold(s) if p in BOLD_AMONG and m == best[c] else s)
        out.append([label] + cells)
    return out


def chromatin_reason(d: dict, keys: list) -> str:
    """Why a set of trajectories has no chromatin-only SDE ("" when it has one)."""
    a = d["atac_rows"].set_index("key")
    st = [a.status[k] for k in keys]
    if "ok" in st:
        return ""
    if all(s == "no held-out root cells" for s in st):
        return "no ATAC starting nuclei"
    if all(s in ("no held-out root cells", "too few roots") for s in st):
        n = max(int(a.heldout_roots[k]) for k in keys)
        return f"too few ATAC starting nuclei ({n})"
    return "too few ATAC paths"


def write_main(d: dict, table: pd.DataFrame, rows: pd.DataFrame, types: tuple, show: dict,
               low_keys: frozenset) -> str:
    """A main table's LaTeX body.

    Parameters
    ----------
    d : dict
        The package CSVs.
    table : pandas.DataFrame
        The table (``table_main_glia.csv``).
    rows : pandas.DataFrame
        rows.csv with that table's big types.
    types : tuple of str
        Its types, in order.
    show : dict
        Printed name per type.
    low_keys : frozenset
        Trajectories whose chromatin line is the seeding below the path bar: a type with
        one of them prints its chromatin values, marked with a double dagger.

    Returns
    -------
    str
        The LaTeX body.
    """
    t = table
    tex = [r"\begin{tabular}{llrrrrr}", r"\toprule", header(("Cell type", "Method")),
           r"\midrule"]
    for i, bt in enumerate(types):
        x = t[t.big_type == bt]
        name = show[bt]
        keys = rows[(rows.big_type == bt) & (rows.status == "ok")].key.tolist()
        reason = chromatin_reason(d, keys)
        na = x[(x.predictor == "sde_atac") & (x.trend_class == "all classes")].n_genes.iloc[0]
        ns = x[(x.predictor == "sde") & (x.trend_class == "all classes")].n_genes.iloc[0]
        if set(keys) & low_keys:
            reason, mark = "", "ddagger"
        else:
            mark = "dagger" if not reason and na != ns else ""
        for j, (lab, *cells) in enumerate(block(x, reason, mark)):
            head = name if j == 0 else ""
            if cells[0] is None:
                span = f"\\multicolumn{{{len(CLASSES)}}}{{c}}{{{cells[1]}}}"
                tex.append(f"{head} & {lab} & {span} \\\\")
            else:
                tex.append(f"{head} & {lab} & " + " & ".join(cells) + r" \\")
        if i < len(types) - 1:
            tex.append(r"\midrule")
    tex += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(tex) + "\n"


def main() -> None:
    """Check, then write the LaTeX."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    d = load()
    check(d)
    rows_g = glia_rows(d)
    tex_glia = write_main(d, d["table_main_glia"], rows_g, TYPES_GLIA, SHOW_GLIA,
                          frozenset(d["atac_lowroots_gene_r"].key))
    (HERE / "trend_table_main_glia.tex").write_text(tex_glia)
    log.info("wrote trend_table_main_glia.tex")


if __name__ == "__main__":
    main()
