"""RNA-ATAC centroid cosine per cell type, written as LaTeX tables from this folder's CSVs.

Reads ``table1.csv``, ``table1_per_seed.csv`` and ``type_map.csv``. Every number written is
recomputed from the per-seed rows and the cluster map; any mismatch stops the script. Writes
LaTeX bodies without captions:

* ``table1.tex``  types as columns grouped by class, in two blocks: nRNA, nATAC and cosine (+- sd)
* ``table2.tex``  per type, the RNA and ATAC clusters it aggregates and its nuclei

Run from any directory (numpy, pandas): ``python make_table1.py``.
"""
from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
log = logging.getLogger("make_table1")

ORDER = ["PN_dev", "MGE_dev", "CGE_dev", "L2-3", "L4", "L5-6", "SST", "PV", "PV_SCUBE3",
         "LAMP5", "VIP", "ID2", "OPC", "Oligo", "Astro", "Micro"]
TEX_NAME = {"PN_dev": r"PN\_dev", "MGE_dev": r"MGE\_dev", "CGE_dev": r"CGE\_dev",
            "PV_SCUBE3": "PV-SCUBE3"}
N_STARRED = 3
SEEDS = (22, 44, 88)
#: Column of ``type_map.csv`` used by the tables: the CGE label set with the ATAC clusters
#: grouped by Herring et al.'s trajectory membership (their Table S2C).
TYPE_COL = "type_herring"
#: Layout of table1.tex: two blocks of columns, each a tuple of (header, class in the CSV,
#: types). The interneurons get their own block (MGE, then CGE; LAMP5-NOS1 is MGE-derived in
#: Herring et al.'s Table S2C).
BLOCKS = (
    (("progenitor", "progenitor", ["PN_dev", "MGE_dev", "CGE_dev"]),
     ("excitatory neuron", "excitatory", ["L2-3", "L4", "L5-6"]),
     ("glia", "glia", ["OPC", "Oligo", "Astro", "Micro"])),
    (("interneuron (MGE)", "interneuron", ["SST", "PV", "PV_SCUBE3", "LAMP5"]),
     ("interneuron (CGE)", "interneuron", ["VIP", "ID2"])),
)
#: ``table2.tex`` rows: class header and types, in the order of ``table1.tex``.
T2_CLASSES = (("progenitor", ["PN_dev", "MGE_dev", "CGE_dev"]),
              ("excitatory neuron", ["L2-3", "L4", "L5-6"]),
              ("interneuron (MGE)", ["SST", "PV", "PV_SCUBE3", "LAMP5"]),
              ("interneuron (CGE)", ["VIP", "ID2"]),
              ("glia", ["OPC", "Oligo", "Astro", "Micro"]))
#: ``table2.tex`` lists a type's clusters when it has at most this many; otherwise it gives
#: their number and a description.
T2_MAX_LISTED = 2
#: (modality, type) -> (description, cluster prefixes). Used when the clusters are not listed;
#: every cluster of the type must start with one of the prefixes, so the description is checked.
T2_DESC = {
    ("atac", "L2-3"): ("L2, L3 and L2/3", ("L2/3_", "L2_", "L3_")),
    ("atac", "L4"): ("L4 RORB", ("L4_RORB",)),
    ("atac", "L5-6"): ("L5/6", ("L5/6_",)),
    ("atac", "SST"): ("SST (and PV SST)", ("SST_", "PV_SST")),
    ("atac", "PV"): ("PV", ("PV_",)),
    ("atac", "VIP"): ("VIP", ("VIP",)),
    # LAMP5_LCP2 and LAMP5_NMBR are CGE-derived LAMP5 cells of Herring et al.'s ID2 trajectory
    # (Table S2C), not the MGE-derived LAMP5-NOS1 type.
    ("atac", "ID2"): ("ID2, CCK and CGE-derived LAMP5 (LCP2, NMBR)",
                      ("ID2_", "CCK_", "LAMP5_LCP2", "LAMP5_NMBR")),
    ("atac", "Oligo"): ("Oligo", ("Oligo",)),
    ("atac", "Astro"): ("Astro", ("Astro",)),
}


def name(t: str) -> str:
    """LaTeX label of a type."""
    return TEX_NAME.get(t, t)


def check(table: pd.DataFrame, per_seed: pd.DataFrame, tmap: pd.DataFrame) -> None:
    """Recompute the cosine table from the per-seed rows and the cluster map; raise on any mismatch.

    Parameters
    ----------
    table : pandas.DataFrame
        ``table1.csv``.
    per_seed : pandas.DataFrame
        ``table1_per_seed.csv``.
    tmap : pandas.DataFrame
        ``type_map.csv``.
    """
    if list(table["cell_type"]) != ORDER:
        raise RuntimeError(f"type order changed: {list(table['cell_type'])}")
    if sorted(per_seed["seed"].unique()) != list(SEEDS):
        raise RuntimeError("expected seeds 22, 44, 88")
    g = per_seed.groupby("cell_type")["centered"]
    for col, ref in (("cosine_mean", g.mean()), ("cosine_sd", g.std(ddof=1)),
                     ("cosine_min", g.min()), ("cosine_max", g.max())):
        if not np.allclose(table[col].values, ref.reindex(ORDER).values, rtol=0, atol=1e-12):
            raise RuntimeError(f"{col} does not follow from the per-seed rows")
    low = set(table.nsmallest(N_STARRED, "cosine_mean")["cell_type"])
    if low != set(table.loc[table["starred"], "cell_type"]):
        raise RuntimeError("starred types are not the three lowest means")
    for mod in ("rna", "atac"):
        n = tmap[tmap["modality"] == mod].groupby(TYPE_COL)["n"].sum()
        if not (table[f"n_{mod}"].values == n.reindex(ORDER).values).all():
            raise RuntimeError(f"n_{mod} does not match the cluster map")


def signed(v: float) -> str:
    """A value at two decimals with a typeset minus sign; no -0."""
    s = f"{round(v, 2) + 0.0:.2f}"
    return f"$-${s[1:]}" if s.startswith("-") else s


def table1_tex(table: pd.DataFrame) -> str:
    """One column per type, grouped by class, in the two blocks of ``BLOCKS``.

    Parameters
    ----------
    table : pandas.DataFrame

    Returns
    -------
    str

    Raises
    ------
    RuntimeError
        If the blocks do not cover every type once, or a header's class disagrees with the CSV.
    """
    t = table.set_index("cell_type")
    placed = [x for block in BLOCKS for _, _, types in block for x in types]
    if sorted(placed) != sorted(ORDER):
        raise RuntimeError("BLOCKS must place every type exactly once")
    for block in BLOCKS:
        for _, cls, types in block:
            if (t.loc[types, "cell_class"] != cls).any():
                raise RuntimeError(f"a type under '{cls}' has another class in table1.csv")
    width = max(sum(len(types) for _, _, types in block) for block in BLOCKS)
    lines = [r"\begin{tabular}{l" + "r" * width + "}", r"\toprule"]
    for b, block in enumerate(BLOCKS):
        if b:
            lines.append(r"\midrule")
        types = [x for _, _, ts in block for x in ts]
        sub = t.loc[types]
        head = " & ".join(rf"\multicolumn{{{len(ts)}}}{{c}}{{{lab}}}" for lab, _, ts in block)
        rules, start = [], 2
        for _, _, ts in block:
            rules.append(rf"\cmidrule(lr){{{start}-{start + len(ts) - 1}}}")
            start += len(ts)
        lines += [f" & {head} \\\\", " ".join(rules),
                  " & " + " & ".join(name(x) for x in types) + r" \\", r"\midrule",
                  r"$n_\mathrm{RNA}$ & " + " & ".join(f"{v:,}" for v in sub["n_rna"]) + r" \\",
                  r"$n_\mathrm{ATAC}$ & " + " & ".join(f"{v:,}" for v in sub["n_atac"]) + r" \\",
                  r"cosine & " + " & ".join(signed(v) for v in sub["cosine_mean"]) + r" \\",
                  r"similarity & " + " & ".join(f"($\\pm${v:.2f})" for v in sub["cosine_sd"])
                  + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def clusters_cell(tmap: pd.DataFrame, mod: str, t: str) -> str:
    """Table 2 cell: the clusters of type ``t`` in modality ``mod``, listed or counted.

    Parameters
    ----------
    tmap : pandas.DataFrame
        ``type_map.csv``.
    mod : {"rna", "atac"}
    t : str
        A type of the CGE label set.

    Returns
    -------
    str

    Raises
    ------
    RuntimeError
        If the type has no cluster, or more than ``T2_MAX_LISTED`` and no checked description.
    """
    cl = sorted(tmap.loc[(tmap["modality"] == mod) & (tmap[TYPE_COL] == t), "cluster"])
    if not cl:
        raise RuntimeError(f"{t} has no {mod} cluster")
    if len(cl) <= T2_MAX_LISTED:
        return ", ".join(c.replace("_", " ") for c in cl)
    if (mod, t) not in T2_DESC:
        raise RuntimeError(f"{mod} {t}: {len(cl)} clusters and no description in T2_DESC")
    desc, prefixes = T2_DESC[(mod, t)]
    bad = [c for c in cl if not c.startswith(prefixes)]
    if bad:
        raise RuntimeError(f"{mod} {t}: clusters {bad} do not match the description '{desc}'")
    return f"{len(cl)} {desc} labels"


def table2_tex(tmap: pd.DataFrame) -> str:
    """Table of the 16 cell types: class, type, clusters per modality, nuclei.

    Parameters
    ----------
    tmap : pandas.DataFrame
        ``type_map.csv``.

    Returns
    -------
    str

    Raises
    ------
    RuntimeError
        If the rows do not cover every type once.
    """
    if sorted(x for _, ts in T2_CLASSES for x in ts) != sorted(ORDER):
        raise RuntimeError("T2_CLASSES must place every type exactly once")
    n = tmap.groupby(["modality", TYPE_COL])["n"].sum()
    lines = [r"\begin{tabular}{llllrr}", r"\toprule",
             r"class & type & RNA label(s) & ATAC label(s) & $n_\mathrm{RNA}$ & "
             r"$n_\mathrm{ATAC}$ \\", r"\midrule"]
    for k, (cls, types) in enumerate(T2_CLASSES):
        if k:
            lines.append(r"\addlinespace")
        for j, t in enumerate(types):
            lines.append(f"{cls if j == 0 else ''} & {name(t)} & {clusters_cell(tmap, 'rna', t)} "
                         f"& {clusters_cell(tmap, 'atac', t)} & {n[('rna', t)]:,} & "
                         f"{n[('atac', t)]:,} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def excluded(tmap: pd.DataFrame) -> str:
    """One line per modality: the clusters left out as Other, their nuclei and share.

    Parameters
    ----------
    tmap : pandas.DataFrame
        ``type_map.csv``.

    Returns
    -------
    str
    """
    out = []
    for mod in ("rna", "atac"):
        m = tmap[tmap["modality"] == mod]
        o = m[m[TYPE_COL] == "Other"]
        out.append(f"{mod}: {', '.join(o['cluster'])} ({o['n'].sum():,} of {m['n'].sum():,}, "
                   f"{100 * o['n'].sum() / m['n'].sum():.1f} %)")
    return "; ".join(out)


def main() -> None:
    """Check the CSVs, then write the two LaTeX bodies."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    table = pd.read_csv(HERE / "table1.csv")
    per_seed = pd.read_csv(HERE / "table1_per_seed.csv")
    tmap = pd.read_csv(HERE / "type_map.csv")
    check(table, per_seed, tmap)
    (HERE / "table1.tex").write_text(table1_tex(table))
    (HERE / "table2.tex").write_text(table2_tex(tmap))
    log.info("starred (three lowest means): %s",
             ", ".join(table.loc[table["starred"], "cell_type"]))
    log.info("Table 2, left out as Other: %s", excluded(tmap))
    log.info("wrote table1.tex, table2.tex")


if __name__ == "__main__":
    main()
