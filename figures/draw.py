"""Redraw the paper's figures and tables from the figure data in the Figshare item.

Each item is drawn in ``<out>/<item>/<version>`` from copies of its scripts (this folder) and CSV
files (``$MTVAE_DATA/figures``).
Example: ``python figures/draw.py --out ~/work/paper_figures``.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent

#: The script each item runs.
ITEMS: Dict[str, str] = {
    "benchmark_dotplot": "plot_benchmark_dotplot.py",
    "pfc_sde_trajectories": "plot_sde_traj.py",
    "pfc_heldout_gene_trends": "plot_trend_genes_heldout.py",
    "pfc_astrocyte_markers": "plot_astro_markers.py",
    "pfc_sampling_raw_umaps_5bar": "plot_sampling_raw_umap_5bar.py",
    "pfc_cell_type_cosine": "make_table1.py",
    "pfc_heldout_prediction_accuracy": "make_trend_tables.py",
}

log = logging.getLogger("draw")


def versions(item: str) -> List[str]:
    """Versions of one item.

    Parameters
    ----------
    item : str
        A key of :data:`ITEMS`.

    Returns
    -------
    list of str
        The item's sub-folders here, or ``[""]`` when it has a single version.
    """
    subs = sorted(p.name for p in (HERE / item).iterdir()
                  if p.is_dir() and p.name != "__pycache__")
    return subs or [""]


def draw(item: str, version: str, data_root: Path, out: Path) -> Optional[Path]:
    """Draw one version of one item.

    Parameters
    ----------
    item : str
        A key of :data:`ITEMS`.
    version : str
        ``lineage_balanced``, ``uniform`` or ``""``.
    data_root : pathlib.Path
        The unzipped Figshare item, holding ``figures/<item>/<version>/``.
    out : pathlib.Path
        Output root; the item is drawn in ``out/<item>/<version>``.

    Returns
    -------
    pathlib.Path or None
        The output folder, or None if the script failed.
    """
    csvs = data_root / "figures" / item / version
    if not csvs.is_dir():
        raise FileNotFoundError(f"{csvs} not found: is {data_root} the unzipped Figshare item?")
    dest = out / item / version
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted(csvs.glob("*.csv")) + sorted((HERE / item / version).glob("*.py")):
        shutil.copyfile(f, dest / f.name)
    argv = [sys.executable, ITEMS[item]]
    if item == "pfc_astrocyte_markers":
        argv += ["--out-dir", str(dest)]
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
    run = subprocess.run(argv, cwd=dest, env=env)
    return dest if run.returncode == 0 else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Draw every item, or those in ``--only``.

    Parameters
    ----------
    argv : sequence of str, optional

    Returns
    -------
    int
        0 if every script ran, 1 if one failed.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=os.environ.get("MTVAE_DATA"),
                    help="the unzipped Figshare item (default: $MTVAE_DATA)")
    ap.add_argument("--out", type=Path, required=True, help="output root")
    ap.add_argument("--only", nargs="*", choices=sorted(ITEMS), default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.data_root is None:
        raise SystemExit("pass --data-root or set MTVAE_DATA")
    root, out = a.data_root.expanduser().resolve(), a.out.expanduser().resolve()
    if out == root or root in out.parents:
        raise SystemExit("--out must be outside the Figshare folder")
    for item in a.only or ITEMS:
        for version in versions(item):
            name = f"{item}/{version}".rstrip("/")
            if draw(item, version, root, out) is None:
                log.error("%s: script failed", name)
                return 1
            log.info("%s: drawn", name)
    log.info("outputs in %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
