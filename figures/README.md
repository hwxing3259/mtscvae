# Figures

Scripts that reproduce the paper's figures and tables from the pre-computed results in the
[Figshare](https://doi.org/10.6084/m9.figshare.34971253) (`figures.zip`):

```bash
export MTVAE_DATA=~/work/figshare
python figures/draw.py --out ~/work/paper_figures
```

Each folder holds the scripts for the Figshare folder of the same name; `lineage_balanced/` and
`uniform/` are the two PFC Stage-B samplings. `draw.py` checks the outputs against
[`paper_md5.csv`](paper_md5.csv) (rendered with matplotlib 3.11.1).
