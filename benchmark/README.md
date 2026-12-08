# Benchmark

This folder holds the scorer of the paper's seven benchmark metrics and the two notebooks that
reproduce the original uniform Figshare figures from pre-computed numbers. The embeddings, the scores and the figure data
are in the [Figshare](https://doi.org/10.6084/m9.figshare.34971253) 

**Example: scoring HC embeddings.** The folder names are an example; any location works.
Put this repository, our figshare item and scMultiNODE's processed data
(doi:10.6084/m9.figshare.27420657.v2, one file, `data.zip`) side by side:

```
~/work/
├── mtscvae/                    this repository; run score.py from here
├── figshare/                   our figshare item: benchmark.zip and data.zip, unzipped here
└── scmultinode/                scMultiNODE's data.zip, unzipped here 
    └── data/
        ├── human_prefrontal_cortex_multiomic/reduce_processed/    HC
        │   ├── all-RNA-cell_meta.csv     all-RNA-data-hvg.csv
        │   └── all-ATAC-cell_meta.csv    all-ATAC-data-hvg.csv
        ├── human_organoid_Fleck2022/reduce_processed/             HO
        ├── drosophila_embryonic/reduce_processed/                 DR
        └── Yuan2022_MouseNeocortex/reduce_processed/              MN
```

```bash
export MTVAE_DATA=~/work/figshare
export SNR_DATA_ROOT=~/work/scmultinode           # the folder that holds data/; HC, HO, DR, MN only
python benchmark/score.py $MTVAE_DATA/benchmark/embeddings/HC/Ours_s0.npz       # benchmarking the seed 0 fit
```

The uniform benchmark bars use the Figshare fits in `models/pfc_8k/` and `models/pfc_full/` for seeds 22, 44 and 88. The [matched-8k uniform run list](../reproducibility/pfc_8k_uniform.yaml) trains all three seeds. The full-atlas benchmark uses the [full PFC configuration](../mtvae/configs/pfc.yaml).

The lineage-balanced benchmark uses the Stage-A checkpoint for each training size and seed. Both sizes are scored on the same 8,000 nuclei per modality. The PFC training guide also lists the full-atlas uniform fit used for the biological analyses. [PFC training guide](../reproducibility/README.md)
