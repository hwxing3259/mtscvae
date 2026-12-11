# Reproducing the paper's fits

From config files in [`mtvae/configs/`](../mtvae/configs) run:

```bash
# e.g. PFC data 
export MTVAE_DATA=~/work/figshare  # or where the datasets live
python -m mtvae.fit --config mtvae/configs/pfc.yaml --seed 44 --data-root $MTVAE_DATA --arm pfc_full/s44 --out-root ~/work/runs
# or HC data
python -m mtvae.fit --config mtvae/configs/fourds.yaml --seed 0 --dataset HC --data-root $MTVAE_DATA --arm fourds/HC/s0 --out-root ~/work/runs
```

The command trains Stage A and Stage B in one run and writes one fit folder.
That folder has the same layout as the pretrained models in the figshare item
(`models/<folder>`):
- `model.pt`, `latents/`;
- `stage_a.pt`, `stage_a_latents.npz`;
- `run_record.json`.

## PFC: uniform and lineage-balanced Stage B

The paper's PFC models rerun Stage B (3,000 iterations) from the Stage A of the PFC fits above,
drawing the training nuclei of each stage uniformly or lineage-balanced (each lineage at its pooled
training frequency; [`mtvae/pfc.py`](../mtvae/pfc.py)):

| run list | training set | sampling |
|---|---|---|
| [`pfc_full_lineage_balanced.yaml`](pfc_full_lineage_balanced.yaml) | full atlas | lineage-balanced (tutorial: seed 44) |
| [`pfc_full_uniform.yaml`](pfc_full_uniform.yaml) | full atlas | uniform |
| [`pfc_8k_lineage_balanced.yaml`](pfc_8k_lineage_balanced.yaml) | 8,000 nuclei per modality | lineage-balanced (benchmark) |

The Stage A of seed 44 is in the figshare item (`models/pfc_full_uniform/s44`); the others are in
`models/pfc_full/s<seed>` and `models/pfc_8k/s<seed>` of its
[version 1](https://doi.org/10.6084/m9.figshare.34971253.v1). The uniform benchmark results are the
one-run fits of [`pfc_8k.yaml`](pfc_8k.yaml) and [`pfc_full.yaml`](pfc_full.yaml).

```bash
export MTVAE_MODELS=~/work/runs   # the tutorial loads $MTVAE_MODELS/pfc_full_lineage_balanced/s44
python reproducibility/run_all.py reproducibility/pfc_full_lineage_balanced.yaml --out $MTVAE_MODELS --only 44
```

Omit `--only 44` for seeds 22, 44 and 88. These fits were trained with PyTorch 2.8.0 (CUDA 12.8)
on an NVIDIA RTX PRO 4500.