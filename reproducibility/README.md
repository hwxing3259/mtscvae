# Reproducing the paper's fits

From config files in [`mtvae/configs/`](../mtvae/configs) run:

```bash
# e.g. PFC data 
export MTVAE_DATA=~/work/figshare. # or where the datasets live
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

The paper's PFC models rerun Stage B (3,000 iterations; SDE initialised from the seed) from the
Stage A (`stage_a.pt`, `stage_a_latents.npz`) of the fits above, `models/pfc_full/s<seed>` or
`models/pfc_8k/s<seed>`, with one of two within-stage draws of training nuclei:
- uniform: every nucleus equally likely;
- lineage-balanced: each lineage at its pooled training frequency in that modality, renormalised
  over the lineages present at the stage, drawn with replacement. RNA lineages come from the cell
  types; an ATAC nucleus takes the majority lineage of its 30 nearest training RNA nuclei in the
  Stage-A latent space ([`mtvae/pfc.py`](../mtvae/pfc.py), [`fit_pfc.py`](fit_pfc.py)).

| run list | training set | sampling |
|---|---|---|
| [`pfc_full_lineage_balanced.yaml`](pfc_full_lineage_balanced.yaml) | full atlas | lineage-balanced (tutorial: seed 44) |
| [`pfc_full_uniform.yaml`](pfc_full_uniform.yaml) | full atlas | uniform |
| [`pfc_8k_lineage_balanced.yaml`](pfc_8k_lineage_balanced.yaml) | 8,000 nuclei per modality | lineage-balanced (benchmark) |

The uniform benchmark results are the one-run fits of [`pfc_8k.yaml`](pfc_8k.yaml) and
[`pfc_full.yaml`](pfc_full.yaml). Both sizes are scored on the same 8,000 nuclei per modality.

```bash
export MTVAE_MODELS=~/work/runs   # the tutorial loads $MTVAE_MODELS/pfc_full_lineage_balanced/s44
python reproducibility/run_all.py reproducibility/pfc_full_lineage_balanced.yaml --out $MTVAE_MODELS --only 44
```

Omit `--only 44` for seeds 22, 44 and 88. Each fit folder holds `model.pt`, `latents/` and
`run_record.json`. These fits were trained with PyTorch 2.8.0 (CUDA 12.8) on an NVIDIA RTX PRO 4500.
