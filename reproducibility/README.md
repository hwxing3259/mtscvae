# Reproducing the paper’s fits

## PFC training

For each seed (22, 44 and 88), we trained the full-atlas PFC models with two Stage-B sampling schemes. Both started from the same Stage-A encoder, decoders and stored latent means. We initialized the SDE from the fit seed and jointly trained it with the encoder and both decoders for 3,000 iterations. Only nuclei from training donors entered the draws.

| Training set | Stage-B sampling | Use | Run list |
| --- | --- | --- | --- |
| Full PFC atlas | Lineage-balanced | Biological analyses and seed-44 tutorial | [pfc_full_lineage_balanced.yaml](pfc_full_lineage_balanced.yaml) |
| Full PFC atlas | Uniform | Biological analyses | [pfc_full_uniform.yaml](pfc_full_uniform.yaml) |
| 8,000 nuclei per modality | Lineage-balanced | Matched-size benchmark | [pfc_8k_lineage_balanced.yaml](pfc_8k_lineage_balanced.yaml) |
| 8,000 nuclei per modality | Uniform | Matched-size benchmark | [pfc_8k_uniform.yaml](pfc_8k_uniform.yaml) |

Uniform sampling draws nuclei with equal probability within each stage and modality. Lineage-balanced sampling gives each lineage its pooled training frequency for that modality, renormalized over the lineages present at the stage. Cells are drawn with replacement under those weights. We assigned RNA lineages from cell types, including CGE progenitors, LAMP5 and PV-SCUBE3. Each training ATAC nucleus took the majority lineage among its 30 nearest training RNA nuclei in that seed’s Stage-A latent space. The lineage-balanced 8k run used the same fixed row selection for the data and the RNA annotations. [Stage-B training script](fit_pfc.py)

For the matched-8k uniform benchmark, we trained Stage A followed by Stage B in a single run. Both sampling schemes were evaluated on the same 8,000 RNA and 8,000 ATAC training nuclei. The uniform results in the seven-metric dot plot and the five-bar PFC figure use the three saved `pfc_8k/s<seed>` fits. [Uniform benchmark configuration](../mtvae/configs/pfc_8k.yaml)

Unpack `data.zip` and `models.zip` into the same directory. The full-atlas models and the 8k lineage-balanced model read the seed-matched Stage-A checkpoint and latent means from `models/pfc_full/s<seed>/` or `models/pfc_8k/s<seed>/`. Run from the repository root with the package installed. [Figshare inputs](https://doi.org/10.6084/m9.figshare.34971253)

```bash
export MTVAE_DATA=/path/to/unpacked/figshare
export MTVAE_MODELS="$PWD/runs"
python reproducibility/run_all.py reproducibility/pfc_full_lineage_balanced.yaml --out "$MTVAE_MODELS" --only 44
python reproducibility/run_all.py reproducibility/pfc_full_uniform.yaml --out "$MTVAE_MODELS" --only 44
```

Omit `--only 44` to run all three seeds. Each fit writes `model.pt`, `latents/z_coadapt_{rna,atac}.npy` and `run_record.json` to its own folder. The tutorial loads `$MTVAE_MODELS/pfc_full_lineage_balanced/s44`. [PFC tutorial](../tutorials/pfc_seed44.ipynb)

Use `--dry-run` to inspect the commands. The runner compares final tensors and latents when a reference fit is present under `$MTVAE_DATA/models/`. To check two fit folders directly, run `python reproducibility/compare.py <fit_folder> <reference_folder>`. We trained the Stage-B models that start from saved checkpoints with PyTorch 2.8.0 and CUDA 12.8 on an NVIDIA RTX PRO 4500.

## Four-dataset benchmark

The HC, HO, DR and MN benchmark uses seeds 0, 1 and 2. Run all twelve fits with `python reproducibility/run_all.py reproducibility/fourds.yaml --out "$MTVAE_MODELS"`. [Four-dataset run list](fourds.yaml)
