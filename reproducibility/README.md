# Reproducing the paper’s fits

Unpack `data.zip` and `models.zip` from the Figshare release into the same directory and set `MTVAE_DATA` to that directory. Run the commands from the repository root with the package installed. [Figshare data and Stage-A snapshots](https://doi.org/10.6084/m9.figshare.34971253)

## PFC models

The full-atlas biological analyses compare two Stage-B fits from the same saved Stage-A encoder, decoders and posterior means. Both co-adapt the encoder and both decoders, train on both modalities and initialize a new SDE directly from the fit seed. The whole-donor mask restricts every draw. All PFC run lists use seeds 22, 44 and 88.

| Training set and use | Within-stage draws | Run list |
| --- | --- | --- |
| Full atlas, lineage-balanced biological results and tutorial | Lineage-balanced Stage-B refit | [pfc_full_lineage_balanced.yaml](pfc_full_lineage_balanced.yaml) |
| Full atlas, uniform biological comparison | Uniform Stage-B refit | [pfc_full_uniform.yaml](pfc_full_uniform.yaml) |
| Matched 8k per modality, lineage-balanced benchmark | Lineage-balanced Stage-B refit | [pfc_8k_lineage_balanced.yaml](pfc_8k_lineage_balanced.yaml) |
| Matched 8k and full atlas, uniform benchmark | Original one-run Stage A and Stage B | [pfc_8k.yaml](pfc_8k.yaml) · [pfc_full.yaml](pfc_full.yaml) |

The two refits share [fit_pfc.py](fit_pfc.py). Uniform sampling uses the original within-stage draw. Lineage balancing gives each stage the modality’s pooled training-set lineage proportions, renormalized over lineages present at that stage. All losses draw with replacement under those weights. The RNA labels include CGE progenitors, LAMP5 and PV-SCUBE3. Each training ATAC nucleus takes the majority lineage of its 30 nearest training RNA nuclei in the matching seed’s Stage-A latent. On the 8k tier the fixed row order is applied to both the data and the RNA annotation.

```bash
export MTVAE_DATA=/path/to/unpacked/figshare
export MTVAE_MODELS="$PWD/runs"
python reproducibility/run_all.py reproducibility/pfc_full_lineage_balanced.yaml --out "$MTVAE_MODELS" --only 44
python reproducibility/run_all.py reproducibility/pfc_full_uniform.yaml --out "$MTVAE_MODELS" --only 44
```

Omit `--only 44` to run all three seeds or use the 8k lineage-balanced list for the benchmark. Each refit writes `model.pt`, `latents/z_coadapt_{rna,atac}.npy` and `run_record.json` under the sampling-specific folder in the run list. The shared Stage-A inputs live in Figshare’s original `models/pfc_full/s<seed>/` and `models/pfc_8k/s<seed>/`. Use a new output folder for each fit. The [tutorial](../tutorials/pfc_seed44.ipynb) loads `$MTVAE_MODELS/pfc_full_lineage_balanced/s44`.

For a single fit on a specified device:

```bash
python reproducibility/fit_pfc.py --tier full --sampling lineage-balanced --seed 44 \
    --device cuda --out "$MTVAE_MODELS/pfc_full_lineage_balanced/s44"
```

Use `--dry-run` on the run-list command to see the planned fits. The runner compares final tensors and latents when a sampling-specific reference fit is installed under `$MTVAE_DATA/models/`. With the original Figshare download, it saves the new fits and reports that the reference is absent. To compare two fit folders directly, run `python reproducibility/compare.py <refit_folder> <reference_folder>`. The new Stage-B fits were trained with PyTorch 2.8.0 and CUDA 12.8 on an NVIDIA RTX PRO 4500. Hardware and software can affect numerical reproduction.

## Original one-run models

The original full-atlas and 8k PFC benchmark fits and the four-dataset models keep their existing configs, command line and model folders. For example:

```bash
python -m mtvae.fit --config mtvae/configs/pfc.yaml --seed 44 --data-root "$MTVAE_DATA" --arm pfc_full/s44 --out-root runs
python -m mtvae.fit --config mtvae/configs/fourds.yaml --seed 0 --dataset HC --data-root "$MTVAE_DATA" --arm fourds/HC/s0 --out-root runs
```

These commands train both stages and also save `stage_a.pt` and `stage_a_latents.npz`. The full-atlas uniform benchmark uses the original one-run initialization. The full-atlas uniform biological comparison above starts Stage B by reseeding immediately before constructing the SDE.
