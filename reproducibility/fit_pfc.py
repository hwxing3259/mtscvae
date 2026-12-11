"""Train the paper's PFC Stage B from a seed-matched Figshare Stage-A checkpoint."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mtvae import build_dataset, data_root, load_config
from mtvae.nn.sde import SDESampler
from mtvae.pfc import lineage_weights
from mtvae.stage_b.encoder import verify_reproduces_stage_a
from mtvae.stage_b.merged_loader import load_stage_a_encoder_merged
from mtvae.stage_b.trainer import train_sde_coadapt


def stage_a_dir(root: Path, tier: str, seed: int) -> Path:
    """Folder of the Stage A of one tier and seed.

    ``models/pfc_full_uniform/s<seed>``, else ``models/pfc_<tier>/s<seed>`` (version 1 of the
    Figshare item).

    Parameters
    ----------
    root : Path
        Unpacked Figshare root.
    tier : {"full", "8k"}
    seed : int

    Returns
    -------
    Path
    """
    folders = [root / "models" / f"pfc_{tier}" / f"s{seed}"]
    if tier == "full":
        folders.insert(0, root / "models" / "pfc_full_uniform" / f"s{seed}")
    for folder in folders:
        if (folder / "stage_a.pt").is_file():
            return folder
    raise FileNotFoundError(f"no Stage A in {' or '.join(map(str, folders))}")


def fit(root: Path, out: Path, tier: str, sampling: str, seed: int, device: str) -> None:
    """Train and save one PFC fit in the layout consumed by mtvae.load_model.

    Parameters
    ----------
    root : Path
        Unpacked Figshare root with data/pfc and the Stage A (see :func:`stage_a_dir`).
    out : Path
        New destination directory for the completed model.
    tier : {"full", "8k"}
        Training set and corresponding Stage-A snapshot.
    sampling : {"uniform", "lineage-balanced"}
        Within-stage sampling scheme for every Stage-B loss.
    seed : int
        Stage-A checkpoint seed and Stage-B initialization seed.
    device : str
        PyTorch device for training.
    """
    if out.exists():
        raise FileExistsError(f"Fit destination already exists: {out}")
    base = stage_a_dir(root, tier, seed)
    config_name = "pfc" if tier == "full" else "pfc_8k"
    cfg = load_config(REPO / "mtvae" / "configs" / f"{config_name}.yaml")
    encoder, decoders, meta = load_stage_a_encoder_merged(base / "stage_a.pt", device=device)
    if meta["seed"] != seed or meta["arm"] != f"pfc_{tier}/s{seed}":
        raise ValueError(f"Stage-A checkpoint does not match the requested tier and seed: {base}")
    with np.load(base / "stage_a_latents.npz") as archive:
        latents = {m: archive[m].astype(np.float32, copy=False) for m in ("rna", "atac")}

    data = build_dataset("pfc", root, data=cfg.data, arch=cfg.arch)
    encoder.eval()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(0)
    gates = {}
    for m in data.modalities:
        z = latents[m.name]
        if z.shape != (m.n_cells, meta["latent_dim"]):
            raise ValueError(f"{m.name}: Stage-A latents and data have different dimensions")
        rows = np.sort(rng.choice(m.n_cells, min(4096, m.n_cells), replace=False))
        ok, gates[m.name] = verify_reproduces_stage_a(
            encoder, m.x[rows], z[rows], m.name, device=device, n=len(rows), atol=1e-3)
        if not ok:
            raise ValueError(f"{m.name}: Stage-A checkpoint and latents disagree: {gates[m.name]}")

    weights = None
    if sampling == "lineage-balanced":
        pfc = root / "data" / "pfc"
        rna_meta = pd.read_csv(pfc / "rna_metadata.csv")
        if tier == "8k":
            with np.load(pfc / "bench_tiers.npz") as tiers:
                rna_meta = rna_meta.iloc[tiers["perm_rna"][:data["rna"].n_cells]]
        weights = lineage_weights(data, latents, rna_meta)

    # Initialize the SDE directly from the fit seed.
    torch.manual_seed(seed)
    sde = SDESampler(latent_dim=meta["latent_dim"], **cfg.sde_geometry).to(device)
    hp = dict(cfg.dynamics, seed=seed, device=device)
    history = train_sde_coadapt(
        sde, decoders, encoder, {m: torch.as_tensor(z) for m, z in latents.items()},
        {m.name: torch.as_tensor(m.x) for m in data.modalities},
        {m.name: m.stage for m in data.modalities},
        {m.name: m.train if m.train is not None else np.ones(m.n_cells, bool)
         for m in data.modalities}, np.asarray(data.stage_times, np.float32),
        draw_weights_by_mod=weights, **hp)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".pfc-fit-") as tmp:
        stage = Path(tmp) / "fit"
        (stage / "latents").mkdir(parents=True)
        encoder.eval()
        for m in data.modalities:
            z = encoder.encode_all(m.x, m.name, device=device)
            np.save(stage / "latents" / f"z_coadapt_{m.name}.npy", z)
        arm = f"pfc_{tier}_{sampling.replace('-', '_')}/s{seed}"
        torch.save({
            "encoder_state_dict": encoder.state_dict(), "sde_state_dict": sde.state_dict(),
            **{f"decoder_{m}_state_dict": dec.state_dict() for m, dec in decoders.items()},
            "stage_a_config": meta["config"], "trunks": meta["trunks"],
            "config": {**cfg.sde_geometry, "sde_dt": cfg.sde_geometry["dt_step"],
                       "latent_dim": meta["latent_dim"]},
            "stage_norm": np.asarray(data.stage_times, np.float32), "stages": list(data.stages),
            "dataset": data.name, "arm": arm, "seed": seed,
        }, stage / "model.pt")
        record = {"seed": seed, "sampling": sampling, "tier": tier, "arm": arm,
                  "stage_a_source": str(base.relative_to(root)), "stage_a_gate": gates,
                  "stage_b": hp, "geometry": cfg.sde_geometry, "history": history,
                  "torch": str(torch.__version__), "numpy": np.__version__,
                  "cudnn_deterministic": torch.backends.cudnn.deterministic}
        (stage / "run_record.json").write_text(json.dumps(record, indent=2))
        stage.rename(out)
    logging.info("Wrote %s", out)


def main() -> None:
    """Run the full-atlas or matched-8k PFC Stage-B recipe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampling", required=True, choices=("uniform", "lineage-balanced"))
    parser.add_argument("--tier", choices=("full", "8k"), default="full")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("MTVAE_DATA"))
    parser.add_argument("--out", type=Path, required=True, help="destination for this seed")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    fit(data_root(args.data_root), args.out, args.tier, args.sampling, args.seed, args.device)


if __name__ == "__main__":
    main()
