"""Cell-type labels and Stage-B sampling weights used in the PFC study."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from mtvae.data import Dataset


# RNA types used for the training labels, including the CGE interneuron groups.
_LINEAGE = {
    "PN_dev": "excitatory", "L2-3": "excitatory", "L4": "excitatory", "L5-6": "excitatory",
    "MGE_dev": "inhibitory", "PV": "inhibitory", "SST": "inhibitory", "VIP": "inhibitory",
    "ID2": "inhibitory", "CGE_dev": "inhibitory", "LAMP5": "inhibitory", "PV_SCUBE3": "inhibitory",
    "Astro": "astro", "OPC": "oligo", "Oligo": "oligo", "Micro": "micro", "Other": "other",
}


def cell_types(meta: pd.DataFrame, modality: str) -> np.ndarray:
    """Return the 16-type PFC annotation (plus Other) in metadata row order.

    Parameters
    ----------
    meta : pandas.DataFrame
        PFC metadata with the coarse type and the modality's cluster column.
    modality : {"rna", "atac"}
        Modality described by the metadata.

    Returns
    -------
    numpy.ndarray of str
        One type per nucleus.
    """
    labels = meta["coarse_type"].to_numpy(dtype=object, copy=True)
    cluster = meta[{"rna": "major_clust", "atac": "predicted_group"}[modality]].astype(str)
    labels[cluster == "CGE_dev"] = "CGE_dev"
    for prefix in ("LAMP5", "PV_SCUBE3"):
        labels[cluster.str.startswith(prefix)] = prefix
    return labels.astype(str)


def lineage_weights(data: Dataset, latents: dict[str, np.ndarray],
                    rna_meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute draw weights from the Stage-A latents and training nuclei.

    Parameters
    ----------
    data : Dataset
        PFC atlas or matched subset, in the same row order as the latents.
    latents : dict
        Stage-A RNA and ATAC posterior means for this seed and training tier.
    rna_meta : pandas.DataFrame
        RNA annotations in the same order as the RNA modality.

    Returns
    -------
    dict
        Per-cell weights by modality. Each stage targets that modality's
        pooled training lineage frequencies. Held-out cells have weight zero.
    """
    train = {m.name: np.flatnonzero(m.train) if m.train is not None else np.arange(m.n_cells)
             for m in data.modalities}
    rna_labels = np.array([_LINEAGE[t] for t in cell_types(rna_meta, "rna")])
    if len(rna_labels) != data["rna"].n_cells:
        raise ValueError("RNA annotation and dataset lengths differ")
    rna = rna_labels[train["rna"]]
    neighbors = NearestNeighbors(n_neighbors=30).fit(latents["rna"][train["rna"]])
    _, indices = neighbors.kneighbors(latents["atac"][train["atac"]])
    # A tie goes to the first lineage in alphabetical order, as in the paper fits.
    groups, codes = np.unique(rna, return_inverse=True)
    neighbors_by_group = codes[indices]
    votes = np.stack([(neighbors_by_group == i).sum(axis=1) for i in range(len(groups))], axis=1)
    atac = groups[votes.argmax(axis=1)]
    weights = {}
    for mod, labels in (("rna", rna), ("atac", atac)):
        rows = train[mod]
        stages = data[mod].stage[rows]
        w = np.zeros(data[mod].n_cells, dtype=np.float64)
        for group in np.unique(labels):
            member = labels == group
            mass = float(np.mean(member))
            for stage in np.unique(stages[member]):
                cells = rows[member & (stages == stage)]
                w[cells] = mass / len(cells)
        weights[mod] = w
    return weights
