"""Regression test for lineage-balanced draws on donor-held-out PFC data."""
import numpy as np
import pandas as pd

from mtvae import Dataset, Modality
from mtvae.pfc import lineage_weights


def test_lineage_mass_uses_only_training_cells() -> None:
    """Each stage receives its modality's pooled training proportions."""
    # Held-out microglia are closer to zero than any training astrocyte.
    rna_z = np.repeat([0.1, 2.0, 0.0], [30, 60, 40]).astype(np.float32)[:, None]
    atac_z = np.array([0, 0, 0, 2, 2, 0], dtype=np.float32)[:, None]
    rna = Modality("rna", rna_z, np.repeat([0, 1, 0, 1, 0], [24, 6, 10, 50, 40]),
                   train=np.arange(len(rna_z)) < 90)
    atac = Modality("atac", atac_z, np.array([0, 0, 1, 0, 1, 1]),
                    train=np.arange(len(atac_z)) < 5)
    data = Dataset("pfc", ("early", "late"), (rna, atac))
    meta = pd.DataFrame({
        "coarse_type": np.repeat(["Astro", "Other", "SST", "Micro"], [30, 30, 30, 40]),
        "major_clust": np.repeat(["Astro", "LAMP5_CA1", "SST", "Micro"], [30, 30, 30, 40]),
    })
    weights = lineage_weights(data, {"rna": rna_z, "atac": atac_z}, meta)
    expected_rna = np.repeat([1/3/24, 1/3/6, 2/3/10, 2/3/50, 0], [24, 6, 10, 50, 40])
    expected_atac = [0.3, 0.3, 0.6, 0.4, 0.4, 0]
    np.testing.assert_allclose(weights["rna"], expected_rna)
    np.testing.assert_allclose(weights["atac"], expected_atac)
