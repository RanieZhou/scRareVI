from dataclasses import dataclass

@dataclass
class Config:
    # Using O1.csv: largest single sample, 27,998 genes × 5,806 cells
    # Y3.csv is excluded (only 10,891 genes — different QC filter)
    count_file: str = "data/E-MTAB-7869/O1.csv"

    # Scanpy preprocessing parameters
    min_genes: int = 200
    max_genes: int = 8000
    n_pca: int = 50
    n_neighbors: int = 15
    leiden_resolution: float = 0.5   # lower = fewer, larger clusters
    random_state: int = 42

    # sc-SynO parameters
    n_features: int = 20
    shuffle_seed: int = 93

    # LoRAS params — k will be capped to min(loras_k, n_min_train - 1)
    loras_k: int = 5               # small k since minority may be small
    loras_shadow: int = 100
    loras_sigma: float = 0.005
    loras_num_afcomb: int = 50

    output_file: str = "outputs/results/sc_syno_emtab7869_results.csv"
    cluster_annotation_file: str = "outputs/results/sc_syno_emtab7869_leiden_clusters.csv"
