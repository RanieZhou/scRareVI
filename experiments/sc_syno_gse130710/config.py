from dataclasses import dataclass

@dataclass
class Config:
    data_dir: str = "data/GSE130710"
    normdata_file: str = "data/GSE130710/GSE130710_normdata.csv.gz"
    metadata_file: str = "data/GSE130710/GSE130710_metadata.csv.gz"

    minority_class: str = "Macrophages"
    n_features: int = 20          # top HVGs, matching sc-SynO glial-cells notebook
    shuffle_seed: int = 93        # from original notebook

    # LoRAS params — scaled for n_min=201 (> 100, so k=30 as in proCM notebook)
    loras_k: int = 30
    loras_shadow: int = 100
    loras_sigma: float = 0.005
    loras_num_afcomb: int = 50

    output_file: str = "outputs/results/sc_syno_gse130710_results.csv"
