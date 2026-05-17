from pathlib import Path

import numpy as np
import pandas as pd


def _patient_ids_from_columns(columns, prefix=None):
    patient_ids = []
    for column in columns:
        value = str(column)
        if prefix:
            value = value.split(prefix, 1)[1]
        patient_ids.append(value[:12])
    return patient_ids


def load_labels(path: str | Path) -> pd.Series:
    labels = pd.read_csv(path).drop_duplicates("patient").set_index("patient")
    return labels["subtype"]


def load_rna(tcga_dir: str | Path) -> pd.DataFrame:
    tcga_dir = Path(tcga_dir)
    df = pd.read_csv(tcga_dir / "TCGA-BRCA_RNA_seq.csv", index_col=0)
    df = np.log1p(df.apply(pd.to_numeric, errors="coerce"))
    matrix = df.T
    matrix.index = _patient_ids_from_columns(matrix.index)
    return matrix.groupby(level=0).mean()


def load_mirna(tcga_dir: str | Path) -> pd.DataFrame:
    tcga_dir = Path(tcga_dir)
    df = pd.read_csv(tcga_dir / "TCGA-BRCA_miRNA_seq.csv")
    value_columns = [
        column
        for column in df.columns
        if str(column).startswith("reads_per_million_miRNA_mapped_")
    ]
    matrix = df[["miRNA_ID", *value_columns]].set_index("miRNA_ID")
    matrix.columns = _patient_ids_from_columns(
        matrix.columns, prefix="reads_per_million_miRNA_mapped_"
    )
    matrix = np.log1p(matrix.apply(pd.to_numeric, errors="coerce"))
    return matrix.T.groupby(level=0).mean()


def load_rppa(tcga_dir: str | Path) -> pd.DataFrame:
    tcga_dir = Path(tcga_dir)
    df = pd.read_csv(tcga_dir / "TCGA-BRCA_reverse_phase_protein_array.csv")
    sample_columns = [column for column in df.columns if str(column).startswith("TCGA-")]
    feature_names = df["peptide_target"].fillna(df["AGID"]).astype(str)
    matrix = df[sample_columns].T
    matrix.columns = feature_names
    matrix.index = _patient_ids_from_columns(matrix.index)
    return matrix.apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()


def load_filtered_methylation(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df = df.apply(pd.to_numeric, errors="coerce")
    matrix = df.T
    matrix.index = _patient_ids_from_columns(matrix.index)
    return matrix.groupby(level=0).mean()


def build_brca_modalities(
    subtype_label_path: str | Path,
    tcga_dir: str | Path,
    filtered_methylation_path: str | Path | None = None,
    use_modalities: list[str] | None = None,
):
    use_modalities = use_modalities or ["rna", "mirna", "rppa"]
    labels = load_labels(subtype_label_path)

    loaders = {
        "rna": lambda: load_rna(tcga_dir),
        "mirna": lambda: load_mirna(tcga_dir),
        "rppa": lambda: load_rppa(tcga_dir),
    }
    if filtered_methylation_path is not None:
        loaders["methyl"] = lambda: load_filtered_methylation(filtered_methylation_path)

    matrices = {name: loaders[name]() for name in use_modalities if name in loaders}
    shared_patients = set(labels.index)
    for matrix in matrices.values():
        shared_patients &= set(matrix.index)
    shared_patients = sorted(shared_patients)

    aligned = {name: matrix.loc[shared_patients] for name, matrix in matrices.items()}
    y = labels.loc[shared_patients].copy()
    return aligned, y
