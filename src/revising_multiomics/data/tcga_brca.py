import heapq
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


def _unique_patients_from_columns(columns, prefix=None, startswith=None):
    relevant_columns = []
    for column in columns:
        value = str(column)
        if startswith and not value.startswith(startswith):
            continue
        relevant_columns.append(value)
    return set(_patient_ids_from_columns(relevant_columns, prefix=prefix))


def _header_columns(path: str | Path):
    return pd.read_csv(path, nrows=0).columns


def load_labels(path: str | Path) -> pd.Series:
    labels = pd.read_csv(path).drop_duplicates("patient").set_index("patient")
    return labels["subtype"]


def get_label_patients(path: str | Path) -> set[str]:
    return set(load_labels(path).index)


def load_rna(tcga_dir: str | Path) -> pd.DataFrame:
    tcga_dir = Path(tcga_dir)
    df = pd.read_csv(tcga_dir / "TCGA-BRCA_RNA_seq.csv", index_col=0)
    df = np.log1p(df.apply(pd.to_numeric, errors="coerce"))
    matrix = df.T
    matrix.index = _patient_ids_from_columns(matrix.index)
    return matrix.groupby(level=0).mean()


def get_rna_patients(tcga_dir: str | Path) -> set[str]:
    tcga_dir = Path(tcga_dir)
    columns = _header_columns(tcga_dir / "TCGA-BRCA_RNA_seq.csv")[1:]
    return _unique_patients_from_columns(columns)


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


def get_mirna_patients(tcga_dir: str | Path) -> set[str]:
    tcga_dir = Path(tcga_dir)
    columns = _header_columns(tcga_dir / "TCGA-BRCA_miRNA_seq.csv")
    return _unique_patients_from_columns(
        columns,
        prefix="reads_per_million_miRNA_mapped_",
        startswith="reads_per_million_miRNA_mapped_",
    )


def load_rppa(tcga_dir: str | Path) -> pd.DataFrame:
    tcga_dir = Path(tcga_dir)
    df = pd.read_csv(tcga_dir / "TCGA-BRCA_reverse_phase_protein_array.csv")
    sample_columns = [column for column in df.columns if str(column).startswith("TCGA-")]
    feature_names = df["peptide_target"].fillna(df["AGID"]).astype(str)
    matrix = df[sample_columns].T
    matrix.columns = feature_names
    matrix.index = _patient_ids_from_columns(matrix.index)
    return matrix.apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()


def get_rppa_patients(tcga_dir: str | Path) -> set[str]:
    tcga_dir = Path(tcga_dir)
    columns = _header_columns(tcga_dir / "TCGA-BRCA_reverse_phase_protein_array.csv")
    return _unique_patients_from_columns(columns, startswith="TCGA-")


def load_filtered_methylation(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df = df.apply(pd.to_numeric, errors="coerce")
    matrix = df.T
    matrix.index = _patient_ids_from_columns(matrix.index)
    return matrix.groupby(level=0).mean()


def get_filtered_methylation_patients(path: str | Path) -> set[str]:
    columns = _header_columns(path)[1:]
    return _unique_patients_from_columns(columns)


def load_raw_methylation(
    path: str | Path,
    patient_filter: set[str] | None = None,
    top_cpgs: int = 2000,
    min_non_null_fraction: float = 0.65,
    chunksize: int = 512,
) -> pd.DataFrame:
    path = Path(path)
    header = pd.read_csv(path, nrows=0)
    feature_column = header.columns[0]
    sample_columns = []
    for column in header.columns[1:]:
        patient_id = str(column)[:12]
        if patient_filter is None or patient_id in patient_filter:
            sample_columns.append(column)

    if not sample_columns:
        raise ValueError("No methylation samples matched the available patient IDs.")

    min_non_null_count = max(1, int(len(sample_columns) * min_non_null_fraction))
    retained = []
    serial = 0
    usecols = [feature_column, *sample_columns]

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        chunk = chunk.rename(columns={feature_column: "feature"}).set_index("feature")
        chunk = chunk.apply(pd.to_numeric, errors="coerce")
        chunk = chunk.loc[chunk.notna().sum(axis=1) >= min_non_null_count]
        if chunk.empty:
            continue

        variances = chunk.var(axis=1, skipna=True)
        for feature_name, variance in variances.items():
            if pd.isna(variance) or variance <= 0:
                continue
            values = chunk.loc[feature_name].to_numpy(dtype=np.float32, copy=True)
            item = (float(variance), serial, feature_name, values)
            serial += 1
            if len(retained) < top_cpgs:
                heapq.heappush(retained, item)
            elif item[0] > retained[0][0]:
                heapq.heapreplace(retained, item)

    if not retained:
        raise ValueError("No informative methylation CpGs passed the filtering rules.")

    retained.sort(reverse=True)
    matrix = pd.DataFrame(
        data=[values for _, _, _, values in retained],
        index=[feature_name for _, _, feature_name, _ in retained],
        columns=sample_columns,
    ).T
    matrix.index = _patient_ids_from_columns(matrix.index)
    return matrix.groupby(level=0).mean()


def get_raw_methylation_patients(path: str | Path) -> set[str]:
    columns = _header_columns(path)[1:]
    return _unique_patients_from_columns(columns)


def build_brca_cohort_manifest(
    subtype_label_path: str | Path,
    tcga_dir: str | Path,
    filtered_methylation_path: str | Path | None = None,
    raw_methylation_path: str | Path | None = None,
    use_modalities: list[str] | None = None,
):
    use_modalities = use_modalities or ["rna", "mirna", "rppa"]
    labels = load_labels(subtype_label_path)

    modality_patient_sets = {
        "rna": get_rna_patients(tcga_dir),
        "mirna": get_mirna_patients(tcga_dir),
        "rppa": get_rppa_patients(tcga_dir),
    }
    if filtered_methylation_path is not None:
        modality_patient_sets["methyl"] = get_filtered_methylation_patients(
            filtered_methylation_path
        )
    elif raw_methylation_path is not None:
        modality_patient_sets["methyl"] = get_raw_methylation_patients(raw_methylation_path)

    manifest_rows = []
    for patient_id in sorted(labels.index):
        row = {
            "patient": patient_id,
            "subtype": labels.loc[patient_id],
        }
        missing = []
        for modality in sorted(modality_patient_sets):
            has_modality = patient_id in modality_patient_sets[modality]
            row[f"has_{modality}"] = has_modality
            if modality in use_modalities and not has_modality:
                missing.append(modality)
        row["included_in_selected_cohort"] = not missing
        row["exclusion_reason"] = "" if not missing else "missing_" + "_".join(sorted(missing))
        manifest_rows.append(row)

    manifest_df = pd.DataFrame(manifest_rows)
    selected_manifest = manifest_df.loc[manifest_df["included_in_selected_cohort"]].copy()
    summary = {
        "label_source": str(Path(subtype_label_path)),
        "tcga_dir": str(Path(tcga_dir)),
        "selected_modalities": use_modalities,
        "labelled_patients": int(len(labels)),
        "selected_cohort_patients": int(selected_manifest.shape[0]),
        "label_counts": labels.value_counts().to_dict(),
        "selected_label_counts": selected_manifest["subtype"].value_counts().to_dict(),
        "modality_patient_counts": {
            modality: int(len(patient_ids))
            for modality, patient_ids in modality_patient_sets.items()
        },
        "excluded_patients": int((~manifest_df["included_in_selected_cohort"]).sum()),
        "top_exclusion_reasons": manifest_df.loc[
            ~manifest_df["included_in_selected_cohort"], "exclusion_reason"
        ].value_counts().head(10).to_dict(),
    }
    return manifest_df, summary


def build_brca_modalities(
    subtype_label_path: str | Path,
    tcga_dir: str | Path,
    filtered_methylation_path: str | Path | None = None,
    raw_methylation_path: str | Path | None = None,
    use_modalities: list[str] | None = None,
    raw_methylation_top_cpgs: int = 2000,
    raw_methylation_min_non_null_fraction: float = 0.65,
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
    elif raw_methylation_path is not None:
        loaders["methyl"] = lambda: load_raw_methylation(
            raw_methylation_path,
            patient_filter=set(labels.index),
            top_cpgs=raw_methylation_top_cpgs,
            min_non_null_fraction=raw_methylation_min_non_null_fraction,
        )

    matrices = {name: loaders[name]() for name in use_modalities if name in loaders}
    shared_patients = set(labels.index)
    for matrix in matrices.values():
        shared_patients &= set(matrix.index)
    shared_patients = sorted(shared_patients)

    aligned = {name: matrix.loc[shared_patients] for name, matrix in matrices.items()}
    y = labels.loc[shared_patients].copy()
    return aligned, y
