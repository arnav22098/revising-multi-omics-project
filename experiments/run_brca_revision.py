import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from revising_multiomics.data import build_brca_cohort_manifest, build_brca_modalities
from revising_multiomics.diablo import explain_diablo_status
from revising_multiomics.training import run_revision_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="Run the revised BRCA subtype experiment.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "brca_revision.yaml")
    return parser.parse_args()


def write_cohort_artifacts(output_dir: Path, config, manifest_df: pd.DataFrame, summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(output_dir / "cohort_manifest.csv", index=False)
    with (output_dir / "cohort_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    provenance_lines = [
        "# BRCA Cohort Provenance",
        "",
        f"- label source: `{summary['label_source']}`",
        f"- TCGA directory: `{summary['tcga_dir']}`",
        f"- selected modalities: `{summary['selected_modalities']}`",
        f"- labelled patients available from the subtype file: `{summary['labelled_patients']}`",
        f"- patients retained in the selected cohort: `{summary['selected_cohort_patients']}`",
        f"- excluded labelled patients: `{summary['excluded_patients']}`",
        "",
        "## Modality Coverage",
    ]
    for modality, count in summary["modality_patient_counts"].items():
        provenance_lines.append(f"- `{modality}`: `{count}` patients with available measurements")
    provenance_lines.extend(
        [
            "",
            "## Selected Cohort Labels",
            f"- `{summary['selected_label_counts']}`",
            "",
            "## Top Exclusion Reasons",
        ]
    )
    if summary["top_exclusion_reasons"]:
        for reason, count in summary["top_exclusion_reasons"].items():
            provenance_lines.append(f"- `{reason}`: `{count}` patients")
    else:
        provenance_lines.append("- `none`")
    (output_dir / "data_provenance.md").write_text("\n".join(provenance_lines), encoding="utf-8")


def main():
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    output_dir = Path(config["paths"]["output_dir"])
    manifest_df, manifest_summary = build_brca_cohort_manifest(
        subtype_label_path=config["paths"]["subtype_labels"],
        tcga_dir=config["paths"]["tcga_dir"],
        filtered_methylation_path=config["paths"].get("methylation_filtered"),
        raw_methylation_path=config["paths"].get("methylation_raw"),
        use_modalities=config["data"]["use_modalities"],
    )
    write_cohort_artifacts(output_dir, config, manifest_df, manifest_summary)

    modalities, labels = build_brca_modalities(
        subtype_label_path=config["paths"]["subtype_labels"],
        tcga_dir=config["paths"]["tcga_dir"],
        filtered_methylation_path=config["paths"].get("methylation_filtered"),
        raw_methylation_path=config["paths"].get("methylation_raw"),
        use_modalities=config["data"]["use_modalities"],
        raw_methylation_top_cpgs=config["data"].get("raw_methylation_top_cpgs", 2000),
        raw_methylation_min_non_null_fraction=config["data"].get(
            "raw_methylation_min_non_null_fraction", 0.65
        ),
    )

    summary_df, gate_df, payload = run_revision_experiment(modalities, labels, config)
    report_lines = [
        "# BRCA Revision Run",
        "",
        f"- patients: `{payload['patients']}`",
        f"- label counts: `{payload['label_counts']}`",
        f"- DIABLO status: {explain_diablo_status()}",
        f"- repeated CV protocol: `{config['training']['repeats']} x {config['training']['folds']}-fold stratified CV`",
        f"- evaluated variants: `{payload['evaluated_variants']}`",
        "",
        "## Summary",
    ]
    for row in payload["summary"]:
        report_lines.append(
            f"- `{row['model']}`: accuracy `{row['accuracy_mean']:.4f} +/- {row['accuracy_std']:.4f}`, "
            f"macro F1 `{row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f}`, "
            f"balanced accuracy `{row['balanced_accuracy_mean']:.4f} +/- {row['balanced_accuracy_std']:.4f}`"
        )
    report_lines.extend(
        [
            "",
            "## Mean gate weights",
        ]
    )
    for model_name, gate_weights in payload["mean_gate_weights"].items():
        report_lines.append(f"- `{model_name}`: `{gate_weights}`")
    (output_dir / "run_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(summary_df.to_string(index=False))
    print(json.dumps(payload["mean_gate_weights"], indent=2) if "mean_gate_weights" in payload else "")


if __name__ == "__main__":
    main()
