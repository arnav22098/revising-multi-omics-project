import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from revising_multiomics.data import build_brca_modalities
from revising_multiomics.diablo import explain_diablo_status
from revising_multiomics.training import run_revision_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="Run the revised BRCA subtype experiment.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "brca_revision.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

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
    output_dir = Path(config["paths"]["output_dir"])
    report_lines = [
        "# BRCA Revision Run",
        "",
        f"- patients: `{payload['patients']}`",
        f"- label counts: `{payload['label_counts']}`",
        f"- DIABLO status: {explain_diablo_status()}",
        "",
        "## Summary",
    ]
    for row in payload["summary"]:
        report_lines.append(
            f"- `{row['model']}`: accuracy `{row['accuracy']:.4f}`, macro F1 `{row['macro_f1']:.4f}`, weighted F1 `{row['weighted_f1']:.4f}`"
        )
    report_lines.extend(
        [
            "",
            "## Mean gate weights",
            f"- `{gate_df.drop(columns=['fold']).mean().to_dict()}`",
        ]
    )
    (output_dir / "run_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(summary_df.to_string(index=False))
    print(json.dumps(payload["mean_gate_weights"], indent=2) if "mean_gate_weights" in payload else "")


if __name__ == "__main__":
    main()
