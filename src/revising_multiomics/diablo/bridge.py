import csv
import tempfile
from pathlib import Path
import shutil
import subprocess

import pandas as pd


def diablo_available() -> bool:
    if shutil.which("Rscript") is None:
        return False
    result = subprocess.run(
        [
            "Rscript",
            "-e",
            "cat(if (requireNamespace('mixOmics', quietly=TRUE)) 'TRUE' else 'FALSE')",
        ],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and result.stdout.strip() == "TRUE"


def explain_diablo_status() -> str:
    if shutil.which("Rscript") is None:
        return "Rscript is not available."
    if diablo_available():
        return "mixOmics is installed and DIABLO can be integrated."
    return "R is available, but mixOmics is not installed yet. The deep-learning path still runs."


def run_diablo_fold(
    train_blocks: dict[str, pd.DataFrame],
    test_blocks: dict[str, pd.DataFrame],
    train_labels: list[str],
    ncomp: int,
    keep_per_component: dict[str, int],
    design_weight: float,
    distance: str,
):
    if not diablo_available():
        raise RuntimeError("mixOmics is unavailable, so the DIABLO fold cannot run.")
    if len(train_blocks) < 2:
        raise ValueError("DIABLO requires at least two omics blocks.")

    script_path = Path(__file__).with_name("run_diablo_feature_selection.R")
    with tempfile.TemporaryDirectory(prefix="diablo_fold_") as temp_dir:
        temp_path = Path(temp_dir)
        pd.Series(train_labels, name="label").to_csv(temp_path / "train_labels.csv", index=False)

        keepx_path = temp_path / "keepx.csv"
        with keepx_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["block", "keep"])
            for block_name in train_blocks:
                writer.writerow([block_name, keep_per_component.get(block_name, 25)])

        for block_name, frame in train_blocks.items():
            frame.to_csv(temp_path / f"train_{block_name}.csv")
        for block_name, frame in test_blocks.items():
            frame.to_csv(temp_path / f"test_{block_name}.csv")

        predictions_path = temp_path / "predictions.csv"
        selected_dir = temp_path / "selected"
        selected_dir.mkdir(parents=True, exist_ok=True)

        command = [
            "Rscript",
            str(script_path),
            "--input-dir",
            str(temp_path),
            "--predictions-out",
            str(predictions_path),
            "--selected-dir",
            str(selected_dir),
            "--ncomp",
            str(ncomp),
            "--design-weight",
            str(design_weight),
            "--distance",
            distance,
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                "DIABLO fold failed.\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )

        predictions = pd.read_csv(predictions_path)
        selected = {}
        for csv_path in selected_dir.glob("selected_*.csv"):
            block_name = csv_path.stem.replace("selected_", "", 1)
            selected[block_name] = pd.read_csv(csv_path)["feature"].tolist()
        return predictions["predicted"].astype(str).tolist(), selected
