import shutil
import subprocess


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
