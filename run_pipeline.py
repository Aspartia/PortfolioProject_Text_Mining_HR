import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

STEPS = [
    ("01_make_dataset", "src/data/01_make_dataset.py"),
    ("02_preprocess_text", "src/features/02_preprocess_text.py"),
    ("03_frequency_analysis", "src/analysis/03_frequency_analysis.py"),
    ("04_topic_modeling", "src/analysis/04_topic_modeling.py"),
    ("05_similarity_analysis", "src/analysis/05_similarity_analysis.py"),
    ("06_classification", "src/analysis/06_classification.py"),
    ("07_visualize_results", "src/visualization/07_visualize_results.py"),
]


def run_step(name: str, rel_path: str) -> None:
    script = ROOT / rel_path
    if not script.exists():
        raise FileNotFoundError(f"Missing script: {script}")

    print("\n==============================")
    print(f"[PIPELINE] Running: {name}")
    print("==============================")
    subprocess.run([PY, str(script)], check=True, cwd=str(ROOT))


def main() -> int:
    for name, rel_path in STEPS:
        run_step(name, rel_path)

    print("\n[INFO] Pipeline finished successfully.")
    return 0


if __name__ == "__main__":
    main()