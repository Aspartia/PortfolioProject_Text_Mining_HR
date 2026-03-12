import os
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    DATA_RAW,
    DATA_INTERIM,
    DATASET_PKL,
    TEXT_COL_CANDIDATES,
    TARGET_COL_CANDIDATES,
    JOB_TEXT_COL_CANDIDATES,
)

# Optional Kaggle import
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
except Exception:
    KaggleApi = None


# -----------------------------
# Kaggle config
# -----------------------------
KAGGLE_DATASET = "gauravduttakiit/resume-dataset"
RAW_FILENAME = "UpdatedResumeDataSet.csv"
OPTIONAL_JOB_FILENAME = "job_descriptions.csv"


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def kaggle_token_configured() -> bool:
    home = Path.home()
    kaggle_json = home / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        return True
    return bool(os.getenv("KAGGLE_USERNAME")) and bool(os.getenv("KAGGLE_KEY"))


def download_from_kaggle(dataset_slug: str, dest_dir: Path) -> None:
    if KaggleApi is None:
        raise RuntimeError("Kaggle API library not available. Install with: pip install kaggle")

    if not kaggle_token_configured():
        raise RuntimeError("Kaggle token not configured (missing ~/.kaggle/kaggle.json or env vars).")

    ensure_dir(dest_dir)

    api = KaggleApi()
    api.authenticate()

    print(f"[INFO] Downloading Kaggle dataset: {dataset_slug}")
    api.dataset_download_files(dataset_slug, path=str(dest_dir), unzip=True)
    print(f"[INFO] Download completed into: {dest_dir}")


def friendly_kaggle_instructions(raw_dir: Path) -> str:
    return (
        "\n[HOW TO FIX]\n"
        "Auto-download from Kaggle failed.\n\n"
        "Option A (recommended): configure Kaggle API token\n"
        "  1) Kaggle: Account -> API -> Create New Token\n"
        "  2) Put kaggle.json into: ~/.kaggle/kaggle.json\n"
        "  3) Re-run this script.\n\n"
        "Option B: manual download\n"
        "  1) Download the dataset from Kaggle:\n"
        f"     https://www.kaggle.com/datasets/{KAGGLE_DATASET}\n"
        f"  2) Place a CSV (preferably {RAW_FILENAME}) into:\n"
        f"     {raw_dir}\n"
        "  3) Re-run this script.\n"
    )


def pick_existing_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def pick_resume_file(raw_dir: Path, preferred_name: str) -> Optional[Path]:
    preferred = raw_dir / preferred_name
    if preferred.exists():
        return preferred

    csvs = list(raw_dir.glob("*.csv"))

    for p in csvs:
        if p.name.lower() == preferred_name.lower():
            return p

    for p in csvs:
        if "resume" in p.name.lower():
            print(f"[WARN] {preferred_name} not found, using resume-like file: {p.name}")
            return p

    if len(csvs) == 1:
        print(f"[WARN] {preferred_name} not found, using the only CSV available: {csvs[0].name}")
        return csvs[0]

    if csvs:
        print("[ERROR] Multiple CSV files found, but none clearly matches the resume dataset.")
        print("        Please rename the correct file or delete the others.")
        print("        Found:")
        for p in csvs:
            print(f"        - {p.name}")
        return None

    return None


def pick_optional_job_file(raw_dir: Path, preferred_name: str) -> Optional[Path]:
    preferred = raw_dir / preferred_name
    if preferred.exists():
        return preferred

    csvs = list(raw_dir.glob("*.csv"))
    for p in csvs:
        if p.name.lower() == preferred_name.lower():
            return p

    for p in csvs:
        if "job" in p.name.lower() or "description" in p.name.lower():
            return p

    return None


def main() -> int:
    ensure_dir(DATA_RAW)
    ensure_dir(DATA_INTERIM)

    resume_path = pick_resume_file(DATA_RAW, RAW_FILENAME)

    if resume_path is None:
        print(f"[WARN] Resume dataset not found in: {DATA_RAW}")
        try:
            download_from_kaggle(KAGGLE_DATASET, DATA_RAW)
        except Exception as e:
            print(f"[ERROR] {e}")
            print(friendly_kaggle_instructions(DATA_RAW))
            return 1

        resume_path = pick_resume_file(DATA_RAW, RAW_FILENAME)
        if resume_path is None:
            print("[ERROR] Download finished, but still cannot identify the resume CSV file.")
            return 1

    print(f"[INFO] Using resume dataset file: {resume_path}")
    resumes = load_table(resume_path)

    text_col = pick_existing_column(resumes, TEXT_COL_CANDIDATES)
    target_col = pick_existing_column(resumes, TARGET_COL_CANDIDATES)

    if text_col is None:
        raise ValueError(
            f"Could not find resume text column. Tried: {TEXT_COL_CANDIDATES}\n"
            f"Available columns: {list(resumes.columns)}"
        )
    if target_col is None:
        raise ValueError(
            f"Could not find target/category column. Tried: {TARGET_COL_CANDIDATES}\n"
            f"Available columns: {list(resumes.columns)}"
        )

    df = resumes.copy()
    df = df.rename(columns={text_col: "resume_text", target_col: "category"})
    df["resume_text"] = df["resume_text"].astype(str)
    df["category"] = df["category"].astype(str)

    # Optional job description file
    job_path = pick_optional_job_file(DATA_RAW, OPTIONAL_JOB_FILENAME)
    if job_path is not None:
        print(f"[INFO] Using job description file: {job_path}")
        jobs = load_table(job_path)
        job_col = pick_existing_column(jobs, JOB_TEXT_COL_CANDIDATES)

        if job_col is not None and len(jobs) > 0:
            jobs = jobs.rename(columns={job_col: "job_description"})
            jobs["job_description"] = jobs["job_description"].astype(str)
            df["job_description"] = jobs["job_description"].iloc[0]
        else:
            print("[WARN] Job description file found, but no valid job text column detected.")
            df["job_description"] = ""
    else:
        df["job_description"] = ""

    df = df[["resume_text", "category", "job_description"]].copy()
    df = df.dropna(subset=["resume_text", "category"]).reset_index(drop=True)

    df.to_pickle(DATASET_PKL)

    print(f"[INFO] Saved dataset: {DATASET_PKL}")
    print(f"[INFO] Shape: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")
    return 0


if __name__ == "__main__":
    main()