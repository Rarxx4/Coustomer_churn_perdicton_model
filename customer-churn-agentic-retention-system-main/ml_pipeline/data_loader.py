"""Fetches the Telco Customer Churn dataset and caches it under data/raw/."""
import shutil
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CSV_NAME = "telco_customer_churn.csv"
KAGGLE_DATASET = "blastchar/telco-customer-churn"


def download_dataset() -> Path:
    """Downloads the dataset via kagglehub and caches it as a flat CSV in data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / CSV_NAME
    if dest.exists():
        return dest

    import kagglehub

    download_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    csv_files = list(download_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in kagglehub download at {download_path}")
    shutil.copy(csv_files[0], dest)
    return dest


def load_raw_dataset() -> pd.DataFrame:
    """Loads the raw Telco churn CSV, downloading it first if not already cached."""
    dest = RAW_DIR / CSV_NAME
    if not dest.exists():
        dest = download_dataset()
    return pd.read_csv(dest)


if __name__ == "__main__":
    path = download_dataset()
    print(f"Dataset available at: {path}")
