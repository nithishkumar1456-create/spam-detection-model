"""Download, clean, and load the UCI SMS Spam Collection dataset."""

from pathlib import Path
import urllib.error
import urllib.request
import zipfile

import pandas as pd

# Resolve paths relative to the repository root (never hardcode absolute paths).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ZIP_FILENAME = "sms+spam+collection.zip"
RAW_FILENAME = "SMSSpamCollection"
LABEL_MAP = {"ham": 0, "spam": 1}


def download_dataset(data_dir: Path = DATA_DIR, url: str = DATASET_URL) -> Path:
    """Download and unzip the UCI SMS Spam Collection dataset into ``data_dir``.

    Returns the path to the extracted ``SMSSpamCollection`` file.
    Raises RuntimeError if downloading or extracting fails.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / RAW_FILENAME

    # Reuse the already-extracted dataset if present on disk.
    if raw_path.exists():
        print(f"Dataset already exists at {raw_path}")
        return raw_path

    zip_path = data_dir / ZIP_FILENAME
    print(f"Downloading dataset from {url} ...")
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "sms-spam-detector/1.0"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            zip_path.write_bytes(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Failed to download dataset from {url}: {exc}. "
            f"Please download the zip manually and extract '{RAW_FILENAME}' into '{data_dir}'."
        ) from exc

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(data_dir)
    except zipfile.BadZipFile as exc:
        raise RuntimeError(
            f"Downloaded file '{zip_path}' is not a valid zip archive: {exc}"
        ) from exc

    if not raw_path.exists():
        raise RuntimeError(
            f"Expected '{RAW_FILENAME}' after extracting '{zip_path}', but it was not found."
        )

    print(f"Extracted dataset to {raw_path}")
    return raw_path


def load_and_clean_data(raw_path: Path) -> pd.DataFrame:
    """Load raw tab-separated SMS data, clean duplicates/nulls, and encode labels.

    Returns a DataFrame with columns: ``label``, ``text``, and ``target`` (spam=1, ham=0).
    """
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{raw_path}'. Run download_dataset() first."
        )

    df = pd.read_csv(
        raw_path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
    )
    raw_count = len(df)

    # Drop null values, normalize whitespace, and remove empty or duplicate rows.
    df = df.dropna(subset=["label", "text"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df = df[df["label"].isin(LABEL_MAP.keys())]
    df = df.drop_duplicates(subset=["label", "text"]).reset_index(drop=True)

    # Encode spam=1, ham=0.
    df["target"] = df["label"].map(LABEL_MAP).astype(int)

    cleaned_count = len(df)
    print(f"Loaded {raw_count} rows -> {cleaned_count} rows after cleaning & deduplication.")
    print_class_balance(df)
    return df


def print_class_balance(df: pd.DataFrame) -> None:
    """Print absolute counts and percentages for ham (0) and spam (1)."""
    counts = df["target"].value_counts().sort_index()
    total = len(df)
    ham_count = int(counts.get(0, 0))
    spam_count = int(counts.get(1, 0))
    print(
        f"Class balance (total={total}): "
        f"ham (0) = {ham_count} ({ham_count / total:.2%}), "
        f"spam (1) = {spam_count} ({spam_count / total:.2%})"
    )


def get_dataset(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Ensure the dataset is downloaded and return the cleaned DataFrame."""
    raw_path = download_dataset(data_dir=data_dir)
    return load_and_clean_data(raw_path=raw_path)


if __name__ == "__main__":
    get_dataset()
