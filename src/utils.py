"""Shared helpers: data loading, paths, IO."""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

RAW_CSV = DATA_DIR / "telco_churn.csv"
MODEL_PATH = MODEL_DIR / "model.pkl"
SHAP_PATH = MODEL_DIR / "shap_values.pkl"

TARGET_COL = "Churn"
ID_COL = "customerID"


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download IBM Telco Churn CSV "
            f"from Kaggle and place it there."
        )
    df = pd.read_csv(path)
    # TotalCharges ships as string with blank entries for tenure==0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if TARGET_COL in df.columns:
        df[TARGET_COL] = (df[TARGET_COL] == "Yes").astype(int)
    return df


def split_xy(df: pd.DataFrame):
    drop_cols = [c for c in (ID_COL, TARGET_COL) if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET_COL] if TARGET_COL in df.columns else None
    return X, y
