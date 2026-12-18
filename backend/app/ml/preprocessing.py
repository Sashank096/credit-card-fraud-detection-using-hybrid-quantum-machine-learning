import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]

def validate_dataset(df: pd.DataFrame) -> list[str]:
    errors = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
    if "Class" in df.columns:
        values = set(df["Class"].dropna().unique())
        if not values.issubset({0, 1}):
            errors.append("Class must contain only binary values 0 and 1")
        if len(values) < 2:
            errors.append("Class must contain both legitimate and fraud examples")
    if len(df) < 20:
        errors.append("Dataset must contain at least 20 rows")
    return errors

def split_dataset(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    errors = validate_dataset(df)
    if errors:
        raise ValueError("; ".join(errors))
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median(numeric_only=True))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    return X_train_scaled, X_test_scaled, y_train.reset_index(drop=True), y_test.reset_index(drop=True), scaler

def dataset_summary(df: pd.DataFrame) -> dict:
    counts = df["Class"].value_counts().to_dict() if "Class" in df else {}
    rows = len(df)
    fraud = int(counts.get(1, 0))
    return {
        "available": True,
        "filename": "creditcard.csv",
        "rows": rows,
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "legitimate": int(counts.get(0, 0)),
        "fraud": fraud,
        "fraud_percentage": round(fraud / rows * 100, 4) if rows else 0.0,
        "columns_list": list(df.columns),
    }
