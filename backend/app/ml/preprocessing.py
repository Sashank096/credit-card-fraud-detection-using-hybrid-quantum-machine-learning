from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN = "Class"
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def validate_dataset(df: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    if len(df.columns) != len(set(df.columns)):
        errors.append("Column names must be unique")

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
        return errors

    if len(df) < 20:
        errors.append("Dataset must contain at least 20 rows")

    target = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        errors.append("Class must contain only non-missing binary values 0 and 1")
    elif not target.isin([0, 1]).all():
        errors.append("Class must contain only binary values 0 and 1")
    elif target.nunique() != 2:
        errors.append("Class must contain both legitimate and fraud examples")
    elif target.value_counts().min() < 2:
        errors.append("Each Class value must have at least two rows for stratified splitting")

    for column in FEATURE_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        invalid = df[column].notna() & values.isna()
        if invalid.any():
            errors.append(f"Feature column {column} contains non-numeric values")
            break
        if np.isinf(values.dropna().to_numpy(dtype=float)).any():
            errors.append(f"Feature column {column} contains infinite values")
            break
        if values.notna().sum() == 0:
            errors.append(f"Feature column {column} contains no numeric values")
            break
    return errors


def _numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return features.replace([np.inf, -np.inf], np.nan)


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Pipeline]:
    errors = validate_dataset(df)
    if errors:
        raise ValueError("; ".join(errors))
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    X = _numeric_features(df)
    y = pd.to_numeric(df[TARGET_COLUMN]).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    train_values = preprocessor.fit_transform(X_train)
    test_values = preprocessor.transform(X_test)
    X_train_scaled = pd.DataFrame(train_values, columns=FEATURE_COLUMNS)
    X_test_scaled = pd.DataFrame(test_values, columns=FEATURE_COLUMNS)
    return (
        X_train_scaled,
        X_test_scaled,
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        preprocessor,
    )


def transform_features(features: pd.DataFrame, preprocessor: Pipeline) -> pd.DataFrame:
    missing = [column for column in FEATURE_COLUMNS if column not in features.columns]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")
    numeric = _numeric_features(features)
    transformed = preprocessor.transform(numeric)
    return pd.DataFrame(transformed, columns=FEATURE_COLUMNS)


def dataset_summary(df: pd.DataFrame, filename: str = "creditcard.csv") -> dict:
    counts = (
        pd.to_numeric(df[TARGET_COLUMN], errors="coerce").value_counts().to_dict()
        if TARGET_COLUMN in df
        else {}
    )
    rows = len(df)
    fraud = int(counts.get(1, 0))
    return {
        "available": True,
        "filename": filename,
        "rows": rows,
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "legitimate": int(counts.get(0, 0)),
        "fraud": fraud,
        "fraud_percentage": round(fraud / rows * 100, 4) if rows else 0.0,
        "columns_list": list(df.columns),
    }


def dataset_fingerprint(df: pd.DataFrame) -> str:
    hasher = hashlib.sha256()
    hasher.update("\x1f".join(map(str, df.columns)).encode("utf-8"))
    hasher.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return hasher.hexdigest()
