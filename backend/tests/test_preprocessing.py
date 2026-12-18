import pandas as pd
from sklearn.model_selection import train_test_split
from app.ml.preprocessing import validate_dataset, split_dataset

def make_dataset(rows=40):
    columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    data = {}
    for i, column in enumerate(columns[:-1]):
        data[column] = [float((r + i) % 10) for r in range(rows)]
    data["Class"] = [0] * (rows - 4) + [1] * 4
    return pd.DataFrame(data)

def test_validate_dataset_accepts_expected_schema():
    assert validate_dataset(make_dataset()) == []

def test_validate_dataset_rejects_missing_class():
    df = make_dataset().drop(columns=["Class"])
    assert any("Missing required columns" in error for error in validate_dataset(df))

def test_validate_dataset_rejects_non_numeric_features():
    df = make_dataset()
    df["Amount"] = df["Amount"].astype(object)
    df.loc[0, "Amount"] = "not-a-number"
    assert any("non-numeric" in error for error in validate_dataset(df))

def test_stratified_split_preserves_classes_and_scaler():
    df = make_dataset()
    X_train, X_test, y_train, y_test, scaler = split_dataset(df)
    assert set(y_test) == {0, 1}
    assert set(y_train) == {0, 1}
    assert X_train.shape[1] == X_test.shape[1] == 30

def test_missing_feature_values_are_imputed_without_training_leakage():
    df = make_dataset()
    df.loc[0, "V1"] = None
    X_train, X_test, _, _, preprocessor = split_dataset(df)
    assert X_train["V1"].notna().all()
    assert X_test["V1"].notna().all()
    train_indices, _ = train_test_split(
        range(len(df)),
        test_size=0.2,
        random_state=42,
        stratify=df["Class"],
    )
    expected_median = pd.to_numeric(df.iloc[list(train_indices)]["V1"]).median()
    assert preprocessor.named_steps["imputer"].statistics_[1] == expected_median
