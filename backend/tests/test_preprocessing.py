import pandas as pd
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

def test_stratified_split_preserves_classes_and_scaler():
    df = make_dataset()
    X_train, X_test, y_train, y_test, scaler = split_dataset(df)
    assert set(y_test) == {0, 1}
    assert set(y_train) == {0, 1}
    assert X_train.shape[1] == X_test.shape[1] == 30
