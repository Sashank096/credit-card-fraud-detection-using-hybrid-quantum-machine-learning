import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import MinMaxScaler


def fit_quantum_reduction(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_features: int = 4,
    seed: int = 42,
) -> tuple[list[str], PCA, MinMaxScaler, np.ndarray]:
    if n_features < 1 or n_features > X_train.shape[1]:
        raise ValueError("Quantum feature count must be between 1 and input feature count")

    scores = mutual_info_classif(X_train, y_train, random_state=seed)
    selected_indices = np.argsort(scores)[::-1][:n_features]
    feature_names = [X_train.columns[index] for index in selected_indices]

    pca = PCA(n_components=n_features, random_state=seed)
    principal_components = pca.fit_transform(X_train[feature_names])
    angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi), clip=True)
    scaled_components = angle_scaler.fit_transform(principal_components)
    return feature_names, pca, angle_scaler, scaled_components


def transform_quantum_features(
    X: pd.DataFrame,
    feature_names: list[str],
    pca: PCA,
    angle_scaler: MinMaxScaler,
) -> np.ndarray:
    missing = [name for name in feature_names if name not in X.columns]
    if missing:
        raise ValueError(f"Missing selected quantum features: {', '.join(missing)}")
    principal_components = pca.transform(X[feature_names])
    return angle_scaler.transform(principal_components)
