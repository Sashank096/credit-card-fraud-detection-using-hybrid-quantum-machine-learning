from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
import numpy as np
import pandas as pd

def select_quantum_features(X_train: pd.DataFrame, y_train: pd.Series, n_features: int = 4):
    scores = mutual_info_classif(X_train, y_train, random_state=42)
    indices = np.argsort(scores)[::-1][:n_features]
    names = list(X_train.columns[indices])
    X_selected = X_train[names]
    pca = PCA(n_components=n_features, random_state=42)
    X_reduced = pca.fit_transform(X_selected)
    return names, pca, X_reduced

def transform_quantum_features(X: pd.DataFrame, names: list[str], pca: PCA):
    return pca.transform(X[names])
