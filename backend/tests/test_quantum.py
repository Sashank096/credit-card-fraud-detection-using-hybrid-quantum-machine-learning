import numpy as np
from app.ml.quantum_model import build_vqc

def test_controlled_vqc_can_fit_and_predict():
    vqc, error = build_vqc(n_qubits=4, max_iterations=1)
    assert error is None
    X = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.1, 0.1, 0.1, 0.1],
        [0.2, 0.2, 0.2, 0.2],
        [0.3, 0.3, 0.3, 0.3],
    ])
    y = np.array([0, 0, 1, 1])
    vqc.fit(X, y)
    predictions = vqc.predict(X)
    assert predictions.shape == (4,)
