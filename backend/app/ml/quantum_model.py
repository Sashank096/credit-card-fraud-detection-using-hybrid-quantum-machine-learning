from typing import Optional

def build_vqc(n_qubits: int = 4, max_iterations: int = 30):
    try:
        from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_aer.primitives import Sampler
        from qiskit_machine_learning.algorithms import VQC
    except ImportError as exc:
        return None, f"Qiskit dependencies unavailable: {exc}"

    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=1, entanglement="linear")
    ansatz = RealAmplitudes(num_qubits=n_qubits, reps=2, entanglement="linear")
    sampler = Sampler()
    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=max_iterations),
        sampler=sampler,
    )
    return vqc, None
