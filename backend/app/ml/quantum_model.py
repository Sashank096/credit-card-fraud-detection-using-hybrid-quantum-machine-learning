import numpy as np


def build_vqc(n_qubits: int = 4, max_iterations: int = 30, seed: int = 42):
    try:
        from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
        from qiskit.transpiler import generate_preset_pass_manager
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_machine_learning.algorithms import VQC
    except ImportError as exc:
        return None, f"Qiskit dependencies unavailable: {exc}"

    feature_map = ZZFeatureMap(
        feature_dimension=n_qubits,
        reps=1,
        entanglement="linear",
    )
    ansatz = RealAmplitudes(
        num_qubits=n_qubits,
        reps=2,
        entanglement="linear",
    )
    simulator = AerSimulator()
    sampler = SamplerV2(default_shots=1024, seed=seed)
    pass_manager = generate_preset_pass_manager(
        backend=simulator,
        optimization_level=1,
        seed_transpiler=seed,
    )
    initial_point = np.random.default_rng(seed).uniform(
        -np.pi,
        np.pi,
        size=ansatz.num_parameters,
    )
    classifier = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=max_iterations),
        sampler=sampler,
        initial_point=initial_point,
        pass_manager=pass_manager,
    )
    return classifier, None
