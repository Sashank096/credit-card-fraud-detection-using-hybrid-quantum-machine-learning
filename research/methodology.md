# Methodology

The dataset is split with stratification and a fixed seed. Features are standardized from training data only. Class weighting is used for the classical classifiers. PCA for the quantum path is fitted only on training data and is applied identically to test and inference rows.

The VQC uses a four-qubit ZZ feature map and RealAmplitudes ansatz. Results are reported only after model predictions exist on an unseen test split. Fraud is positive class 1.
