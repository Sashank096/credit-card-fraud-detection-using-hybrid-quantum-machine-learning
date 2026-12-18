from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

CLASSICAL_MODELS = {"logistic_regression", "random_forest", "svm"}
AVAILABLE_MODELS = CLASSICAL_MODELS | {"vqc"}


class DatasetSummary(BaseModel):
    available: bool
    filename: str | None = None
    rows: int = 0
    columns: int = 0
    missing_values: int = 0
    duplicate_rows: int = 0
    legitimate: int = 0
    fraud: int = 0
    fraud_percentage: float = 0.0
    columns_list: list[str] = Field(default_factory=list)


class TrainRequest(BaseModel):
    models: list[str] = Field(
        default_factory=lambda: ["logistic_regression", "random_forest", "svm"]
    )
    quantum: bool = False
    quantum_training_samples: int = Field(default=200, ge=20, le=5000)
    quantum_max_iterations: int = Field(default=30, ge=1, le=200)
    test_size: float = Field(default=0.2, gt=0.05, lt=0.5)

    @model_validator(mode="after")
    def validate_models(self):
        unknown = sorted(set(self.models) - CLASSICAL_MODELS)
        if unknown:
            raise ValueError(f"Unknown classical model(s): {', '.join(unknown)}")
        if len(set(self.models)) != len(self.models):
            raise ValueError("Model selections must not contain duplicates")
        if not self.models and not self.quantum:
            raise ValueError("Select at least one classical model or enable VQC")
        return self


class PredictionRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    model: str
    features: dict[str, Annotated[float, Field(allow_inf_nan=False)]]

    @model_validator(mode="after")
    def validate_model(self):
        if self.model not in AVAILABLE_MODELS:
            raise ValueError(f"Unknown model: {self.model}")
        return self
