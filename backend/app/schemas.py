from typing import Any, Optional
from pydantic import BaseModel, Field

class DatasetSummary(BaseModel):
    available: bool
    filename: Optional[str] = None
    rows: int = 0
    columns: int = 0
    missing_values: int = 0
    duplicate_rows: int = 0
    legitimate: int = 0
    fraud: int = 0
    fraud_percentage: float = 0.0
    columns_list: list[str] = Field(default_factory=list)

class TrainRequest(BaseModel):
    models: list[str] = Field(default=["logistic_regression", "random_forest", "svm"])
    quantum: bool = False
    quantum_training_samples: int = Field(default=200, ge=20, le=5000)
    quantum_max_iterations: int = Field(default=30, ge=1, le=200)

class PredictionRequest(BaseModel):
    model: str
    features: dict[str, float]

