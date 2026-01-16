from pydantic import BaseModel
import yaml
from typing import Dict, Any


class ProjectConfig(BaseModel):
    name: str
    description: str


class MLflowConfig(BaseModel):
    tracking_uri: str
    experiment_name: str
    registered_model_name: str


class DataConfig(BaseModel):
    filepath: str
    test_size: float
    random_state: int


class ModelConfig(BaseModel):
    n_estimators: int
    max_depth: int


class AppConfig(BaseModel):
    project: ProjectConfig
    mlflow: MLflowConfig
    data: DataConfig
    model: ModelConfig


def load_config(config_path: str = "config.yml") -> AppConfig:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)
    return AppConfig(**config_dict)
