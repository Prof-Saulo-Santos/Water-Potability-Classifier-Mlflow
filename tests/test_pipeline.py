import pytest
import pandas as pd
import os
from src.config import load_config, AppConfig
from src.data_loader import DataLoader


# 1. Test Configuration Loading
def test_load_config():
    """Ensure config.yml is loaded correctly and matches Pydantic schema."""
    config = load_config("config.yml")
    assert isinstance(config, AppConfig)
    assert config.project.name == "water-potability-classifier"
    assert config.model.n_estimators > 0


# 2. Test Data Loader (Mocking)
@pytest.fixture
def mock_csv(tmp_path):
    """Create a dummy CSV file for testing."""
    df = pd.DataFrame(
        {"ph": [7.0, 8.1, 6.5], "Hardness": [200, 210, 190], "Potability": [0, 1, 0]}
    )
    filepath = tmp_path / "test_data.csv"
    df.to_csv(filepath, index=False)
    return str(filepath)


def test_data_loader(mock_csv):
    """Ensure DataLoader reads and cleans data correctly."""
    # Create a mock config with the temporary file path
    config = load_config("config.yml")
    config.data.filepath = mock_csv

    loader = DataLoader(config.data)
    df = loader.load_data()

    assert not df.empty
    assert "Potability" in df.columns
    assert len(df) == 3


# 3. Test Missing File Error
def test_data_loader_missing_file():
    """Ensure DataLoader raises FileNotFoundError for non-existent files."""
    config = load_config("config.yml")
    config.data.filepath = "non_existent_file.csv"

    loader = DataLoader(config.data)

    with pytest.raises(FileNotFoundError):
        loader.load_data()
