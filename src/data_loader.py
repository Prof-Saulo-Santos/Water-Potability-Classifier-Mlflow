import pandas as pd
import os
from src.config import DataConfig


class DataLoader:
    def __init__(self, config: DataConfig):
        self.config = config

    def load_data(self) -> pd.DataFrame:
        """Load data from CSV and perform basic cleaning."""
        if not os.path.exists(self.config.filepath):
            raise FileNotFoundError(
                f"Dataset not found at: {self.config.filepath}\n"
                "Please download 'water_potability.csv' from Kaggle and place it in the 'agua_potavel/data/' folder."
            )

        print(f"Loading data from {self.config.filepath}...")
        df = pd.read_csv(self.config.filepath)

        # Basic cleaning: Drop rows with missing values for this baseline
        # In a real scenario, we might use imputation
        initial_shape = df.shape
        df = df.dropna()
        final_shape = df.shape

        print(
            f"Data loaded. Dropped {initial_shape[0] - final_shape[0]} rows with missing values."
        )
        print(f"Final dataset shape: {final_shape}")

        return df
