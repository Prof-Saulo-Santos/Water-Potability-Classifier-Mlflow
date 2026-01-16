from src.config import load_config
from src.data_loader import DataLoader
from src.trainer import ModelTrainer


def main():
    try:
        # 1. Load Configuration
        config = load_config("config.yml")
        print(f"Configuration loaded: {config.project.name}")

        # 2. Load Data
        loader = DataLoader(config.data)
        df = loader.load_data()

        # 3. Train Model
        trainer = ModelTrainer(config)
        trainer.train(df)

    except Exception as e:
        print(f"An error occurred: {e}")
        exit(1)


if __name__ == "__main__":
    main()
