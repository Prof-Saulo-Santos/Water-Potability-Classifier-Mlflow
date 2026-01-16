import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.config import AppConfig


class ModelTrainer:
    def __init__(self, config: AppConfig):
        self.config = config

    def train(self, df):
        """Train the model and log to MLflow."""
        print("Configuring MLflow...")
        mlflow.set_tracking_uri(self.config.mlflow.tracking_uri)
        mlflow.set_experiment(self.config.mlflow.experiment_name)

        # Prepare Data
        # Assuming 'Potability' is the target column
        if "Potability" not in df.columns:
            raise ValueError("Column 'Potability' not found in dataset")

        X = df.drop("Potability", axis=1)
        y = df["Potability"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.data.test_size,
            random_state=self.config.data.random_state,
        )

        print(f"Starting MLflow run: {self.config.mlflow.experiment_name}")
        with mlflow.start_run() as run:
            # 1. Log Parameters
            mlflow.log_params(self.config.model.model_dump())
            mlflow.log_param("test_size", self.config.data.test_size)
            mlflow.log_param("random_state", self.config.data.random_state)

            # 2. Train Model
            print("Training RandomForest Classifier...")
            model = RandomForestClassifier(
                n_estimators=self.config.model.n_estimators,
                max_depth=self.config.model.max_depth,
                random_state=self.config.data.random_state,
            )
            model.fit(X_train, y_train)

            # 3. Predict & Evaluate
            y_pred = model.predict(X_test)

            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1_score": f1_score(y_test, y_pred),
            }

            print(f"Metrics: {metrics}")
            mlflow.log_metrics(metrics)

            # 4. Log Model & Register
            # This enables the "Model Registry" feature because we are using SQLite
            print(f"Registering model as: {self.config.mlflow.registered_model_name}")

            # Create signature and input example (Best Practice to avoid Warnings)
            signature = infer_signature(X_train, y_pred)
            input_example = X_train.head(5)

            mlflow.sklearn.log_model(
                model,
                "model",
                registered_model_name=self.config.mlflow.registered_model_name,
                signature=signature,
                input_example=input_example,
            )

        print("Training finished successfully.")
