from pathlib import Path

import joblib
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATASET_URL = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"


def download_dataset(filepath: Path) -> None:
    print(f"Downloading dataset from {DATASET_URL}...")
    response = requests.get(DATASET_URL)
    response.raise_for_status()
    filepath.write_text(response.text)
    print(f"Dataset saved to {filepath}")


def main():
    script_dir = Path(__file__).parent
    data_path = script_dir / "insurance.csv"

    if not data_path.exists():
        download_dataset(data_path)
    else:
        print(f"Dataset already exists at {data_path}")

    print("Loading data...")
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")

    feature_columns = ["age", "sex", "bmi", "children", "smoker", "region"]
    target_column = "charges"

    X = df[feature_columns]
    y = df[target_column]

    numeric_features = ["age", "bmi", "children"]
    categorical_features = ["sex", "smoker", "region"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    print("Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("\nEvaluating model...")
    y_pred = pipeline.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    print(f"R² Score: {r2:.4f}")
    print(f"MAE (Mean Absolute Error): ${mae:,.2f}")
    print(f"RMSE (Root Mean Squared Error): ${rmse:,.2f}")

    model_path = script_dir / "billing_model.pkl"
    joblib.dump(pipeline, model_path)
    print(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    main()
