from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from src.linear_regression import LinearRegressionScratch
from src.preprocessing import Standardizer
from src.evaluation import mean_squared_error_manual, r2_score_manual
from src.visualization import save_cost_plot

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "diabetes.csv"
RESULTS_DIR = ROOT / "results"


def run_experiment(data, feature_names, experiment_name, plot_name):
    X = data[feature_names].to_numpy(dtype=float)
    y = data["target"].to_numpy(dtype=float)

    # Keep exactly the same split for both implementations.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Fit scaling only on training data to avoid data leakage.
    scaler = Standardizer()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    scratch = LinearRegressionScratch(learning_rate=0.05, n_iterations=5000)
    scratch.fit(X_train_scaled, y_train)
    scratch_predictions = scratch.predict(X_test_scaled)

    sklearn_model = LinearRegression()
    sklearn_model.fit(X_train_scaled, y_train)
    sklearn_predictions = sklearn_model.predict(X_test_scaled)

    scratch_mse = mean_squared_error_manual(y_test, scratch_predictions)
    scratch_r2 = r2_score_manual(y_test, scratch_predictions)
    sklearn_mse = mean_squared_error_manual(y_test, sklearn_predictions)
    sklearn_r2 = r2_score_manual(y_test, sklearn_predictions)

    plot_path = RESULTS_DIR / plot_name
    save_cost_plot(
        scratch.cost_history,
        f"{experiment_name}: Gradient Descent Cost",
        plot_path,
    )

    print(f"\n{'=' * 68}")
    print(experiment_name)
    print(f"Features: {', '.join(feature_names)}")
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print("-" * 68)
    print(f"{'Metric':<22}{'From scratch':>20}{'Scikit-learn':>20}")
    print("-" * 68)
    print(f"{'Test MSE':<22}{scratch_mse:>20.6f}{sklearn_mse:>20.6f}")
    print(f"{'Test R²':<22}{scratch_r2:>20.6f}{sklearn_r2:>20.6f}")
    print(f"{'Final training cost':<22}{scratch.cost_history[-1]:>20.6f}{'—':>20}")
    print(f"Cost plot saved to: {plot_path.relative_to(ROOT)}")
    print("\nCoefficient comparison (standardized feature space):")
    print(f"{'Parameter':<22}{'From scratch':>20}{'Scikit-learn':>20}")
    print(f"{'Intercept':<22}{scratch.theta[0]:>20.6f}{sklearn_model.intercept_:>20.6f}")
    for index, name in enumerate(feature_names, start=1):
        print(
            f"{name:<22}{scratch.theta[index]:>20.6f}"
            f"{sklearn_model.coef_[index - 1]:>20.6f}"
        )

    return {
        "experiment": experiment_name,
        "features": feature_names,
        "scratch_mse": scratch_mse,
        "scratch_r2": scratch_r2,
        "sklearn_mse": sklearn_mse,
        "sklearn_r2": sklearn_r2,
        "scratch_final_cost": scratch.cost_history[-1],
        "plot": str(plot_path.relative_to(ROOT)),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Keep dataset/diabetes.csv in place."
        )

    data = pd.read_csv(DATA_PATH)
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["target"])
    # Fill any missing numeric feature values with their column medians.
    numeric_features = data.select_dtypes(include=[np.number]).columns.drop("target")
    data[numeric_features] = data[numeric_features].fillna(data[numeric_features].median())

    # One-feature experiment (BMI) and all-feature experiment.
    run_experiment(data, ["bmi"], "Simple Linear Regression", "simple_cost.png")
    run_experiment(
        data,
        list(numeric_features),
        "Multiple Linear Regression",
        "multiple_cost.png",
    )


if __name__ == "__main__":
    main()
