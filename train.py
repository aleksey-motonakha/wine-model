"""Train churn prediction model with MLflow tracking"""
import os
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "churn-prediction")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# Model parameters
PARAMS = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "random_state": 42,
    "test_size": 0.2,
}

# Load data
df = pd.read_csv('data/churn_data.csv')

# Features and target
features = ['age', 'tenure_months', 'monthly_charges', 'total_charges', 'num_support_calls']
X = df[features]
y = df['churn']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=PARAMS["test_size"], random_state=PARAMS["random_state"]
)

# Start MLflow run
with mlflow.start_run():
    # Log parameters
    mlflow.log_params(PARAMS)
    mlflow.log_param("features", features)
    mlflow.log_param("dataset_size", len(df))
    mlflow.log_param("train_size", len(X_train))
    mlflow.log_param("test_size_samples", len(X_test))

    # Train model
    model = RandomForestClassifier(
        n_estimators=PARAMS["n_estimators"],
        max_depth=PARAMS["max_depth"],
        min_samples_split=PARAMS["min_samples_split"],
        min_samples_leaf=PARAMS["min_samples_leaf"],
        random_state=PARAMS["random_state"],
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "auc_roc": roc_auc_score(y_test, y_proba),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
    }

    # Log metrics
    mlflow.log_metrics(metrics)

    # Log feature importances
    for i, feature in enumerate(features):
        mlflow.log_metric(f"feature_importance_{feature}", model.feature_importances_[i])

    # Log model
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        #registered_model_name="churn-prediction-model",
    )

    # Print results
    print(f"MLflow Run ID: {mlflow.active_run().info.run_id}")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print("-" * 40)
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print("-" * 40)
    print("Model logged to MLflow")