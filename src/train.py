import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier

from sklearn.metrics import (accuracy_score, roc_auc_score,
                             f1_score, precision_score, recall_score)
from src.preprocess import load_and_clean, split
from src.config import MLFLOW_EXPERIMENT_NAME, MODEL_NAME


def train(params: dict):
    df = load_and_clean()
    X_train, X_test, y_train, y_test = split(df)

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run():
        mlflow.log_params(params)

        model = XGBClassifier(**params, eval_metric="logloss",
                              use_label_encoder=False)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy":  accuracy_score(y_test, preds),
            "auc":       roc_auc_score(y_test, probs),
            "f1":        f1_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall":    recall_score(y_test, preds),
        }
        mlflow.log_metrics(metrics)

        mlflow.xgboost.log_model(
    xgb_model=model,
    artifact_path="model"
)

        print(f"AUC: {metrics['auc']:.4f}  |  F1: {metrics['f1']:.4f}")
        return model, metrics


if __name__ == "__main__":
    # Run 1
    train({"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1})
    # Run 2 — different params so you get a comparison in MLflow UI
    train({"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05})