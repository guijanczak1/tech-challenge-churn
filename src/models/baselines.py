import logging
import mlflow
import mlflow.sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score,
)
from src.config.settings import SEED, MLFLOW_EXPERIMENT
from src.features.preprocessing import build_preprocessor

logger = logging.getLogger(__name__)


def compute_metrics(model, X, y) -> dict:
    y_pred = model.predict(X)
    y_proba = (
        model.predict_proba(X)[:, 1]
        if hasattr(model, "predict_proba")
        else y_pred.astype(float)
    )
    return {
        "roc_auc":   round(roc_auc_score(y, y_proba), 4),
        "pr_auc":    round(average_precision_score(y, y_proba), 4),
        "f1":        round(f1_score(y, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y, y_pred, zero_division=0), 4),
    }


def train_baseline(name, classifier, X_train, y_train, X_test, y_test, params=None):
    preprocessor = build_preprocessor(X_train)
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    logger.info("Treinando baseline: %s", name)
    pipeline.fit(X_train, y_train)
    metrics = compute_metrics(pipeline, X_test, y_test)

    

    with mlflow.start_run(run_name=name):
        mlflow.set_tag("model_type", "baseline")
        if params:
            mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, name="model")

    logger.info("%s | métricas: %s", name, metrics)
    return pipeline, metrics


def run_all_baselines(X_train, y_train, X_test, y_test) -> dict:
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    candidates = {
        "DummyClassifier": (
            DummyClassifier(strategy="most_frequent", random_state=SEED),
            {"strategy": "most_frequent"},
        ),
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            {"max_iter": 2000, "class_weight": "balanced"},
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED),
            {"n_estimators": 200, "class_weight": "balanced"},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=SEED),
            {"n_estimators": 200, "learning_rate": 0.05},
        ),
    }

    results = {}
    for name, (clf, params) in candidates.items():
        model, metrics = train_baseline(
            name, clf, X_train, y_train, X_test, y_test, params
        )
        results[name] = {"model": model, "metrics": metrics}

    return results