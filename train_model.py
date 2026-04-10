from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from chaseiq.config import IPL_DATA_PATH, MODELS_DIR, REPORTS_DIR
from chaseiq.data import load_ipl_data
from chaseiq.modeling import (
    ModelArtifacts,
    build_logistic_pipeline,
    build_xgboost_pipeline,
    evaluate_classifier,
    select_best_model,
)
from chaseiq.utils import ensure_dir, get_logger, save_joblib, save_json
from feature_engineering import build_training_frame


logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ChaseIQ live win prediction models.")
    parser.add_argument("--ipl-path", type=Path, default=IPL_DATA_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def train_models(ipl_path: Path, test_size: float) -> dict[str, object]:
    raw_df = load_ipl_data(ipl_path)
    package = build_training_frame(raw_df)
    dataset = package.dataset

    feature_columns = package.numeric_features + package.categorical_features
    x = dataset[feature_columns]
    y = dataset["is_chasing_win"]
    groups = dataset["match_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train_idx, test_idx = next(splitter.split(x, y, groups=groups))

    x_train = x.iloc[train_idx]
    x_test = x.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    models: list[ModelArtifacts] = []

    logistic_model = build_logistic_pipeline(package.numeric_features, package.categorical_features)
    logistic_model.fit(x_train, y_train)
    logistic_metrics = evaluate_classifier(logistic_model, x_test, y_test)
    models.append(
        ModelArtifacts(
            name="logistic_regression",
            model=logistic_model,
            metrics=logistic_metrics,
            feature_columns=feature_columns,
        )
    )
    logger.info("Logistic Regression metrics: %s", logistic_metrics)

    try:
        xgb_model = build_xgboost_pipeline(package.numeric_features, package.categorical_features)
        xgb_model.fit(x_train, y_train)
        xgb_metrics = evaluate_classifier(xgb_model, x_test, y_test)
        models.append(
            ModelArtifacts(
                name="xgboost",
                model=xgb_model,
                metrics=xgb_metrics,
                feature_columns=feature_columns,
            )
        )
        logger.info("XGBoost metrics: %s", xgb_metrics)
    except ImportError as exc:
        logger.warning("Skipping advanced model: %s", exc)

    best_model = select_best_model(models)
    save_artifacts(best_model, models, ipl_path)

    return {
        "best_model": best_model.name,
        "metrics": {model.name: model.metrics for model in models},
        "feature_columns": feature_columns,
        "rows_used": int(len(dataset)),
    }


def save_artifacts(best_model: ModelArtifacts, models: list[ModelArtifacts], ipl_path: Path) -> None:
    ensure_dir(MODELS_DIR)
    ensure_dir(REPORTS_DIR)

    save_joblib(best_model.model, MODELS_DIR / "best_model.joblib")
    for model in models:
        save_joblib(model.model, MODELS_DIR / f"{model.name}.joblib")

    metadata = {
        "best_model_name": best_model.name,
        "metrics": {model.name: model.metrics for model in models},
        "feature_columns": best_model.feature_columns,
        "training_data_path": str(ipl_path),
    }
    save_json(metadata, MODELS_DIR / "best_model_metadata.json")
    save_json(metadata, REPORTS_DIR / "training_report.json")


def main() -> None:
    args = parse_args()
    summary = train_models(args.ipl_path, args.test_size)
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
