"""
Multi-format model training pipeline.
Trains separate XGBoost and Logistic Regression models per cricket format
using Cricsheet ball-by-ball data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from chaseiq.config import (
    CricketFormat,
    LEGACY_IPL_DATA_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    get_model_dir,
)
from chaseiq.data import load_match_data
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
    parser = argparse.ArgumentParser(description="Train ChaseIQ prediction models.")
    parser.add_argument(
        "--format", type=str, default="T20",
        choices=["T20", "ODI", "Test", "legacy"],
        help="Cricket format to train for, or 'legacy' for IPL.csv"
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--ipl-path", type=Path, default=LEGACY_IPL_DATA_PATH,
        help="Path to legacy IPL.csv (only used with --format legacy)"
    )
    parser.add_argument("--force-download", action="store_true", help="Force re-download Cricsheet data")
    return parser.parse_args()


def train_models(
    fmt: str = "T20",
    test_size: float = 0.2,
    ipl_path: Path | None = None,
    force_download: bool = False,
) -> dict[str, object]:
    """Train models for a specific format."""

    use_legacy = fmt.lower() == "legacy"

    if use_legacy:
        logger.info("Training with legacy IPL.csv data ...")
        raw_df = pd.read_csv(ipl_path or LEGACY_IPL_DATA_PATH, low_memory=False)
        cricket_fmt = CricketFormat.T20
        model_dir = MODELS_DIR  # Legacy path
    else:
        cricket_fmt = CricketFormat(fmt)
        logger.info("Training %s model with Cricsheet data ...", cricket_fmt.value)
        raw_df = load_match_data(cricket_fmt, force_rebuild=force_download)
        model_dir = get_model_dir(cricket_fmt)

    package = build_training_frame(raw_df, fmt=cricket_fmt, use_legacy=use_legacy)
    dataset = package.dataset

    logger.info("Training dataset: %d rows, %d features", len(dataset), len(package.numeric_features) + len(package.categorical_features))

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

    # Logistic Regression
    logistic_model = build_logistic_pipeline(package.numeric_features, package.categorical_features)
    logistic_model.fit(x_train, y_train)
    logistic_metrics = evaluate_classifier(logistic_model, x_test, y_test)
    models.append(ModelArtifacts(
        name="logistic_regression",
        model=logistic_model,
        metrics=logistic_metrics,
        feature_columns=feature_columns,
    ))
    logger.info("Logistic Regression metrics: %s", logistic_metrics)

    # XGBoost
    try:
        xgb_params = _get_xgb_params(cricket_fmt)
        xgb_model = build_xgboost_pipeline(
            package.numeric_features, package.categorical_features, **xgb_params
        )
        xgb_model.fit(x_train, y_train)
        xgb_metrics = evaluate_classifier(xgb_model, x_test, y_test)
        models.append(ModelArtifacts(
            name="xgboost",
            model=xgb_model,
            metrics=xgb_metrics,
            feature_columns=feature_columns,
        ))
        logger.info("XGBoost metrics: %s", xgb_metrics)
    except ImportError as exc:
        logger.warning("Skipping XGBoost: %s", exc)

    best_model = select_best_model(models)
    _save_artifacts(best_model, models, model_dir, fmt)

    return {
        "format": fmt,
        "best_model": best_model.name,
        "metrics": {model.name: model.metrics for model in models},
        "feature_columns": feature_columns,
        "rows_used": int(len(dataset)),
    }


def _get_xgb_params(fmt: CricketFormat) -> dict:
    """Format-specific XGBoost hyperparameters."""
    if fmt == CricketFormat.T20:
        return {"n_estimators": 350, "max_depth": 5, "learning_rate": 0.05}
    elif fmt == CricketFormat.ODI:
        return {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.04}
    elif fmt == CricketFormat.TEST:
        return {"n_estimators": 300, "max_depth": 7, "learning_rate": 0.03}
    return {}


def _save_artifacts(
    best_model: ModelArtifacts,
    models: list[ModelArtifacts],
    model_dir: Path,
    fmt: str,
) -> None:
    ensure_dir(model_dir)
    ensure_dir(REPORTS_DIR)

    save_joblib(best_model.model, model_dir / "best_model.joblib")
    for model in models:
        save_joblib(model.model, model_dir / f"{model.name}.joblib")

    metadata = {
        "format": fmt,
        "best_model_name": best_model.name,
        "metrics": {model.name: model.metrics for model in models},
        "feature_columns": best_model.feature_columns,
    }
    save_json(metadata, model_dir / "best_model_metadata.json")
    save_json(metadata, REPORTS_DIR / f"training_report_{fmt.lower()}.json")


def main() -> None:
    args = parse_args()
    summary = train_models(
        fmt=args.format,
        test_size=args.test_size,
        ipl_path=args.ipl_path,
        force_download=args.force_download,
    )
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
