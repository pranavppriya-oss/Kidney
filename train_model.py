"""Train and evaluate CKD classification pipelines and save the best model."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "chronic-kidney-disease-kaggle-main" / "data" / "input" / "kidney_disease.csv"
MODELS_DIR = BASE_DIR / "models"
PIPELINE_PATH = MODELS_DIR / "ckd_pipeline.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"

NUMERIC_FEATURES = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wc",
    "rc",
]

CATEGORICAL_FEATURES = [
    "rbc",
    "pc",
    "pcc",
    "ba",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "age": "Age (years)",
    "bp": "Blood Pressure (mm/Hg)",
    "sg": "Specific Gravity",
    "al": "Albumin (0-5)",
    "su": "Sugar (0-5)",
    "rbc": "Red Blood Cells (Urine)",
    "pc": "Pus Cell",
    "pcc": "Pus Cell Clumps",
    "ba": "Bacteria",
    "bgr": "Blood Glucose Random (mg/dL)",
    "bu": "Blood Urea (mg/dL)",
    "sc": "Serum Creatinine (mg/dL)",
    "sod": "Sodium (mEq/L)",
    "pot": "Potassium (mEq/L)",
    "hemo": "Hemoglobin (g/dL)",
    "pcv": "Packed Cell Volume (%)",
    "wc": "White Blood Cell Count (/cumm)",
    "rc": "Red Blood Cell Count (millions/cmm)",
    "htn": "Hypertension",
    "dm": "Diabetes Mellitus",
    "cad": "Coronary Artery Disease",
    "appet": "Appetite",
    "pe": "Pedal Edema",
    "ane": "Anemia",
}

RANDOM_STATE = 42


def load_and_clean_data(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load the CKD CSV, clean messy strings/missing values, and encode target labels."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CKD dataset not found at '{csv_path}'. "
            "Ensure 'chronic-kidney-disease-kaggle-main/data/input/kidney_disease.csv' "
            "is present in the project root."
        )

    raw_df = pd.read_csv(csv_path)
    df = raw_df.copy()

    if "id" in df.columns:
        df = df.drop(columns=["id"])

    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = (
                df[col]
                .astype("string")
                .str.replace(r"[\t\r\n]+", "", regex=True)
                .str.strip()
                .replace({"?": pd.NA, "": pd.NA, "nan": pd.NA, "None": pd.NA})
            )

    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype("object").where(df[col].notna(), np.nan)
            df[col] = df[col].map(lambda v: v.lower() if isinstance(v, str) else v)

    if "classification" not in df.columns:
        raise ValueError("Dataset is missing the required 'classification' target column.")

    target_clean = df["classification"].astype(str).str.strip().str.lower()
    target_map = {"ckd": 1, "notckd": 0}
    unknown_labels = set(target_clean.unique()) - set(target_map.keys())
    if unknown_labels:
        raise ValueError(f"Unexpected target labels encountered: {unknown_labels}")

    y = target_clean.map(target_map).astype(int)
    X = df[ALL_FEATURES].copy()

    logger.info(
        "Loaded %d rows (%d CKD positive, %d not-CKD) across %d clinical features.",
        len(df),
        int((y == 1).sum()),
        int((y == 0).sum()),
        len(ALL_FEATURES),
    )
    return X, y, df


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Create a ColumnTransformer with median/mode imputation and optional scaling."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_candidate_models() -> dict[str, Pipeline]:
    """Return candidate scikit-learn classification pipelines."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=6,
                        min_samples_leaf=4,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def aggregate_feature_importances(pipeline: Pipeline) -> dict[str, float]:
    """Map transformed pipeline coefficients/importances back to the 24 raw features."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        raw_weights = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        raw_weights = np.abs(np.asarray(classifier.coef_, dtype=float).ravel())
    else:
        return {feat: 0.0 for feat in ALL_FEATURES}

    transformed_names = preprocessor.get_feature_names_out()
    aggregated = {feat: 0.0 for feat in ALL_FEATURES}

    for name, weight in zip(transformed_names, raw_weights):
        if name.startswith("num__"):
            feat = name[len("num__"):]
            if feat in aggregated:
                aggregated[feat] += float(weight)
        elif name.startswith("cat__"):
            rest = name[len("cat__"):]
            for cat_feat in CATEGORICAL_FEATURES:
                if rest.startswith(f"{cat_feat}_"):
                    aggregated[cat_feat] += float(weight)
                    break

    total = sum(aggregated.values())
    if total > 0:
        aggregated = {k: round(v / total, 6) for k, v in aggregated.items()}
    return aggregated


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, Pipeline, list[dict[str, Any]]]:
    """Cross-validate and test all candidate pipelines, returning the best model."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    candidates = build_candidate_models()
    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, pipeline in candidates.items():
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )

        pipeline.fit(X_train, y_train)
        fitted_pipelines[model_name] = pipeline

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred).tolist()

        record = {
            "model": model_name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "cv_precision_mean": round(float(np.mean(cv_scores["test_precision"])), 4),
            "cv_recall_mean": round(float(np.mean(cv_scores["test_recall"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "confusion_matrix": cm,
        }
        results.append(record)

        logger.info(
            "%s | Test Acc=%.4f Prec=%.4f Rec=%.4f F1=%.4f AUC=%.4f | CV F1=%.4f (+/-%.4f) CV AUC=%.4f",
            model_name,
            record["accuracy"],
            record["precision"],
            record["recall"],
            record["f1_score"],
            record["roc_auc"],
            record["cv_f1_mean"],
            record["cv_f1_std"],
            record["cv_roc_auc_mean"],
        )

    # Select best model primarily by CV F1-score, then CV ROC-AUC, then test F1 & test ROC-AUC
    best_record = max(
        results,
        key=lambda r: (
            r["cv_f1_mean"],
            r["cv_roc_auc_mean"],
            r["f1_score"],
            r["roc_auc"],
        ),
    )
    best_name = best_record["model"]
    best_pipeline = fitted_pipelines[best_name]
    logger.info("Selected best model: %s", best_name)
    return best_name, best_pipeline, results


def build_dataset_summary(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Compute dataset summary statistics for metadata and UI analytics."""
    missing_counts = {col: int(X[col].isna().sum()) for col in ALL_FEATURES}
    numeric_stats = {}
    for col in NUMERIC_FEATURES:
        series = X[col].dropna()
        ckd_vals = X.loc[y == 1, col].dropna()
        healthy_vals = X.loc[y == 0, col].dropna()
        numeric_stats[col] = {
            "min": round(float(series.min()), 3),
            "median": round(float(series.median()), 3),
            "mean": round(float(series.mean()), 3),
            "max": round(float(series.max()), 3),
            "ckd_median": round(float(ckd_vals.median()), 3),
            "notckd_median": round(float(healthy_vals.median()), 3),
        }

    categorical_modes = {}
    categorical_notckd_modes = {}
    categorical_ckd_modes = {}
    categorical_options = {}
    for col in CATEGORICAL_FEATURES:
        series = X[col].dropna()
        categorical_modes[col] = str(series.mode().iloc[0])
        categorical_notckd_modes[col] = str(X.loc[y == 0, col].dropna().mode().iloc[0])
        categorical_ckd_modes[col] = str(X.loc[y == 1, col].dropna().mode().iloc[0])
        categorical_options[col] = sorted(series.unique().tolist())

    return {
        "total_rows": int(len(X)),
        "total_features": len(ALL_FEATURES),
        "ckd_count": int((y == 1).sum()),
        "notckd_count": int((y == 0).sum()),
        "missing_counts": missing_counts,
        "numeric_stats": numeric_stats,
        "categorical_modes": categorical_modes,
        "categorical_notckd_modes": categorical_notckd_modes,
        "categorical_ckd_modes": categorical_ckd_modes,
        "categorical_options": categorical_options,
    }


def main() -> None:
    """Run data cleaning, model training/evaluation, and artifact persistence."""
    X, y, _ = load_and_clean_data(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    best_name, best_pipeline, model_results = evaluate_models(
        X_train, X_test, y_train, y_test
    )

    # Refit best pipeline on full dataset or keep train-fitted?
    # Keep train-fitted for strict correspondence with reported test metrics,
    # or also record full-dataset summary metadata. Keeping train-fitted ensures
    # test metrics match the exact serialized artifact.
    feature_importances = aggregate_feature_importances(best_pipeline)
    dataset_summary = build_dataset_summary(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    artifact = {
        "pipeline": best_pipeline,
        "best_model_name": best_name,
        "all_features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_labels": FEATURE_LABELS,
        "feature_importances": feature_importances,
        "dataset_summary": dataset_summary,
        "target_mapping": {"notckd": 0, "ckd": 1},
    }
    joblib.dump(artifact, PIPELINE_PATH)

    metrics_payload = {
        "best_model": best_name,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "cv_folds": 5,
            "random_state": RANDOM_STATE,
        },
        "models": model_results,
        "feature_importances": feature_importances,
        "dataset_summary": dataset_summary,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    logger.info("Saved pipeline artifact to %s", PIPELINE_PATH)
    logger.info("Saved evaluation metrics to %s", METRICS_PATH)


if __name__ == "__main__":
    main()
