"""Train, compare, tune, evaluate, and persist the SMS Spam classifier."""

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import get_dataset
from src.evaluate import evaluate_model

# Resolve artifact paths relative to the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "spam_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
RANDOM_STATE = 42


def build_candidate_specs() -> dict[str, dict[str, Any]]:
    """Define candidate classifiers and their GridSearchCV parameter grids."""
    shared_tfidf_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2],
        "tfidf__sublinear_tf": [False, True],
    }

    return {
        "logistic_regression": {
            "estimator": LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                **shared_tfidf_grid,
                "clf__C": [0.5, 1.0, 5.0, 10.0],
            },
        },
        "multinomial_nb": {
            "estimator": MultinomialNB(),
            "param_grid": {
                **shared_tfidf_grid,
                "clf__alpha": [0.1, 0.5, 1.0],
            },
        },
        "linear_svm": {
            "estimator": LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                **shared_tfidf_grid,
                "clf__C": [0.1, 0.5, 1.0, 5.0],
            },
        },
    }


def make_pipeline(classifier: Any) -> Pipeline:
    """Create a TF-IDF (unigrams + bigrams) -> classifier Pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", classifier),
        ]
    )


def train_and_evaluate() -> dict[str, Any]:
    """Run the full ML training workflow without test-set leakage."""
    df = get_dataset()

    # Stratified 80/20 split; test set stays untouched until final evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["target"],
        test_size=0.2,
        stratify=df["target"],
        random_state=RANDOM_STATE,
    )
    print(f"\nTrain samples: {len(X_train)} | Test samples: {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidate_specs()

    # Step 1: 5-fold cross-validation comparison on the training split only.
    print("\n=== 5-Fold Cross-Validation Comparison (Train Split Only) ===")
    cv_results: dict[str, dict[str, float]] = {}
    for name, spec in candidates.items():
        pipeline = make_pipeline(spec["estimator"])
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "precision", "recall"],
            n_jobs=-1,
        )
        mean_f1 = float(scores["test_f1"].mean())
        std_f1 = float(scores["test_f1"].std())
        mean_precision = float(scores["test_precision"].mean())
        mean_recall = float(scores["test_recall"].mean())

        cv_results[name] = {
            "cv_f1_mean": round(mean_f1, 4),
            "cv_f1_std": round(std_f1, 4),
            "cv_precision_mean": round(mean_precision, 4),
            "cv_recall_mean": round(mean_recall, 4),
        }
        print(
            f"- {name:20s} | F1: {mean_f1:.4f} (+/- {std_f1:.4f}) "
            f"| Precision: {mean_precision:.4f} | Recall: {mean_recall:.4f}"
        )

    best_name = max(cv_results, key=lambda key: cv_results[key]["cv_f1_mean"])
    print(f"\nBest baseline model by 5-fold CV F1: {best_name}")

    # Step 2: Hyperparameter tuning of the winning model using GridSearchCV on train only.
    best_spec = candidates[best_name]
    search = GridSearchCV(
        estimator=make_pipeline(best_spec["estimator"]),
        param_grid=best_spec["param_grid"],
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    final_model: Any = search.best_estimator_
    print(f"Best GridSearchCV F1: {search.best_score_:.4f}")
    print(f"Best parameters: {search.best_params_}")

    # Ensure the persisted model supports predict_proba() for the REST API.
    calibrated = False
    if not hasattr(final_model, "predict_proba"):
        print("Wrapping tuned model in CalibratedClassifierCV for probability outputs...")
        final_model = CalibratedClassifierCV(final_model, cv=cv, method="sigmoid")
        final_model.fit(X_train, y_train)
        calibrated = True

    # Step 3: Evaluate once on the held-out test set.
    test_metrics = evaluate_model(final_model, X_test, y_test, output_dir=MODELS_DIR)

    # Persist the trained pipeline and metrics JSON.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    print(f"Saved trained model pipeline to {MODEL_PATH}")

    # Convert any tuple values in best_params_ (like ngram_range) to lists for JSON.
    serializable_params = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in search.best_params_.items()
    }
    metrics_payload = {
        "dataset": {
            "total_cleaned_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "ham_count": int((df["target"] == 0).sum()),
            "spam_count": int((df["target"] == 1).sum()),
        },
        "cv_comparison": cv_results,
        "selected_model": best_name,
        "probability_calibrated": calibrated,
        "best_cv_f1": round(float(search.best_score_), 4),
        "best_params": serializable_params,
        "test_metrics": test_metrics,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved metrics report to {METRICS_PATH}")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
