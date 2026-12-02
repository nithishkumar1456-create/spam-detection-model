"""Model evaluation utilities: classification metrics and confusion matrix plot."""

from pathlib import Path
from typing import Any

import matplotlib

# Use a non-interactive backend so image generation works headless and in Docker.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate a fitted classifier once on the held-out test set.

    Prints precision, recall, F1, and the confusion matrix, saves the confusion
    matrix plot to ``output_dir / 'confusion_matrix.png'``, and returns metrics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    y_pred = model.predict(X_test)

    precision = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    accuracy = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("\n=== Held-Out Test Set Evaluation ===")
    print(f"Precision (spam): {precision:.4f}")
    print(f"Recall    (spam): {recall:.4f}")
    print(f"F1 Score  (spam): {f1:.4f}")
    print(f"Accuracy        : {accuracy:.4f}")
    print("Confusion Matrix (rows=actual [ham, spam], cols=predicted [ham, spam]):")
    print(cm)

    # Save confusion matrix visualization as a PNG file.
    cm_path = output_dir / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Ham (0)", "Spam (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("SMS Spam Detector - Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix plot to {cm_path}")

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "confusion_matrix": cm.tolist(),
        "test_samples": int(len(y_test)),
    }
