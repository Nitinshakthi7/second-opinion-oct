import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def evaluate_predictions(y_true, y_pred, class_names):
    """Evaluate model predictions."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError("Labels and predictions must have equal lengths.")

    labels = list(range(len(class_names)))

    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=labels,
            average="macro", zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ),
        "report": classification_report(
            y_true, y_pred, labels=labels,
            target_names=class_names,
            zero_division=0
        )
    }

    return results


if __name__ == "__main__":
    # Sample predictions for testing only
    classes = ["CNV", "DME", "DRUSEN", "NORMAL"]
    actual = [0, 1, 2, 3, 0, 1, 2, 3]
    predicted = [0, 1, 2, 3, 0, 2, 2, 3]

    results = evaluate_predictions(actual, predicted, classes)

    print("Accuracy:", round(results["accuracy"], 4))
    print("Macro-F1:", round(results["macro_f1"], 4))
    print("\nConfusion Matrix:")
    print(results["confusion_matrix"])
    print("\nClassification Report:")
    print(results["report"])

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)

    plt.show()


# Test visualization using sample predictions
if __name__ == "__main__":
    plot_confusion_matrix(actual, predicted, classes)

def find_errors(y_true, y_pred, class_names):
    """Find incorrect predictions."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    errors = []

    for i in range(len(y_true)):
        if y_true[i] != y_pred[i]:
            errors.append({
                "image_index": i,
                "actual": class_names[int(y_true[i])],
                "predicted": class_names[int(y_pred[i])]
            })

    return errors


if __name__ == "__main__":
    errors = find_errors(actual, predicted, classes)

    print("\nMisclassified Images:")
    for error in errors:
        print(error)
