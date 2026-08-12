"""
train.py
--------
End-to-end training script. Run this ONCE (or whenever you want to retrain).
It loads the data, cleans it, encodes it, trains the DNN, evaluates it
properly, saves plots, and saves the trained model + preprocessor to disk.

app.py NEVER trains -- it only loads what this script saves.

Run from the project root:
    python src/train.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no GUI needed, just save PNGs
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from preprocessing import (
    load_data, clean_data, split_data, fit_and_save_preprocessor,
)
from model import build_dnn

MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
RISK_LOW_MAX = 0.30
RISK_MEDIUM_MAX = 0.60


def get_class_weights(y_train) -> dict:
    """
    The dataset is imbalanced (~26% churn). Without correcting for this,
    the model can get high accuracy just by predicting "No churn" for
    everyone -- which is exactly the outcome we can't afford, since missing
    an at-risk customer (a false negative) is the costly mistake here.
    class_weight tells Keras to penalize mistakes on the minority (churn)
    class more heavily during training.
    """
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return dict(zip(classes, weights))


def plot_training_curves(history, outputs_dir: str = OUTPUTS_DIR):
    os.makedirs(outputs_dir, exist_ok=True)

    plt.figure()
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(outputs_dir, "loss_curve.png"))
    plt.close()

    plt.figure()
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(os.path.join(outputs_dir, "accuracy_curve.png"))
    plt.close()


def plot_roc_curve(y_test, y_prob, outputs_dir: str = OUTPUTS_DIR):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(os.path.join(outputs_dir, "roc_curve.png"))
    plt.close()


def plot_confusion_matrix(y_test, y_pred, outputs_dir: str = OUTPUTS_DIR):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(outputs_dir, "confusion_matrix.png"))
    plt.close()


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Compute the full metric suite. Accuracy alone is misleading here: a
    model that always predicts "No churn" would score ~73% accuracy while
    catching zero at-risk customers. Recall on the churn class matters most
    for the business, because a missed churner (false negative) is the
    expensive mistake -- a false alarm just costs one unnecessary retention
    offer.
    """
    y_prob = model.predict(X_test).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }

    print("\n--- Test Set Evaluation ---")
    for name, value in metrics.items():
        print(f"{name:>10}: {value:.4f}")

    plot_roc_curve(y_test, y_prob, OUTPUTS_DIR)
    plot_confusion_matrix(y_test, y_pred, OUTPUTS_DIR)

    return metrics


def main():
    print("Loading and cleaning data...")
    df = load_data()
    df = clean_data(df)

    print("\nSplitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    print("\nFitting preprocessor...")
    preprocessor = fit_and_save_preprocessor(X_train, MODELS_DIR)
    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    print(f"\nTraining DNN (input_dim={X_train_t.shape[1]})...")
    model = build_dnn(input_dim=X_train_t.shape[1])
    model.summary()

    class_weights = get_class_weights(y_train)
    print(f"Class weights (imbalance correction): {class_weights}")

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )

    history = model.fit(
        X_train_t, y_train,
        validation_data=(X_val_t, y_val),
        epochs=100,
        batch_size=32,
        class_weight=class_weights,
        callbacks=[early_stop],
        verbose=2,
    )

    plot_training_curves(history, OUTPUTS_DIR)
    metrics = evaluate_model(model, X_test_t, y_test)

    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(os.path.join(MODELS_DIR, "churn_dnn.keras"))
    print(f"\nSaved model to {MODELS_DIR}/churn_dnn.keras")
    print(f"Plots saved to {OUTPUTS_DIR}/ (loss_curve, accuracy_curve, roc_curve, confusion_matrix)")

    print("\nDone. Model, preprocessor, and evaluation plots are ready for app.py.")
    return metrics


if __name__ == "__main__":
    main()