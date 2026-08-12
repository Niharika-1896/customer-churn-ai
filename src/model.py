"""
model.py
--------
Defines the DNN architecture used for churn prediction.

ARCHITECTURE (kept intentionally small -- runs fine on CPU, no GPU needed):

    Input (46 features after preprocessing)
        -> Dense(64) -> ReLU -> Dropout(0.3)
        -> Dense(32) -> ReLU -> Dropout(0.2)
        -> Dense(16) -> ReLU
        -> Dense(1)  -> Sigmoid   (binary churn probability)

WHY THIS SHAPE:
- Two dropout layers (0.3, then 0.2) fight overfitting, which matters here
  because the dataset is small (~7000 rows) relative to a deep network.
- Layer sizes step down (64 -> 32 -> 16) instead of staying flat -- a common,
  practical pattern for tabular data that avoids an unnecessarily deep net.
- Sigmoid output + Binary Cross-Entropy loss because this is binary
  classification (churn / no churn).
- Adam optimizer: adaptive learning rate, converges reliably without manual
  tuning -- the practical default for this kind of tabular DNN.

This file is deliberately model-definition-only (no training loop) so a
future TabNet or Wide & Deep model could be added alongside it without
touching train.py's logic -- just swap which build_* function is called.
"""

from tensorflow import keras
from tensorflow.keras import layers


def build_dnn(input_dim: int) -> keras.Model:
    """Build and compile the churn-prediction DNN."""
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(16, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="churn_dnn",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


if __name__ == "__main__":
    # Quick sanity check: build a model with a dummy input size and print
    # the architecture summary.
    m = build_dnn(input_dim=46)
    m.summary()