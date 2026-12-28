"""
Deep Learning Model Definitions for Cat vs. Dog Classification.

Supports two architectures:
  1. 'custom_cnn' — Matches the draft presentation architecture:
     Input(128,128,3) -> 4x [Conv2D -> BatchNorm -> ReLU -> MaxPool] -> Flatten -> Dense -> Dropout -> Sigmoid
  2. 'mobilenetv2' — Optional transfer learning upgrade (Slide 12 roadmap) for >95% accuracy.
"""

from __future__ import annotations

from typing import Tuple

DEFAULT_IMG_SIZE: Tuple[int, int] = (128, 128)


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (128, 128, 3),
    learning_rate: float = 0.001,
    dropout_rate: float = 0.4,
    weight_decay: float = 1e-4,
):
    """Build and compile the custom CNN classifier using TensorFlow/Keras."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers

    l2 = regularizers.l2(weight_decay) if weight_decay > 0 else None

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            # Block 1
            layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            # Block 2
            layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            # Block 3
            layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            # Block 4
            layers.Conv2D(256, (3, 3), padding="same", kernel_regularizer=l2),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            # Classifier Head
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu", kernel_regularizer=l2),
            layers.Dropout(dropout_rate),
            layers.Dense(1, activation="sigmoid"),  # 0 = Cat, 1 = Dog
        ],
        name="CatVsDog_CustomCNN",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mobilenetv2(
    input_shape: Tuple[int, int, int] = (128, 128, 3),
    learning_rate: float = 0.0005,
    dropout_rate: float = 0.3,
):
    """Build a transfer-learning MobileNetV2 classifier for higher accuracy & edit robustness."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = layers.Rescaling(2.0, offset=-1.0)(inputs)  # [0, 1] -> [-1, 1]
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name="CatVsDog_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
