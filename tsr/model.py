"""CNN for 32x32 grayscale traffic sign images."""

from __future__ import annotations

import keras
from keras import layers

from tsr.data import IMAGE_SIZE, NUM_CLASSES


def build_augmentation() -> keras.Sequential:
    """Random geometric augmentation, active only during training.

    Matches the intent of the original ImageDataGenerator settings (which were
    configured but never actually used for training). No horizontal flips:
    flipping changes the meaning of many signs (e.g. "keep left" vs "keep right").
    """
    return keras.Sequential(
        [
            layers.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
            layers.RandomZoom(0.2, fill_mode="nearest"),
            layers.RandomRotation(10 / 360, fill_mode="nearest"),
        ],
        name="augmentation",
    )


def _conv_block(x, filters: int, kernel: int):
    x = layers.Conv2D(filters, kernel, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def build_model(
    num_classes: int = NUM_CLASSES,
    input_shape: tuple[int, int, int] = (IMAGE_SIZE, IMAGE_SIZE, 1),
    learning_rate: float = 1e-3,
    augment: bool = True,
) -> keras.Model:
    """Same spirit as the 2021 model (two conv stages + dense head), with
    batch norm, dropout in the conv stages and a third stage for capacity."""
    inputs = keras.Input(shape=input_shape, name="image")
    x = build_augmentation()(inputs) if augment else inputs
    for filters in (32, 64, 128):
        x = _conv_block(x, filters, 3)
        x = _conv_block(x, filters, 3)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = keras.Model(inputs, outputs, name="tsr_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
