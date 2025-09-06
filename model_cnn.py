from __future__ import annotations
import tensorflow as tf
from keras import layers, models, optimizers

def build_cnn(input_shape, num_classes: int) -> tf.keras.Model:
    inputs = layers.Input(shape=input_shape)


    x = layers.Conv2D(32, 3, padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Dropout(0.15)(x)


    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Dropout(0.15)(x)


    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Dropout(0.2)(x)


    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)


    outputs = layers.Dense(num_classes, activation="softmax")(x)


    model = models.Model(inputs, outputs, name="cnn_mels")
    model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
    )
    return model