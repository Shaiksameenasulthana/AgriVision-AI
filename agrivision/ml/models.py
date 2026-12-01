"""Model builders. All models accept RGB float images in [0, 255]."""
import tensorflow as tf
from tensorflow.keras import layers


def build_custom_cnn(num_classes: int, image_size: int = 224):
    inputs = tf.keras.Input((image_size, image_size, 3), name="leaf_image")
    x = layers.Rescaling(1.0 / 255, name="rescale")(inputs)
    x = tf.keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.08), layers.RandomZoom(0.10)], name="augmentation")(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="agri_custom_cnn")


def build_mobilenetv2(num_classes: int, image_size: int = 224, weights: str | None = "imagenet"):
    inputs = tf.keras.Input((image_size, image_size, 3), name="leaf_image")
    # MobileNetV2 expects values in [-1, 1]; normalization is embedded to avoid train/serve drift.
    x = layers.RandomFlip("horizontal", name="random_flip")(inputs)
    x = layers.RandomRotation(0.06, name="random_rotation")(x)
    x = layers.RandomZoom(0.08, name="random_zoom")(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1, name="mobilenet_preprocess")(x)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3), include_top=False,
        weights=weights, pooling="avg")
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="agri_mobilenetv2")
