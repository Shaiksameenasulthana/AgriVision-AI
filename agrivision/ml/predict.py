"""Reusable inference and Grad-CAM utilities."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image


def load_class_names(path: Path):
    if not path.exists(): raise FileNotFoundError(f"Class map not found: {path}. Train the model first.")
    return json.loads(path.read_text())


def prepare_image(image: Image.Image, image_size: int = 224):
    image = image.convert("RGB").resize((image_size, image_size))
    return np.asarray(image, dtype=np.float32)[None, ...]


def predict_image(model, image: Image.Image, class_names: list[str], image_size: int = 224,
                  confidence_threshold: float = 0.60):
    probabilities = model.predict(prepare_image(image, image_size), verbose=0)[0]
    order = np.argsort(probabilities)[::-1][:3]
    confidence = float(probabilities[order[0]])
    return {
        "predicted_class": class_names[int(order[0])] if confidence >= confidence_threshold else "Uncertain",
        "top_class": class_names[int(order[0])],
        "confidence": confidence,
        "is_confident": confidence >= confidence_threshold,
        "top_predictions": [{"class_name": class_names[int(i)], "confidence": float(probabilities[i])} for i in order],
    }


def make_gradcam(model, image: Image.Image, image_size: int = 224):
    """Return normalized Grad-CAM heatmap. Requires a convolutional layer in model."""
    conv_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
    target = conv_layers[-1] if conv_layers else None
    if target is None:
        candidates = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]
        if not candidates: raise ValueError("No convolutional layer found for Grad-CAM.")
        target_layer = candidates[-1]
        grad_model = tf.keras.Model(model.inputs, [target_layer.output, model.output])
    else:
        # For MobileNetV2, use the final convolutional feature map inside the backbone.
        inner_convs = [layer for layer in target.layers if isinstance(layer, tf.keras.layers.Conv2D)]
        if not inner_convs: raise ValueError("Backbone has no convolutional layer.")
        feature_model = tf.keras.Model(target.input, [inner_convs[-1].output, target.output])
        x = tf.convert_to_tensor(prepare_image(image, image_size))
        # Replay preprocessing/augmentation layers in inference mode before the backbone.
        for preprocessing_layer in model.layers[1:model.layers.index(target) + 1]:
            x = preprocessing_layer(x, training=False)
        with tf.GradientTape() as tape:
            features, pooled = feature_model(x, training=False)
            # Continue through classifier head using the backbone pooled output.
            head = model.layers[-2:]
            preds = pooled
            for layer in head: preds = layer(preds, training=False)
            class_index = tf.argmax(preds[0])
            loss = preds[:, class_index]
        grads = tape.gradient(loss, features)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.reduce_sum(weights * features, axis=-1)[0]
        cam = tf.maximum(cam, 0)
        return (cam / (tf.reduce_max(cam) + 1e-8)).numpy()

    x = tf.convert_to_tensor(prepare_image(image, image_size))
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(x, training=False)
        class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]
    grads = tape.gradient(loss, conv_output)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.reduce_sum(weights * conv_output, axis=-1)[0]
    cam = tf.maximum(cam, 0)
    return (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
