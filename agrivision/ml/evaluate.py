"""Evaluate a saved model on the held-out test directory."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from agrivision.config import TEST_DIR, MODEL_PATH, CLASS_NAMES_PATH, IMAGE_SIZE, REPORTS_DIR


def main():
    if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError("Train a model first; artifacts are missing.")
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = json.loads(CLASS_NAMES_PATH.read_text())
    ds = tf.keras.utils.image_dataset_from_directory(TEST_DIR, image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=32, label_mode="int", shuffle=False)
    if ds.class_names != class_names: raise ValueError("Test class order does not match saved class map.")
    y_true = np.concatenate([y.numpy() for _, y in ds])
    probs = model.predict(ds, verbose=0); y_pred = probs.argmax(axis=1)
    output = {"accuracy": float(accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(), "class_names": class_names,
        "test_samples": len(y_true), "caveat": "This test split is small and appears curated; do not interpret as field accuracy."}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "evaluation.json").write_text(json.dumps(output, indent=2))
    print(f"Test accuracy: {output['accuracy']:.4f} ({len(y_true)} images)")

if __name__ == "__main__": main()
