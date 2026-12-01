"""Train a custom CNN or MobileNetV2 transfer-learning model."""
import argparse, json
from pathlib import Path
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
from agrivision.config import TRAIN_DIR, TEST_DIR, IMAGE_SIZE, ARTIFACTS_DIR, REPORTS_DIR
from agrivision.ml.data import load_datasets
from agrivision.ml.models import build_custom_cnn, build_mobilenetv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["custom", "mobilenetv2"], default="mobilenetv2")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--fine-tune-layers", type=int, default=30,
                        help="Unfreeze this many final MobileNetV2 layers for low-LR fine tuning; 0 disables.")
    parser.add_argument("--no-imagenet-weights", action="store_true",
                        help="Do not download pretrained weights (use random initialization).")
    args = parser.parse_args()
    if args.epochs < 1: parser.error("--epochs must be >= 1")

    train_ds, val_ds, test_ds, class_names = load_datasets(
        args.train_dir, args.test_dir, args.image_size, args.batch_size)
    if len(class_names) < 2: raise ValueError("At least two class folders are required.")

    if args.model == "custom":
        model = build_custom_cnn(len(class_names), args.image_size)
    else:
        model = build_mobilenetv2(len(class_names), args.image_size,
                                  weights=None if args.no_imagenet_weights else "imagenet")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ARTIFACTS_DIR / "best_model.keras", monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    history_data = dict(history.history)
    if args.model == "mobilenetv2" and args.fine_tune_layers > 0 and not args.no_imagenet_weights:
        backbone = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
        backbone.trainable = True
        for layer in backbone.layers[:-args.fine_tune_layers]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        fine_history = model.fit(train_ds, validation_data=val_ds,
            epochs=args.epochs + 5, initial_epoch=args.epochs,
            callbacks=callbacks)
        for key, values in fine_history.history.items():
            history_data.setdefault(key, []).extend(values)
    best = tf.keras.models.load_model(ARTIFACTS_DIR / "best_model.keras")
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    probabilities = best.predict(test_ds, verbose=0)
    y_pred = probabilities.argmax(axis=1)
    report = classification_report(y_true, y_pred, labels=range(len(class_names)),
                                   target_names=class_names, output_dict=True, zero_division=0)
    metrics = {"accuracy": float(accuracy_score(y_true, y_pred)),
               "classification_report": report,
               "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
               "class_names": class_names,
               "model": args.model,
               "image_size": args.image_size,
               "test_samples": int(len(y_true)),
               "note": "Metrics apply only to this supplied test split; field performance is not established."}
    (ARTIFACTS_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2))
    (REPORTS_DIR / "evaluation.json").write_text(json.dumps(metrics, indent=2))
    (REPORTS_DIR / "training_history.json").write_text(json.dumps(history_data, indent=2))
    print(json.dumps({"test_accuracy": metrics["accuracy"], "test_samples": len(y_true)}, indent=2))

if __name__ == "__main__": main()
