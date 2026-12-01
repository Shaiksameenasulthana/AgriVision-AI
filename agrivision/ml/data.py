"""Dataset loading with deterministic validation split and shared preprocessing."""
from pathlib import Path
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def load_datasets(train_dir: Path, test_dir: Path, image_size: int = 224,
                  batch_size: int = 32, seed: int = 42):
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"Expected both dataset folders: {train_dir} and {test_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=(image_size, image_size), batch_size=batch_size,
        label_mode="int", validation_split=0.2, subset="training", seed=seed)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=(image_size, image_size), batch_size=batch_size,
        label_mode="int", validation_split=0.2, subset="validation", seed=seed)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=(image_size, image_size), batch_size=batch_size,
        label_mode="int", shuffle=False)

    class_names = train_ds.class_names
    if test_ds.class_names != class_names:
        raise ValueError("Train and test class folders differ. Ensure class names match exactly.")

    # Keep image tensors in [0, 255]. Model contains the single normalization layer.
    train_ds = train_ds.cache().shuffle(512, seed=seed).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names
