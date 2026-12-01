# Bundled dataset inventory

Inventory measured from the ZIP provided for this update:

| Split | Class folders | Image files |
|---|---:|---:|
| Train | 25 | 150 |
| Test | 25 | 127 |

Training folders contain 6 images per class. Test folders contain 5 or 6 images per class. This is a small sample, not a full benchmark dataset. The class folder names are the source of truth for class indices; the upgraded pipeline writes the exact sorted mapping to `artifacts/class_names.json` when training.

Do not report an accuracy number until the upgraded model has been trained and evaluated. The original saved model is retained in `legacy/` but is not assumed to have trustworthy class-index metadata or preprocessing compatibility.
