
# AgriVision AI — Plant Leaf Disease Detection

An upgraded, portfolio-oriented version of the original CNN leaf-disease project. It preserves the original project and dataset while adding a reproducible training pipeline, transfer learning, evaluation reports, Grad-CAM explainability, a FastAPI inference service, SQLite prediction history, tests, and Docker support.

> **Important limitation:** the ZIP's included dataset is a small sample (150 training images and 127 test images across 25 class folders). It is suitable for code validation and demonstration, not for claiming reliable real-world agricultural performance. The project does not include a newly trained model. Train one locally before using the API. Predictions are experimental and are not agricultural diagnoses.

## What changed

- Replaced machine-specific Windows paths and deprecated `fit_generator` usage.
- Removed the training-vs-inference pixel scaling mismatch by embedding preprocessing in each model.
- Created deterministic train/validation/test loading. The supplied `dataset/test` is held out from fitting and used only for final evaluation.
- Added a custom CNN baseline and MobileNetV2 transfer-learning option, with training-only augmentation and optional low-learning-rate fine-tuning.
- Added early stopping, best-model checkpointing and learning-rate reduction.
- Added accuracy, per-class precision/recall/F1, classification report and confusion matrix output.
- Added confidence thresholding (`Uncertain` result) and top-three predictions.
- Added Grad-CAM endpoint for a coarse visual explanation.
- Added FastAPI endpoints, a minimal upload page, SQLite prediction history, tests and Dockerfile.
- Kept the original scripts, model architecture, weights and sample prediction images in `legacy/` for reference. The legacy H5 model is not automatically used by the new API because its preprocessing and class-order metadata are not sufficiently reliable.

## Repository layout

```text
agrivision/
  api/main.py              FastAPI app and upload UI
  config.py                paths and environment configuration
  db/history.py            SQLite prediction history
  ml/data.py               dataset loading and split
  ml/models.py             custom CNN and MobileNetV2 builders
  ml/train.py              training CLI
  ml/evaluate.py           held-out evaluation CLI
  ml/predict.py            shared inference and Grad-CAM
artifacts/                 trained model and class mapping (generated)
dataset/train/             supplied sample training images
dataset/test/              supplied sample test images
legacy/                    original scripts, JSON architecture and H5 weights
reports/                   generated metrics and training history
tests/                     unit tests
```

## Setup (Windows PowerShell)

Use Python 3.10 or 3.11 for broad TensorFlow compatibility. A GPU is optional; CPU training is supported but may be slow.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If TensorFlow installation fails on your machine, check the official TensorFlow installation matrix for your OS, Python version and GPU setup. Do not install a separate standalone `keras` version; use the Keras API bundled with TensorFlow.

## Dataset

The directory format must be:

```text
dataset/
  train/
    crop___disease_class_1/*.jpg
    crop___disease_class_2/*.jpg
  test/
    crop___disease_class_1/*.jpg
    crop___disease_class_2/*.jpg
```

Every class directory must exist in both `train` and `test`, with identical names. The training directory is split into training and validation subsets (80/20). The test directory is not used during fitting.

The bundled sample contains 25 class folders, 150 train images and 127 test images. Obtain a complete, correctly licensed dataset for meaningful experiments. Before making performance claims, also evaluate on independent field photographs captured under different lighting, backgrounds, devices and disease stages. Avoid duplicate or near-duplicate images across splits.

## Train a model

Recommended transfer-learning baseline (ImageNet weights download on first run; includes a frozen-head stage followed by fine-tuning the final 30 backbone layers):

```powershell
python -m agrivision.ml.train --model mobilenetv2 --epochs 15 --batch-size 16 --fine-tune-layers 30
```

Custom CNN baseline for comparison:

```powershell
python -m agrivision.ml.train --model custom --epochs 25 --batch-size 16
```

If you are offline, add `--no-imagenet-weights` to the MobileNetV2 command. This starts from random weights and is not equivalent to transfer learning.

The training command writes:

- `artifacts/best_model.keras`
- `artifacts/class_names.json`
- `reports/evaluation.json`
- `reports/training_history.json`

**Dataset warning:** with the included sample, each training class has very few examples. Training may overfit or fail to generalize. Prefer a full dataset and larger, independent field-image test set before interpreting metrics.

## Evaluate an existing saved model

```powershell
python -m agrivision.ml.evaluate
```

The report includes overall accuracy, per-class precision/recall/F1 and a confusion matrix. Always report sample counts and the dataset source alongside metrics.

## Run the API

After training has produced the two artifacts:

```powershell
uvicorn agrivision.api.main:app --reload
```

Open `http://127.0.0.1:8000` for the simple image-upload page and `http://127.0.0.1:8000/docs` for Swagger API documentation.

Endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API and model readiness |
| POST | `/predict` | Upload an image and get top predictions |
| POST | `/explain` | Prediction plus Grad-CAM heatmap (base64 PNG) |
| GET | `/history?limit=20` | Recent prediction records |

Example:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@leaf.jpg"
```

The confidence threshold defaults to 0.60. Change it with `CONFIDENCE_THRESHOLD` in the environment. A confidence score is not a calibrated probability of correctness. Calibrate thresholds using a representative validation set.

## Run tests

```powershell
pytest -q
```

The tests cover image preparation and confidence/uncertainty handling. TensorFlow model training and API integration should also be tested on the target machine after installing dependencies.

## Docker

```bash
docker build -t agrivision-ai .
docker run --rm -p 8000:8000 -v ./artifacts:/app/artifacts -v ./reports:/app/reports agrivision-ai
```

Train on the host first so `artifacts/best_model.keras` and `artifacts/class_names.json` exist. The Docker image does not contain a trained model by default.

## Next steps for a credible portfolio release

1. Replace the tiny sample with a full, licensed dataset and document its source/version.
2. Add independent field images and a clear split strategy; check for leakage.
3. Compare custom CNN and MobileNetV2 on the exact same split and report per-class metrics.
4. Calibrate confidence/abstention thresholds; add an out-of-distribution check before accepting arbitrary photos.
5. Validate Grad-CAM on examples and explain that heatmaps are approximate, not proof.
6. Add authentication and access control before exposing history endpoints publicly.
7. Add CI, API integration tests, structured logging, monitoring and model/version metadata.
8. Seek agricultural expert review before presenting treatment advice or deploying to farmers.

## Original project

Original scripts and model files are retained under `legacy/`. They are included for learning/reference and are not part of the new application runtime.

