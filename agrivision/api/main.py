from contextlib import asynccontextmanager
from io import BytesIO
import base64
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agrivision.config import MODEL_PATH, CLASS_NAMES_PATH, DATABASE_PATH, IMAGE_SIZE, CONFIDENCE_THRESHOLD, MAX_UPLOAD_MB
from agrivision.db.history import initialize, save_prediction, recent_predictions
from agrivision.ml.predict import load_class_names, predict_image, make_gradcam

state = {"model": None, "class_names": None, "load_error": None}

@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize(DATABASE_PATH)
    try:
        if MODEL_PATH.exists() and CLASS_NAMES_PATH.exists():
            state["model"] = tf.keras.models.load_model(MODEL_PATH)
            state["class_names"] = load_class_names(CLASS_NAMES_PATH)
        else:
            state["load_error"] = "Model artifacts are missing. Run the training command first."
    except Exception as exc:
        state["load_error"] = str(exc)
    yield

app = FastAPI(title="AgriVision AI", version="1.0.0", description="Plant leaf disease image classification API", lifespan=lifespan)

@app.get("/", response_class=HTMLResponse)
async def home():
    return """<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>AgriVision AI</title><style>body{font-family:Arial,sans-serif;background:#f5f8f4;color:#17251b;max-width:760px;margin:50px auto;padding:20px}main{background:white;padding:28px;border-radius:18px;box-shadow:0 8px 30px #1231}button{background:#176b45;color:white;border:0;padding:12px 18px;border-radius:8px;cursor:pointer}input{margin:18px 0}pre{white-space:pre-wrap;background:#f1f5f2;padding:16px;border-radius:8px}</style></head><body><main><h1>AgriVision AI</h1><p>Upload a clear plant leaf image to receive an experimental model prediction.</p><form id='f'><input type='file' name='file' accept='image/*' required><button>Analyze leaf</button></form><pre id='out'>Results will appear here.</pre><p><small>Research/demo only. Not a substitute for diagnosis by an agricultural expert.</small></p><p><a href='/docs'>API documentation</a></p></main><script>document.getElementById('f').onsubmit=async e=>{e.preventDefault();let d=new FormData(e.target);let r=await fetch('/predict',{method:'POST',body:d});let j=await r.json();document.getElementById('out').textContent=JSON.stringify(j,null,2)}</script></body></html>"""

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": state["model"] is not None, "message": state["load_error"]}

async def read_image(file: UploadFile):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(415, "Upload must be an image file.")
    data = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image exceeds {MAX_UPLOAD_MB} MB limit.")
    try:
        image = Image.open(BytesIO(data))
        image.verify()
        image = Image.open(BytesIO(data)).convert("RGB")
        return image
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Could not read the uploaded image.")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if state["model"] is None:
        raise HTTPException(503, state["load_error"] or "Model is not loaded.")
    image = await read_image(file)
    result = predict_image(state["model"], image, state["class_names"], IMAGE_SIZE, CONFIDENCE_THRESHOLD)
    result["filename"] = file.filename or "uploaded-image"
    result["disclaimer"] = "Experimental image classification only; confirm with an agricultural expert."
    result["record_id"] = save_prediction(DATABASE_PATH, result["filename"], result)
    return result

@app.post("/explain")
async def explain(file: UploadFile = File(...)):
    if state["model"] is None:
        raise HTTPException(503, state["load_error"] or "Model is not loaded.")
    image = await read_image(file)
    result = predict_image(state["model"], image, state["class_names"], IMAGE_SIZE, CONFIDENCE_THRESHOLD)
    try:
        heatmap = make_gradcam(state["model"], image, IMAGE_SIZE)
    except Exception as exc:
        raise HTTPException(422, f"Grad-CAM could not be generated for this model: {exc}")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image.resize((IMAGE_SIZE, IMAGE_SIZE)))
    ax.imshow(heatmap, cmap="jet", alpha=0.40, extent=(0, IMAGE_SIZE, IMAGE_SIZE, 0))
    ax.axis("off")
    buffer = BytesIO(); fig.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0); plt.close(fig)
    return {**result, "gradcam_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "note": "Grad-CAM is a coarse model-attention visualization, not proof of causal reasoning."}

@app.get("/history")
async def history(limit: int = 20):
    if not 1 <= limit <= 100: raise HTTPException(400, "limit must be between 1 and 100")
    return {"items": recent_predictions(DATABASE_PATH, limit)}
