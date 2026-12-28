"""
Cat vs. Dog Studio — FastAPI Web Server & OpenCV Processing API.

Serves a modern Apple / Adobe Lightroom-style web interface backed by real
OpenCV image editing (src/image_editor.py) and TensorFlow/Keras CNN inference.

Run locally:
    uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from src.image_editor import EditParams, apply_edits

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "static" / "samples"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(BASE_DIR / "models" / "cat_dog_cnn.keras")))
METRICS_PATH = BASE_DIR / "outputs" / "metrics.json"
IMG_INPUT_SIZE = (128, 128)

app = FastAPI(title="Cat vs. Dog Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Lazy-loaded TensorFlow model (keeps startup instant even without GPU)
_model = None
_model_error: Optional[str] = None
_model_checked = False


def get_model():
    global _model, _model_error, _model_checked
    if _model_checked:
        return _model
    _model_checked = True
    if not MODEL_PATH.exists():
        _model_error = "Model file not found. Train in Colab and place cat_dog_cnn.keras in models/."
        return None
    try:
        import tensorflow as tf
        _model = tf.keras.models.load_model(str(MODEL_PATH))
    except Exception as exc:
        _model_error = f"Failed to load model: {exc}"
        _model = None
    return _model


def _predict_bgr(img_bgr: np.ndarray) -> Dict[str, Any]:
    """Run Cat (0) vs Dog (1) classification and time inference via cv2.getTickCount."""
    model = get_model()
    if model is None:
        return {
            "available": False,
            "mode": "preview",
            "label": "Model Not Loaded",
            "cat_prob": None,
            "dog_prob": None,
            "confidence": None,
            "inference_ms": 0.0,
        }

    t0 = cv2.getTickCount()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_INPUT_SIZE, interpolation=cv2.INTER_AREA)
    batch = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
    dog_prob = float(model.predict(batch, verbose=0)[0][0])
    t1 = cv2.getTickCount()

    cat_prob = 1.0 - dog_prob
    label = "Dog" if dog_prob >= 0.5 else "Cat"
    confidence = max(dog_prob, cat_prob)
    inference_ms = ((t1 - t0) / cv2.getTickFrequency()) * 1000.0

    return {
        "available": True,
        "mode": "live",
        "label": label,
        "cat_prob": round(cat_prob * 100.0, 2),
        "dog_prob": round(dog_prob * 100.0, 2),
        "confidence": round(confidence * 100.0, 2),
        "inference_ms": round(inference_ms, 2),
    }


def _encode_jpeg_data_url(img_bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _load_image_from_input(sample_id: Optional[str], upload_bytes: Optional[bytes]) -> np.ndarray:
    if upload_bytes:
        arr = np.frombuffer(upload_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file.")
    elif sample_id:
        safe_name = Path(sample_id).name
        target = SAMPLES_DIR / safe_name
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Sample not found: {safe_name}")
        img = cv2.imread(str(target), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=500, detail="Failed to read sample image.")
    else:
        raise HTTPException(status_code=400, detail="Provide either sample_id or an uploaded image.")

    # Cap working resolution so interactive slider updates remain snappy
    max_dim = 960
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/status")
async def api_status():
    model = get_model()
    metrics = None
    if METRICS_PATH.exists():
        try:
            metrics = json.loads(METRICS_PATH.read_text())
        except Exception:
            metrics = None
    return {
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH.name),
        "model_note": None if model is not None else _model_error,
        "metrics": metrics,
    }


@app.get("/api/samples")
async def api_samples():
    catalog = [
        {"id": "cat_tabby.jpg", "title": "Tabby Cat", "subtitle": "Neutral Studio", "true_label": "Cat"},
        {"id": "cat_white.jpg", "title": "White Cat", "subtitle": "Bright Window", "true_label": "Cat"},
        {"id": "dog_retriever.jpg", "title": "Golden Retriever", "subtitle": "Daylight Park", "true_label": "Dog"},
        {"id": "dog_terrier.jpg", "title": "Terrier", "subtitle": "Low-Light Indoor", "true_label": "Dog"},
    ]
    available = [
        {**item, "url": f"/static/samples/{item['id']}"}
        for item in catalog
        if (SAMPLES_DIR / item["id"]).exists()
    ]
    return {"samples": available}


@app.post("/api/process")
async def api_process(
    params: str = Form("{}"),
    sample_id: Optional[str] = Form(None),
    include_original: bool = Form(False),
    file: Optional[UploadFile] = File(None),
):
    try:
        param_dict = json.loads(params) if params else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid params JSON.")

    upload_bytes = await file.read() if file is not None else None
    orig_bgr = _load_image_from_input(sample_id, upload_bytes)

    edit_params = EditParams.from_dict(param_dict)
    edited_bgr, meta = apply_edits(orig_bgr, edit_params)

    # Run model prediction on edited image (and original when requested)
    edited_pred = _predict_bgr(edited_bgr)
    orig_pred = _predict_bgr(orig_bgr) if include_original else None

    response: Dict[str, Any] = {
        "edited_image": _encode_jpeg_data_url(edited_bgr, quality=88),
        "meta": meta,
        "prediction": edited_pred,
    }
    if include_original:
        response["original_image"] = _encode_jpeg_data_url(orig_bgr, quality=88)
        response["original_prediction"] = orig_pred
    return JSONResponse(response)
