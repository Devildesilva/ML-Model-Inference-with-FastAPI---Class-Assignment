from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError
from typing import List
import numpy as np
import joblib
import os

APP_TITLE = "ML Model API (Iris)"
APP_DESC = "FastAPI service that serves an Iris classification model for inference."
APP_VERSION = "1.0.0"

app = FastAPI(title=APP_TITLE, description=APP_DESC, version=APP_VERSION)

MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")
_model = None
_metadata = {}

class PredictionInput(BaseModel):
    sepal_length: float = Field(..., description="Sepal length in cm")
    sepal_width:  float = Field(..., description="Sepal width in cm")
    petal_length: float = Field(..., description="Petal length in cm")
    petal_width:  float = Field(..., description="Petal width in cm")

class PredictionOutput(BaseModel):
    prediction: str
    confidence: float | None = None

class BatchPredictionInput(BaseModel):
    items: List[PredictionInput]

class BatchPredictionOutput(BaseModel):
    predictions: List[PredictionOutput]

@app.on_event("startup")
def _load_model() -> None:
    global _model, _metadata
    if not os.path.exists(MODEL_PATH):
        # Keep the app up, but signal clearly that model is missing
        print(f"[WARN] Model file not found at {MODEL_PATH}. Run `python train_model.py` first.")
        _model = None
        _metadata = {}
        return

    payload = joblib.load(MODEL_PATH)
    _model = payload.get("model", None)
    _metadata = payload.get("metadata", {})
    print(f"[OK] Loaded model from {MODEL_PATH}")

@app.get("/")
def health_check():
    status = "healthy" if _model is not None else "degraded"
    message = "ML Model API is running" if _model is not None else "Model not loaded. Run `python train_model.py` to generate model.pkl"
    return {"status": status, "message": message}

@app.get("/model-info")
def model_info():
    if not _metadata:
        return {"detail": "Model metadata unavailable. Train the model first."}
    return _metadata

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        if _model is None:
            raise RuntimeError("Model not loaded. Please train the model and restart the server.")
        # Shape: (1, 4)
        features = np.array([[
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width,
        ]])
        pred_idx = int(_model.predict(features)[0])
        # Try to compute probability if available
        confidence = None
        if hasattr(_model, "predict_proba"):
            proba = _model.predict_proba(features)[0]
            confidence = float(proba[pred_idx])
        classes = _metadata.get("classes") or ["setosa", "versicolor", "virginica"]
        prediction_label = classes[pred_idx] if 0 <= pred_idx < len(classes) else str(pred_idx)
        return PredictionOutput(prediction=prediction_label, confidence=confidence)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict-batch", response_model=BatchPredictionOutput)
def predict_batch(batch: BatchPredictionInput):
    try:
        if _model is None:
            raise RuntimeError("Model not loaded. Please train the model and restart the server.")
        X = np.array([[
            item.sepal_length, item.sepal_width, item.petal_length, item.petal_width
        ] for item in batch.items])
        pred_indices = _model.predict(X).astype(int)
        confidences = None
        if hasattr(_model, "predict_proba"):
            probs = _model.predict_proba(X)
            confidences = [float(probs[i, idx]) for i, idx in enumerate(pred_indices)]
        classes = _metadata.get("classes") or ["setosa", "versicolor", "virginica"]

        outputs = []
        for i, idx in enumerate(pred_indices):
            label = classes[idx] if 0 <= idx < len(classes) else str(idx)
            conf = confidences[i] if confidences is not None else None
            outputs.append(PredictionOutput(prediction=label, confidence=conf))
        return BatchPredictionOutput(predictions=outputs)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
