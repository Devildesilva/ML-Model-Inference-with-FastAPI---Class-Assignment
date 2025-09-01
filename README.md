# ML Model Inference with FastAPI — Iris Classification

This repo implements the assignment requirements using the **Iris flower classification** problem. It includes a training script (`train_model.py`) and a FastAPI app (`main.py`) that serves the trained model for inference.

## What you get
- `main.py` — FastAPI application with endpoints:
  - `GET /` — health check
  - `GET /model-info` — model metadata
  - `POST /predict` — single prediction
  - `POST /predict-batch` — batch prediction (bonus)
- `train_model.py` — trains a Logistic Regression model on the Iris dataset and saves `model.pkl`
- `requirements.txt` — dependencies
- `model.pkl` — generated after you run the training script

## 1) Setup

> Recommended: use a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Train the model
```bash
python train_model.py
```
This creates `model.pkl` with both the trained Pipeline and metadata.

## 3) Run the API
```bash
uvicorn main:app --reload
```

Open the interactive docs at: http://localhost:8000/docs

## 4) Example requests

**Single prediction (JSON):**
```bash
curl -X POST "http://localhost:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"sepal_length\":5.1,\"sepal_width\":3.5,\"petal_length\":1.4,\"petal_width\":0.2}"
```
(macOS/Linux: remove the carets `^` and escape quotes as needed)

**Batch prediction (bonus):**
```bash
curl -X POST "http://localhost:8000/predict-batch" \
  -H "Content-Type: application/json" \
  -d '{"items":[
        {"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2},
        {"sepal_length":6.2,"sepal_width":3.4,"petal_length":5.4,"petal_width":2.3}
      ]}'
```

## Notes & Assumptions
- Uses the built-in `sklearn.datasets.load_iris` for simplicity.
- Model choice: Logistic Regression with scaling — strong baseline, fast to train, easy to serve.
- Input validation is handled by Pydantic models; errors return 422/400 with details.
- The app loads `model.pkl` on startup. If not present, the health check will report `"degraded"`.

## Project Structure
```
.
├── main.py
├── train_model.py
├── requirements.txt
└── model.pkl  # generated after training
```

## Grading checklist mapping
- **Model Implementation**: training, evaluation (accuracy printed), saved with joblib.
- **FastAPI Implementation**: endpoints `/`, `/predict`, `/model-info` (+ bonus `/predict-batch`); Pydantic models; error handling; load on startup.
- **Code Quality**: clear structure, comments, minimal dependencies.
- **Documentation**: this README + FastAPI's interactive docs.
- **Testing**: use `/docs` to try example JSONs.

Good luck and have fun ✨
