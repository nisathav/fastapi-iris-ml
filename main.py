from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
import joblib
import json
from pathlib import Path
import logging
import time

# --------------------------
# Logging configuration
# --------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("iris-api")

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.pkl"
META_PATH = APP_DIR / "metadata.json"

# Load on startup
try:
    model = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        METADATA = json.load(f)
    logger.info("Model and metadata loaded successfully.")
except Exception as e:
    logger.exception("Failed to load model/metadata.")
    raise RuntimeError(f"Failed to load model or metadata: {e}")

app = FastAPI(
    title="Iris Species Classifier API",
    description="FastAPI serving a scikit-learn model for Iris species prediction.",
    version="1.1.0",
)

# --------------------------
# Simple request logging middleware
# --------------------------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    logger.info(f">>> {request.method} {request.url.path}")
    try:
        response = await call_next(request)
        duration = (time.time() - start) * 1000
        logger.info(f"<<< {request.method} {request.url.path} {response.status_code} ({duration:.1f} ms)")
        return response
    except Exception as e:
        duration = (time.time() - start) * 1000
        logger.exception(f"xxx {request.method} {request.url.path} ERROR ({duration:.1f} ms): {e}")
        raise

class PredictionInput(BaseModel):
    sepal_length: float = Field(..., ge=0, description="Sepal length in cm")
    sepal_width: float = Field(..., ge=0, description="Sepal width in cm")
    petal_length: float = Field(..., ge=0, description="Petal length in cm")
    petal_width: float = Field(..., ge=0, description="Petal width in cm")

class PredictionOutput(BaseModel):
    prediction: str
    confidence: Optional[float] = None
    probabilities: Optional[dict] = None

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "Iris Model API is running"}

@app.get("/model-info")
def model_info():
    return {
        "model_type": METADATA.get("model_type"),
        "problem_type": METADATA.get("problem_type"),
        "features": METADATA.get("features"),
        "target_names": METADATA.get("target_names"),
        "test_accuracy": METADATA.get("test_accuracy")
    }

def _predict_one(item: PredictionInput) -> PredictionOutput:
    features = np.array([[
        item.sepal_length,
        item.sepal_width,
        item.petal_length,
        item.petal_width
    ]], dtype=float)

    class_idx = int(model.predict(features)[0])
    proba = model.predict_proba(features)[0].tolist() if hasattr(model, "predict_proba") else None

    target_names = METADATA.get("target_names", [])
    label = target_names[class_idx] if 0 <= class_idx < len(target_names) else str(class_idx)

    probabilities = None
    confidence = None
    if proba and target_names:
        probabilities = {name: float(p) for name, p in zip(target_names, proba)}
        confidence = float(max(proba))

    return PredictionOutput(prediction=label, confidence=confidence, probabilities=probabilities)

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        result = _predict_one(input_data)
        logger.info(f"PREDICT single -> {result.prediction} (conf={result.confidence})")
        return result
    except Exception as e:
        logger.exception("Error during single prediction")
        raise HTTPException(status_code=400, detail=str(e))

# --------------------------
# Bonus: Batch prediction endpoint
# --------------------------
class BatchPredictionInput(BaseModel):
    items: List[PredictionInput]

class BatchPredictionOutput(BaseModel):
    results: List[PredictionOutput]

@app.post("/predict-batch", response_model=BatchPredictionOutput)
def predict_batch(payload: BatchPredictionInput):
    try:
        outputs = []
        for item in payload.items:
            outputs.append(_predict_one(item))
        logger.info(f"PREDICT batch -> {len(outputs)} items")
        return BatchPredictionOutput(results=outputs)
    except Exception as e:
        logger.exception("Error during batch prediction")
        raise HTTPException(status_code=400, detail=str(e))

# --------------------------
# Bonus: Simple HTML form for testing
# --------------------------
FORM_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Iris Predictor (Demo Form)</title>
  <style>
    body { font-family: system-ui, Arial, sans-serif; margin: 2rem; max-width: 720px; }
    label { display:block; margin-top: 0.75rem; }
    input { width: 100%; padding: 0.5rem; font-size: 1rem; }
    button { margin-top: 1rem; padding: 0.6rem 1rem; font-size: 1rem; }
    pre { background: #f7f7f7; padding: 1rem; overflow:auto; }
  </style>
</head>
<body>
  <h1>Iris Predictor (Demo Form)</h1>
  <p>Enter measurements and click Predict to call the <code>/predict</code> endpoint.</p>
  <label>Sepal length (cm) <input id="sl" type="number" step="0.01" value="6.1"></label>
  <label>Sepal width (cm)  <input id="sw" type="number" step="0.01" value="2.8"></label>
  <label>Petal length (cm) <input id="pl" type="number" step="0.01" value="4.7"></label>
  <label>Petal width (cm)  <input id="pw" type="number" step="0.01" value="1.2"></label>
  <button onclick="predict()">Predict</button>
  <h3>Response</h3>
  <pre id="out"></pre>

  <script>
    async function predict() {
      const payload = {
        sepal_length: parseFloat(document.getElementById('sl').value),
        sepal_width:  parseFloat(document.getElementById('sw').value),
        petal_length: parseFloat(document.getElementById('pl').value),
        petal_width:  parseFloat(document.getElementById('pw').value),
      };
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      document.getElementById('out').textContent = JSON.stringify(data, null, 2);
    }
  </script>
</body>
</html>
"""

@app.get("/form", response_class=HTMLResponse)
def form():
    return HTMLResponse(content=FORM_HTML)
