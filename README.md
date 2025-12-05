# Iris ML Inference API (FastAPI)

A minimal FastAPI app that serves a scikit-learn model for Iris species prediction.

## Problem
Classify iris flowers into one of three species (setosa, versicolor, virginica) using
four numeric features: sepal_length, sepal_width, petal_length, petal_width.

## Model
- Pipeline: StandardScaler → LogisticRegression
- Test accuracy (held-out): see `/model-info`

## Files
- `main.py` — FastAPI application
- `model.pkl` — Saved scikit-learn pipeline
- `metadata.json` — Model metadata (features, classes, metrics)
- `train_model.py` — Reproducible training script
- `requirements.txt` — Dependencies
- `README.md` — This doc

## How to run
```bash
pip install -r requirements.txt
uvicorn main:app --reload
# Then open http://localhost:8000/docs
```

## API

### 1) GET `/`
Health check.

### 2) GET `/model-info`
Returns model metadata (type, features, classes, test accuracy).

### 3) POST `/predict` (single)
Request body:
```json
{ "sepal_length": 6.1, "sepal_width": 2.8, "petal_length": 4.7, "petal_width": 1.2 }
```

### 4) POST `/predict-batch` (bonus)
Request body:
```json
{
  "items": [
    { "sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2 },
    { "sepal_length": 6.1, "sepal_width": 2.8, "petal_length": 4.7, "petal_width": 1.2 }
  ]
}
```
Response:
```json
{
  "results": [
    { "prediction": "setosa", "confidence": 0.99, "probabilities": {"setosa": 0.99, "versicolor": 0.01, "virginica": 0.00} },
    { "prediction": "versicolor", "confidence": 0.98, "probabilities": {"setosa": 0.00, "versicolor": 0.98, "virginica": 0.02} }
  ]
}
```

### 5) GET `/form` (bonus)
Serves a tiny HTML page with inputs that calls `/predict` via `fetch` and shows the JSON response.

## Bonus Features Implemented
- ✅ Confidence scores in responses
- ✅ Batch prediction endpoint: `/predict-batch`
- ✅ Basic logging (requests, responses, errors)
- ✅ Simple HTML test form at `/form`

## Notes
- Inputs must be non-negative floats; invalid requests return 422.
- Keep `model.pkl` and `metadata.json` next to `main.py`.
- For production, consider structured logs (JSON), CORS settings, and authentication.
