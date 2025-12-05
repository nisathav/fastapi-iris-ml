
import json, joblib
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

OUT_DIR = Path(".")
MODEL_PATH = OUT_DIR / "model.pkl"
META_PATH = OUT_DIR / "metadata.json"

def main():
    data = load_iris()
    X = data["data"]
    y = data["target"]
    class_names = list(data["target_names"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, multi_class="auto"))
    ])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)

    joblib.dump(pipe, MODEL_PATH)

    metadata = {
        "model_type": "Pipeline(StandardScaler -> LogisticRegression)",
        "problem_type": "classification",
        "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        "target_names": class_names,
        "test_accuracy": acc,
        "classification_report": report
    }
    with open(META_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved {MODEL_PATH} and {META_PATH}. Test accuracy: {acc:.3f}")

if __name__ == "__main__":
    main()
