import hashlib
import json
import os
from datetime import datetime, timezone
import joblib
import sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("artifacts", exist_ok=True)


def compute_sha256(filepath: str) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    # 1. Load & Split Data
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )

    # 2. Build Atomic Preprocessing + Model Pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)

    # 3. Evaluate
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)

    # 4. Serialize Artifact
    artifact_path = "artifacts/iris_pipeline.joblib"
    joblib.dump(pipeline, artifact_path)
    artifact_hash = compute_sha256(artifact_path)

    # 5. Export Schema & Lineage Contract
    metadata = {
        "model_name": "iris_rf_pipeline",
        "version": "2.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "artifact_sha256": artifact_hash,
        "metrics": {"test_accuracy": round(float(acc), 4)},
        "schema": {
            "n_features": len(iris.feature_names),
            "feature_names": iris.feature_names,
            "target_names": iris.target_names.tolist(),
        },
    }

    with open("artifacts/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[SUCCESS] Artifact saved: {artifact_path}")
    print(f"[SUCCESS] SHA-256: {artifact_hash[:16]}... | Test Acc: {acc:.4f}")


if __name__ == "__main__":
    main()