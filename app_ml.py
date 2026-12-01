import json
import logging
import os
import time
import uuid
import gradio as gr
import joblib
import numpy as np
import yaml

with open("config.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)

os.makedirs("logs", exist_ok=True)
logger = logging.getLogger("ML_Serving")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(CONFIG["service"]["log_file"])
file_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(file_handler)

START_TIME = time.time()
SERVICE_STATE = {"status": "STARTING", "model": None, "metadata": None, "error": None}


def log_event(event_type: str, payload: dict):
    entry = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "service": CONFIG["service"]["name"],
        "event": event_type,
        **payload,
    }
    logger.info(json.dumps(entry))


def initialize_model():
    try:
        model = joblib.load(CONFIG["ml_serving"]["artifact_path"])
        with open(CONFIG["ml_serving"]["metadata_path"], "r") as f:
            metadata = json.load(f)

        SERVICE_STATE["model"] = model
        SERVICE_STATE["metadata"] = metadata
        SERVICE_STATE["status"] = "HEALTHY"
        log_event("STARTUP_SUCCESS", {"model_version": metadata["version"]})
    except Exception as exc:
        SERVICE_STATE["status"] = "UNHEALTHY"
        SERVICE_STATE["error"] = str(exc)
        log_event("STARTUP_FAILURE", {"error": str(exc)})


initialize_model()


def run_inference(sepal_len: float, sepal_wid: float, petal_len: float, petal_wid: float):
    req_id = str(uuid.uuid4())[:8]
    t0 = time.perf_counter()

    if SERVICE_STATE["status"] != "HEALTHY":
        raise gr.Error("Service Unhealthy: Model artifact unavailable.")

    raw_inputs = [sepal_len, sepal_wid, petal_len, petal_wid]
    if any(x is None or np.isnan(x) or x <= 0 for x in raw_inputs):
        log_event("VALIDATION_ERROR", {"req_id": req_id, "inputs": raw_inputs})
        raise gr.Error("Invalid Input: All morphological measurements must be positive numbers.")

    features = np.array([raw_inputs], dtype=np.float64)
    if features.shape[1] != SERVICE_STATE["metadata"]["schema"]["n_features"]:
        raise gr.Error("Schema Mismatch: Feature vector dimension incorrect.")

    probs = SERVICE_STATE["model"].predict_proba(features)[0]
    classes = SERVICE_STATE["metadata"]["schema"]["target_names"]
    prob_map = {classes[i]: float(probs[i]) for i in range(len(classes))}

    top_idx = int(np.argmax(probs))
    top_class = classes[top_idx]
    top_conf = float(probs[top_idx])
    latency_ms = round((time.perf_counter() - t0) * 1000, 3)

    threshold = CONFIG["ml_serving"]["confidence_threshold"]
    alert = "LOW_CONFIDENCE_ALERT" if top_conf < threshold else "NOMINAL"

    log_event(
        "INFERENCE",
        {
            "req_id": req_id,
            "inputs": raw_inputs,
            "predicted_class": top_class,
            "confidence": round(top_conf, 4),
            "alert": alert,
            "latency_ms": latency_ms,
        },
    )

    telemetry_banner = (
        f"Request ID: {req_id} | Top Class: {top_class.upper()} ({top_conf:.1%}) | "
        f"Status: {alert} | Latency: {latency_ms} ms"
    )
    return prob_map, telemetry_banner


def health_probe():
    return {
        "status": SERVICE_STATE["status"],
        "uptime_seconds": round(time.time() - START_TIME, 2),
        "version": CONFIG["service"]["version"],
        "loaded_model": SERVICE_STATE["metadata"],
        "error": SERVICE_STATE["error"],
    }


with gr.Blocks(title="M.Tech Lab 1: ML Serving") as ml_app:
    gr.Markdown(f"# {CONFIG['service']['name']} — Deterministic ML Endpoint")

    with gr.Tab("Inference"):
        with gr.Row():
            with gr.Column():
                s_len = gr.Slider(4.0, 8.0, value=5.1, step=0.1, label="Sepal Length (cm)")
                s_wid = gr.Slider(2.0, 4.5, value=3.5, step=0.1, label="Sepal Width (cm)")
                p_len = gr.Slider(1.0, 7.0, value=1.4, step=0.1, label="Petal Length (cm)")
                p_wid = gr.Slider(0.1, 2.5, value=0.2, step=0.1, label="Petal Width (cm)")
                btn = gr.Button("Run Classification", variant="primary")
            with gr.Column():
                out_probs = gr.Label(num_top_classes=3, label="Class Posterior Probabilities")
                out_telemetry = gr.Textbox(label="Execution Telemetry", interactive=False)

        btn.click(run_inference, [s_len, s_wid, p_len, p_wid], [out_probs, out_telemetry])

    with gr.Tab("Health & Observability"):
        refresh_btn = gr.Button("Poll /health Status")
        health_view = gr.JSON(value=health_probe, label="Service Health Contract")
        refresh_btn.click(health_probe, outputs=health_view)

if __name__ == "__main__":
    ml_app.queue(max_size=CONFIG["service"]["max_queue_size"]).launch(
        server_name="127.0.0.1", server_port=7860
    )