import json
import logging
import os
import time
import uuid
import gradio as gr
import joblib
import numpy as np
import yaml
from openai import OpenAI

with open("config.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)

logger = logging.getLogger("Hybrid_LLM_Serving")
logger.setLevel(logging.INFO)
fh = logging.FileHandler(CONFIG["service"]["log_file"])
fh.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(fh)

ML_MODEL = joblib.load(CONFIG["ml_serving"]["artifact_path"])
with open(CONFIG["ml_serving"]["metadata_path"], "r") as f:
    ML_META = json.load(f)


def compute_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    rates = CONFIG["llm_serving"]["pricing_per_1m_tokens"].get(
        model_name, {"input": 0.0, "output": 0.0}
    )
    return round(
        (input_tokens / 1_000_000) * rates["input"]
        + (output_tokens / 1_000_000) * rates["output"],
        6,
    )


def mock_llm_stream(prompt: str, model_name: str):
    """Offline classroom simulator for prefill latency (TTFT) and token streaming."""
    time.sleep(0.35)
    canned_text = (
        f"Based on the classifier's morphological measurements, this specimen aligns strongly "
        f"with the predicted Iris species. Specifically, the petal-to-sepal length ratio acts as "
        f"the primary discriminative feature in the Random Forest decision boundary. "
        f"(Generated via {model_name} offline classroom simulator.)"
    )
    tokens = canned_text.split(" ")
    for idx, word in enumerate(tokens):
        time.sleep(0.03)
        yield word + (" " if idx < len(tokens) - 1 else ""), None

    in_tok = max(1, len(prompt) // 4)
    out_tok = len(tokens)
    yield "", {"prompt_tokens": in_tok, "completion_tokens": out_tok}


def live_llm_stream(prompt: str, model_name: str, temperature: float):
    """Connects to OpenAI cloud or local Ollama server."""
    mode = CONFIG["llm_serving"]["mode"]
    if mode == "ollama":
        client = OpenAI(base_url=CONFIG["llm_serving"]["base_url"], api_key="ollama")
    else:
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))

    stream = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a concise botanical ML assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=CONFIG["llm_serving"]["max_tokens"],
        stream=True,
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else ""
        usage = None
        if getattr(chunk, "usage", None):
            usage = {
                "prompt_tokens": chunk.usage.prompt_tokens,
                "completion_tokens": chunk.usage.completion_tokens,
            }
        yield (delta or ""), usage


def hybrid_predict_and_explain(s_len, s_wid, p_len, p_wid, model_name, temperature):
    req_id = str(uuid.uuid4())[:8]

    # Stage 1: Deterministic ML Inference
    t_ml_start = time.perf_counter()
    features = np.array([[s_len, s_wid, p_len, p_wid]], dtype=np.float64)
    probs = ML_MODEL.predict_proba(features)[0]
    classes = ML_META["schema"]["target_names"]
    prob_map = {classes[i]: float(probs[i]) for i in range(len(classes))}
    top_class = classes[int(np.argmax(probs))]
    top_conf = float(np.max(probs))
    ml_latency_ms = round((time.perf_counter() - t_ml_start) * 1000, 2)

    grounded_prompt = (
        f"An ML classifier predicted Iris species '{top_class}' with {top_conf:.1%} confidence "
        f"for measurements: sepal_length={s_len}cm, sepal_width={s_wid}cm, "
        f"petal_length={p_len}cm, petal_width={p_wid}cm. Explain why this classification makes sense in 3 sentences."
    )

    # Stage 2: Streaming LLM Explanation
    t_llm_start = time.perf_counter()
    ttft_ms = None
    accumulated_text = ""
    usage_stats = {"prompt_tokens": 0, "completion_tokens": 0}

    mode = CONFIG["llm_serving"]["mode"]
    generator = (
        mock_llm_stream(grounded_prompt, model_name)
        if mode == "mock"
        else live_llm_stream(grounded_prompt, model_name, temperature)
    )

    try:
        for token_text, usage in generator:
            if token_text:
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t_llm_start) * 1000, 1)
                accumulated_text += token_text
                yield prob_map, accumulated_text, f"ML: {ml_latency_ms} ms | Streaming LLM (TTFT: {ttft_ms} ms)..."
            if usage:
                usage_stats = usage

        total_llm_ms = round((time.perf_counter() - t_llm_start) * 1000, 1)
        out_tok = usage_stats["completion_tokens"]
        in_tok = usage_stats["prompt_tokens"]
        tpot_ms = round((total_llm_ms - (ttft_ms or 0)) / max(1, out_tok), 2)
        cost_usd = compute_cost(model_name, in_tok, out_tok)

        telemetry = (
            f"[Stage 1: Scikit-Learn] Latency: {ml_latency_ms} ms | Pred: {top_class} ({top_conf:.1%})\n"
            f"[Stage 2: LLM ({mode})] Model: {model_name} | TTFT: {ttft_ms} ms | TPOT: {tpot_ms} ms/tok | Total: {total_llm_ms} ms\n"
            f"[Economics] Input Tokens: {in_tok} | Output Tokens: {out_tok} | Est. Cost: ${cost_usd:.6f}"
        )

        logger.info(
            json.dumps({
                "event": "HYBRID_INFERENCE",
                "req_id": req_id,
                "ml_ms": ml_latency_ms,
                "llm_ttft_ms": ttft_ms,
                "llm_total_ms": total_llm_ms,
                "tokens": in_tok + out_tok,
                "cost_usd": cost_usd,
            })
        )

        yield prob_map, accumulated_text, telemetry

    except Exception as exc:
        raise gr.Error(f"LLM Pipeline Error: {str(exc)}")


with gr.Blocks(title="M.Tech Lab 2: Hybrid ML + LLM") as hybrid_app:
    gr.Markdown("# Hybrid ML + LLM Architecture: Latency & Token Economics")

    with gr.Row():
        with gr.Column(scale=2):
            s_len = gr.Slider(4.0, 8.0, value=6.5, step=0.1, label="Sepal Length (cm)")
            s_wid = gr.Slider(2.0, 4.5, value=3.0, step=0.1, label="Sepal Width (cm)")
            p_len = gr.Slider(1.0, 7.0, value=5.5, step=0.1, label="Petal Length (cm)")
            p_wid = gr.Slider(0.1, 2.5, value=2.0, step=0.1, label="Petal Width (cm)")
            model_dd = gr.Dropdown(["gpt-4o-mini", "gpt-4o"], value="gpt-4o-mini", label="LLM Tier")
            temp_sl = gr.Slider(0.0, 1.0, value=0.2, step=0.1, label="Temperature")
            run_btn = gr.Button("Classify & Generate Explanation", variant="primary")

        with gr.Column(scale=3):
            ml_out = gr.Label(num_top_classes=3, label="Stage 1: Deterministic Classifier Output")
            llm_out = gr.Markdown(label="Stage 2: Streamed LLM Explanation")
            metrics_out = gr.Textbox(label="End-to-End Systems Telemetry", lines=4, interactive=False)

    run_btn.click(
        hybrid_predict_and_explain,
        inputs=[s_len, s_wid, p_len, p_wid, model_dd, temp_sl],
        outputs=[ml_out, llm_out, metrics_out],
    )

if __name__ == "__main__":
    hybrid_app.queue(max_size=CONFIG["service"]["max_queue_size"]).launch(
        server_name="127.0.0.1", server_port=7861
    )