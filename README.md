# M.Tech Lab: End-to-End ML & LLM Deployment with Gradio

A comprehensive, hands-on postgraduate lab bridging experimental machine learning and production AI systems engineering. Students progress from packaging a deterministic Scikit-Learn classification pipeline into an observable web service to extending the same architecture into a streaming, hybrid ML + LLM application with latency and token cost telemetry.

---

## Project Objectives
* **Bridge Research to Production:** Separate offline model training from stateless online inference using serialized pipelines and externalized configurations.
* **Enforce Systems Reliability:** Implement startup model loading, schema/boundary validation, confidence thresholding, `/health` status probes, structured JSON logging, and request queuing.
* **Evaluate Serving Economics:** Compare deterministic tabular ML execution (`<100 ms`, `$0` token cost) against autoregressive LLM streaming by measuring **Time to First Token (TTFT)**, **Time Per Output Token (TPOT)**, token usage, and per-request dollar costs.

---

## Curriculum & Subject Module Mapping

| Subject Module | Project Artifact / File | Implementation Details |
| :--- | :--- | :--- |
| **1. Introduction to ML Model Deployment** | `train.py` vs. `app_ml.py` | Separates offline training from online serving; amortizes cold-start overhead by loading model binaries once at startup. |
| **2. Model Artifacts, Dependencies & Configuration** | `artifacts/`, `requirements.txt`, `config.yaml` | Bundles preprocessing (`StandardScaler`) and inference (`RandomForestClassifier`) into an atomic `Pipeline` (`iris_pipeline.joblib`), emits a SHA-256 checksum and schema contract (`model_metadata.json`), and externalizes thresholds/pricing. |
| **3. From Trained Model to Deployable Application** | `app_ml.py` (`run_inference`) | Validates input dimensions and boundary constraints (`NaN`/negative checks) and triggers low-confidence alerts (`confidence < 0.65`). |
| **4. Introduction to Gradio for ML/AI Interfaces** | `gr.Blocks`, `gr.Tab`, `gr.Slider`, `gr.Label`, `gr.JSON` | Builds a multi-tab UI separating end-user inference from operational health inspection, with automatic REST API endpoints. |
| **5. Connecting Trained ML Models to Interactive Apps** | `btn.click(...)`, `hybrid_predict_and_explain(...)` | Maps interactive UI sliders into NumPy feature arrays and renders class posterior probabilities (`predict_proba`) in real time. |
| **6. Basic Logging & Application Status/Health** | `logs/service_telemetry.log`, `health_probe()` | Emits structured JSON audit logs (`req_id`, `latency_ms`, `confidence`, `alert`) and exposes a `/health` tab reporting uptime, model version, and startup diagnostics. |
| **7. Deployment Considerations for ML Applications** | `.queue(max_size=16)`, `.gitignore` | Prevents thread exhaustion under concurrent student traffic via request queuing, isolates dependencies (`myenv`), and excludes runtime logs/secrets from version control. |
| **8. Deploying LLM-Powered Applications with Gradio** | `app_llm_hybrid.py` (`yield` streaming) | Implements Server-Sent Events (SSE) token streaming (`yield`) and chains Stage 1 tabular predictions into Stage 2 LLM prompt grounding. |
| **9. LLM Selection, Latency, Token Usage & Cost** | `config.yaml`, `compute_cost()`, streaming handlers | Decomposes latency into **TTFT** and **TPOT**, tracks prompt/completion tokens, and computes live cost estimates across model tiers (`gpt-4o-mini` vs. `gpt-4o`). |
| **10. End-to-End Hands-On Capstone** | `app_ml.py` $\rightarrow$ `app_llm_hybrid.py` | Guides students from serving a local Scikit-Learn classifier to extending the identical config/logging backbone into an observable hybrid ML + LLM system. |

---

## Repository Structure

```text
ml_deployment_gradio/
├── artifacts/                    # Generated model binary & schema contract
│   ├── iris_pipeline.joblib      # Serialized Scikit-Learn Pipeline (Scaler + RF)
│   └── model_metadata.json       # SHA-256 checksum, feature schema & version contract
├── logs/                         # Structured JSON telemetry logs (git-ignored)
│   └── service_telemetry.log     # Runtime audit trail for ML & LLM requests
├── config.yaml                   # Externalized thresholds, model paths & LLM pricing
├── requirements.txt              # Compatible Python dependencies
├── train.py                      # Offline training & artifact generation script
├── app_ml.py                     # Lab 1: Deterministic ML service with health & queueing
├── app_llm_hybrid.py             # Lab 2: Hybrid ML + streaming LLM with cost telemetry
├── .gitignore                    # Excludes virtual environments, cache & runtime logs
├── LICENSE                       # Repository license
└── README.md                     # Lab documentation & quickstart guide