# Customer Churn Retention System

An ML-powered churn prediction system with SHAP explainability, a FastAPI backend, a
multi-agent retention-strategy pipeline, and a production RAG system backed by FAISS —
built as a full-stack AI/ML engineering portfolio project.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-orange)](https://shap.readthedocs.io/)
[![FAISS](https://img.shields.io/badge/VectorDB-FAISS-4B8BBE)](https://faiss.ai/)
[![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED)](https://www.docker.com/)

## What this is

Given a telecom customer's profile, the system:
1. **Predicts** churn probability with a model chosen by comparing 5 algorithms on ROC-AUC.
2. **Explains** the prediction with SHAP — which factors drove this specific score, in plain English.
3. **Reasons** about the risk with a 4-agent pipeline that retrieves relevant retention tactics
   from a FAISS-backed knowledge base and synthesizes a personalized retention strategy.

Everything is served through a FastAPI backend with a thin Streamlit frontend, both containerized.

## Architecture

```
                         ┌─────────────────────┐
                         │  Streamlit Frontend  │   (frontend/streamlit_app.py)
                         │   — HTTP client only │
                         └──────────┬───────────┘
                                    │ REST (JSON / multipart)
                                    ▼
                         ┌─────────────────────┐
                         │     FastAPI App      │   (app/main.py)
                         │  /predict  /predict-  │
                         │  batch  /recommend    │
                         │  /health              │
                         └──────────┬───────────┘
                                    │ Depends()
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                      ▼
   ┌────────────────────┐ ┌──────────────────┐  ┌────────────────────┐
   │ PredictionService   │ │ExplanationService │  │   ManagerAgent      │
   │ model.pkl +         │ │ SHAP explainer    │  │  (orchestrates ↓)   │
   │ preprocessor.pkl    │ │                    │  │                     │
   └────────────────────┘ └──────────────────┘  │ 1. ChurnAnalysisAgent│
                                                   │ 2. RetrievalAgent    │
                                                   │ 3. RecommendationAgent│
                                                   └──────────┬──────────┘
                                                              ▼
                                                   ┌────────────────────┐
                                                   │    RagService       │
                                                   │  FAISS vector_store/│
                                                   │  (built offline by  │
                                                   │  scripts/build_     │
                                                   │  vector_store.py)   │
                                                   └────────────────────┘
```

Offline (not on the request path):

```
data/raw/*.csv → ml_pipeline/preprocessing.py → ml_pipeline/train.py (5-model comparison)
             → ml_pipeline/tune.py (Optuna) → artifacts/{model,preprocessor,metadata}.pkl/json
             → ml_pipeline/explain.py → artifacts/shap/*.png

knowledge_base/*.md → scripts/build_vector_store.py → vector_store/ (persisted FAISS index)
```

## Project Structure

```
app/                     # FastAPI backend
  main.py                 # app factory + lifespan (loads model/SHAP/FAISS once at startup)
  config.py                # pydantic-settings — all paths/tunables, .env driven
  api/routes/              # predict.py, recommend.py, health.py
  api/deps.py               # dependency-injection providers
  agents/                   # the 4 agents (Phase 4)
  services/                 # prediction_service, explanation_service, rag_service
  schemas/                  # Pydantic request/response models
ml_pipeline/             # offline training pipeline (Phase 1 + 2)
  data_loader.py, preprocessing.py, models.py, train.py, tune.py, explain.py
artifacts/                # model.pkl, preprocessor.pkl, metadata.json, comparison/tuning
                           # reports, shap/*.png — committed so the project runs out-of-the-box
knowledge_base/           # retention playbooks (telecom, SaaS, banking, CRM, general)
vector_store/             # persisted FAISS index (committed, built offline)
scripts/build_vector_store.py
frontend/streamlit_app.py # thin HTTP client of the FastAPI backend
tests/                    # pytest — unit + integration
Dockerfile, Dockerfile.frontend, docker-compose.yml
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Get the data and train the model
python -m ml_pipeline.data_loader
python -m ml_pipeline.train        # compares 5 models, writes artifacts/model_comparison.json
python -m ml_pipeline.tune         # Optuna-tunes the winner, saves artifacts/model.pkl etc.
python -m ml_pipeline.explain      # SHAP global plots -> artifacts/shap/

# 2. Build the RAG index
python scripts/build_vector_store.py

# 3. Run the backend
uvicorn app.main:app --reload
# Swagger UI: http://localhost:8000/docs

# 4. Run the frontend (separate terminal)
BACKEND_URL=http://localhost:8000 streamlit run frontend/streamlit_app.py
```

`artifacts/` and `vector_store/` are committed to the repo, so steps 1–2 are optional if you
just want to run the API — they're only needed to retrain or re-ingest.

An optional `GROQ_API_KEY` (get one free at [console.groq.com](https://console.groq.com/))
unlocks LLM-synthesized recommendations; without it, `/recommend` still works via
deterministic template synthesis from the retrieved knowledge base — see [Phase 4](#phase-4--multi-agent-architecture).

## Phase 1 — ML Pipeline

Five models were trained on an identical preprocessed split (80/20, stratified,
`random_state=42`) and compared by ROC-AUC:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.735 | 0.501 | 0.794 | 0.614 | **0.842** |
| Random Forest | 0.773 | 0.564 | 0.639 | 0.599 | 0.836 |
| CatBoost | 0.765 | 0.543 | 0.730 | 0.623 | 0.836 |
| XGBoost | 0.766 | 0.548 | 0.666 | 0.601 | 0.826 |
| LightGBM | 0.761 | 0.542 | 0.644 | 0.589 | 0.820 |

**Logistic Regression won on ROC-AUC** — a deliberately honest result, not a cherry-picked
one. On a modestly-sized, mostly-categorical dataset like Telco churn (7,043 rows, heavily
one-hot-encoded), a well-regularized linear model with good feature engineering competes with
— and here slightly beats — tree ensembles. This is a real and common outcome in tabular ML,
and the pipeline is model-agnostic specifically so whichever model wins gets shipped, not
whichever one was expected to win.

**Hyperparameter tuning** (`ml_pipeline/tune.py`) ran a 40-trial Optuna study over the winning
model's regularization strength (`C`), 5-fold stratified CV on ROC-AUC. Result: `C=0.110`,
CV ROC-AUC 0.846, held-out test ROC-AUC 0.842 — confirming the untuned default was already
close to optimal for this model family (see `artifacts/tuning_results.json`).

**Feature engineering** (`ml_pipeline/preprocessing.py`), all inside one persisted
`sklearn.Pipeline`:
- `AvgMonthlySpend` = `TotalCharges / tenure` — a feature-interaction term
- `NumActiveServices` — count of subscribed add-ons, a bundling/stickiness signal
- `TenureGroup` — bucketed tenure so linear models can capture lifecycle-stage effects
- Missing values: median (numeric) / most-frequent (categorical) imputation
- Outliers: a custom `Winsorizer` clips numeric features to their [1st, 99th] percentile
  learned at fit time
- Categoricals: one-hot encoded with `handle_unknown="ignore"` for serving robustness

The **same pipeline object** is fit once and persisted (`artifacts/preprocessor.pkl`) —
training and serving can never drift apart because they use the identical fitted transformer.

**Model persistence**: `artifacts/model.pkl`, `artifacts/preprocessor.pkl`, and
`artifacts/metadata.json` (feature names, metrics, hyperparameters, training timestamp).
The shipped model is refit on the **full** dataset (train + test) with the tuned
hyperparameters after evaluation — the held-out test set is used only for reporting.

## Phase 2 — Explainable AI (SHAP)

- **Global**: `ml_pipeline/explain.py` generates a summary (beeswarm) plot, a bar feature-
  importance plot, and dependence plots for the top-3 features, saved to `artifacts/shap/`.
- **Local**: `app/services/explanation_service.py` builds one `shap.Explainer` at API startup
  (from a persisted 100-row background sample, so the container never needs the raw training
  CSV) and turns each prediction into ranked, human-readable factors:

```json
{
  "churn_probability": 0.87,
  "risk_level": "High",
  "top_factors": [
    {"feature": "num__tenure", "shap_value": 1.24, "direction": "increases_risk",
     "human_readable": "Tenure is increasing this customer's churn risk"},
    {"feature": "cat__Contract_Month-to-month", "shap_value": 0.29, "direction": "increases_risk",
     "human_readable": "Contract: Month-to-month is increasing this customer's churn risk"}
  ]
}
```

## Phase 3 — FastAPI Backend

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Single customer → churn probability, risk level, SHAP explanation |
| `POST` | `/predict-batch` | CSV upload → predictions + risk summary for every row |
| `POST` | `/recommend` | Runs the full multi-agent pipeline → retention strategy |
| `GET` | `/health` | Liveness + whether the model/vector store are loaded |

Design points:
- **Service layer**: routes never touch `joblib`/`shap`/FAISS directly — they depend on
  `PredictionService`, `ExplanationService`, `RagService` via FastAPI `Depends()`.
- **Dependency injection**: services/agents are constructed once in `app/main.py`'s `lifespan`
  and handed out through `app/api/deps.py`, not rebuilt per-request.
- **Config management**: every path and tunable lives in `app/config.py`
  (`pydantic-settings`, `.env`-driven) — no hardcoded strings in business logic.
- **Validation**: `CustomerInput` (Pydantic) rejects malformed requests before they reach the
  model — e.g. negative tenure returns `422` with a structured error, not a stack trace.
- **Error handling**: a global exception handler logs and returns a structured `500` instead
  of leaking internals; `/recommend` returns `503` (not a crash) if the vector store hasn't
  been built yet.
- **Docs**: Swagger UI at `/docs`, OpenAPI schema at `/openapi.json`, both automatic.

## Phase 4 — Multi-Agent Architecture

`POST /recommend` runs 4 agents (`app/agents/`) in sequence, orchestrated by the Manager Agent:

1. **ChurnAnalysisAgent** — buckets the prediction into Low/Medium/High risk against
   configurable thresholds and turns SHAP factors into plain-language reasoning.
2. **RetrievalAgent** — builds a query from the risk analysis (contract type, service mix,
   top risk factors) and searches the FAISS knowledge base via `RagService`.
3. **RecommendationAgent** — synthesizes a strategy from the retrieved tactics. Uses Groq's
   Llama-3 when `GROQ_API_KEY` is set for richer reasoning; **falls back to deterministic
   template synthesis** (built directly from the retrieved documents) when no key is set, or
   if the LLM call fails — so the endpoint is fully functional and demoable with zero secrets.
4. **ManagerAgent** — orchestrates 1→2→3 and aggregates the response:

```json
{
  "risk_level": "High",
  "churn_analysis": {"risk_level": "High", "churn_probability": 0.87, "reasoning": "..."},
  "retrieved_context": [{"source": "crm_playbooks", "content": "...", "relevance_score": 0.52}],
  "recommendation": {"recommended_actions": ["..."], "business_rationale": "...",
                      "estimated_impact": "...", "synthesized_by": "template"},
  "business_impact": "Estimated 15-25% reduction in churn probability if actioned within 7 days."
}
```

## Phase 5 — Production RAG

- **Knowledge base** (`knowledge_base/*.md`): 5 markdown files — telecom, SaaS, banking,
  general CRM playbooks, general retention guides — 26 self-contained tactic chunks total,
  replacing the previous hardcoded Python dict/string.
- **Ingestion** (`scripts/build_vector_store.py`, run offline): splits each file on its `##`
  section headers (so a tactic is never cut mid-sentence by a generic fixed-size splitter),
  embeds each chunk with `sentence-transformers/all-MiniLM-L6-v2`, and persists a FAISS index
  to `vector_store/` via `FAISS.save_local`.
- **Serving** (`app/services/rag_service.py`): the index is loaded **once** at API startup —
  never rebuilt per-request (the old code rebuilt an in-memory FAISS index from scratch on
  every agent instantiation, which doesn't scale).
- **Pipeline**: `Customer risk profile → query → embedding → FAISS search → top-k chunks →
  RecommendationAgent context → strategy`.

## Phase 9 — Docker & Deployment

```bash
# Build artifacts/ and vector_store/ locally first (see Quickstart), then:
docker compose up --build
# Backend:  http://localhost:8000/docs
# Frontend: http://localhost:8501
```

- `Dockerfile` — backend (`python:3.10-slim`, `libgomp1` for XGBoost/LightGBM, copies
  `app/`, `ml_pipeline/`, `artifacts/`, `knowledge_base/`, `vector_store/`, runs `uvicorn`).
- `Dockerfile.frontend` — Streamlit, talks to the backend via `BACKEND_URL`.
- `docker-compose.yml` — both services, backend on `:8000`, frontend on `:8501`.
- `.env.example` — `GROQ_API_KEY` and all `app/config.py` overrides.

Training is intentionally **not** part of the image build — artifacts are generated locally
(or in a one-off job) and the image just serves them. This keeps images small and reproducible
without needing a CI/CD pipeline.

### Deploying

**Render / Railway** (either platform, same idea):
1. Push the repo (with `artifacts/` and `vector_store/` committed).
2. Create a service from `Dockerfile` for the backend; set `GROQ_API_KEY` (optional) as a
   secret env var. Expose port `8000`.
3. Create a second service from `Dockerfile.frontend`; set `BACKEND_URL` to the backend
   service's public URL. Expose port `8501`.

**AWS EC2**:
```bash
# On the instance (Docker + docker compose installed):
git clone <repo> && cd customer-churn-agentic-retention-system
cp .env.example .env   # fill in GROQ_API_KEY if desired
docker compose up -d --build
# Open inbound SG rules for 8000 (API) and 8501 (frontend)
```

## Testing

```bash
pytest tests/ -v
```

20 tests: pure-unit (`test_preprocessing.py`, `test_agents.py` — no model/network needed),
and integration (`test_prediction_service.py`, `test_api.py`, `test_rag_service.py` — against
the real trained artifacts / vector store, `test_api.py` uses FastAPI's `TestClient` against
all 4 endpoints including the no-API-key `/recommend` fallback path).

## Design Decisions & Scalability

- **Why a service layer + DI instead of importing joblib directly in routes?** Testability
  (routes are trivially mockable) and so swapping the model/vector-store implementation never
  touches route code — the same reason a real backend team would insist on it in review.
- **Why refit the final model on 100% of the data?** The held-out test set's only job is to
  produce an honest metric. Once that's reported, throwing away 20% of the training signal
  for the shipped model is pure waste — a standard, defensible practice, not data leakage
  (the test set is never used to *select* hyperparameters or *evaluate* the final artifact).
- **Why degrade gracefully instead of requiring Groq?** A portfolio project that 500s without
  a specific paid API key is a worse demo than one that's honest about what's template-
  synthesized vs. LLM-synthesized. `synthesized_by` in the response makes this explicit rather
  than hiding it.
- **Why FAISS loaded once at startup instead of per-request?** Embedding + index construction
  is the expensive part of RAG; rebuilding it on every request (as the original code did) is
  an O(request) cost that should be O(1) — the standard "build offline, serve read-only" RAG
  pattern.
- **What would change at real scale?** Model serving would move behind a dedicated inference
  service (or batch scoring job) if request volume grew past a single process; the FAISS
  index would move to an approximate-nearest-neighbor index (HNSW) or a managed vector DB
  (pgvector/Pinecone) past a few hundred thousand documents; and `PredictionService`'s
  in-process model load would become a versioned model registry (e.g. MLflow) if multiple
  models needed to be A/B tested — none of which the current scale (a 7K-row dataset, a
  26-chunk KB) justifies today.

## Resume Bullet Points

- Built an end-to-end ML system comparing 5 classification algorithms (Logistic Regression,
  Random Forest, XGBoost, LightGBM, CatBoost) with Optuna-based hyperparameter tuning,
  selecting the production model by ROC-AUC via a reusable `sklearn.Pipeline` with custom
  feature-engineering and outlier-handling transformers.
- Implemented SHAP-based explainability (global + local) integrated directly into API
  responses, translating model internals into human-readable, per-customer risk factors.
- Designed and built a 4-agent orchestration system (Churn Analysis → Retrieval →
  Recommendation → Manager) with graceful LLM degradation, decoupling the system's
  correctness from any single third-party API's availability.
- Built a production RAG pipeline (sentence-transformers embeddings + persisted FAISS index)
  replacing hardcoded business rules with a real offline-ingestion / online-retrieval
  architecture.
- Designed a FastAPI backend with a clean service layer, dependency injection, centralized
  configuration, and structured error handling — decoupled from a containerized Streamlit
  frontend via a documented REST contract.
- Containerized the full stack (Docker + docker-compose) with a documented deployment path
  to Render/Railway/EC2.

## License

MIT — see [LICENSE](LICENSE).
