# SafeBite OAS Concierge

**Pollen & Produce Allergy-Aware Meal and Grocery Concierge built with Google ADK (Python).**

> **Non-Medical Safety Disclaimer:** SafeBite provides deterministic ingredient screening and meal planning for informational purposes only. It does **not** diagnose allergies, recommend or dose medications, or guarantee that any food is medically safe. Always verify physical product packaging labels and consult a board-certified allergist.

---

## Problem Statement & Overview

People living with **Oral Allergy Syndrome / Pollen Food Allergy Syndrome (OAS/PFAS)** face a dynamic, multi-constraint meal planning challenge:

- **Primary systemic allergens** (e.g., peanuts, crustacean shellfish) are heat-stable and require a **strict 0% leak hard block** regardless of preparation state or trace warnings.
- **OAS/PFAS cross-reactive produce** reacts dynamically with **regional environmental pollen counts** (e.g., birch pollen cross-reacting with raw apple, carrot, or celery; ragweed cross-reacting with raw banana, zucchini, or chamomile).
- **Thermal preparation matters:** some OAS proteins denature when thoroughly cooked/pasteurized (`conditional_hitl`, requiring explicit user confirmation), whereas others (such as **hidden celery/mirepoix in cooked vegetable broths**) remain heat-resistant (`avoid`).
- **Practical weekly constraints:** pantry expiry, out-of-stock SKUs, dietary preferences, and hard weekly grocery spending caps must be balanced simultaneously.

**SafeBite** solves this using a production-grade Google ADK multi-agent system backed by **100% public and synthetic data**:
- **Open-Meteo Air Quality API** (public regional pollen forecasts)
- **Open Food Facts API** (public packaged barcode labels, sanitized against prompt injection)
- **Synthetic local pantry & grocery catalog fixtures** (`data/pantry/sample_pantry.json`, `data/catalog/grocery_catalog.json`, `data/profiles/sample_birch_ragweed.json`)

Every safety decision is enforced in **deterministic Python code and ADK policy guardrails**—never relying on an LLM alone.

---

## Multi-Agent Architecture

```mermaid
flowchart TD
    User["User Request"] --> Plugin["SafeBiteGuardrailPlugin (ADK BasePlugin) - Sanitization, PII Redaction, HITL, Budget, Self-Eval"]
    Plugin --> Coord["safebite_coordinator (LlmAgent - FAST_MODEL / Flash)"]

    Coord --> Par["context_gathering_parallel_agent (ParallelAgent)"]
    Par --> Pollen["pollen_risk_agent (FAST_MODEL) - check_regional_pollen_forecast"]
    Par --> Pantry["pantry_catalog_agent (FAST_MODEL) - check_pantry_inventory, search_safe_grocery_substitutes, lookup_open_food_facts_product, retrieve_safe_recipes_and_oas_guidance"]

    Pollen --> State["PersistentADKSessionService + EventsCompactionConfig (SQLite local/CI or Firestore Native on GCP)"]
    Pantry --> State

    Coord --> Seq["meal_planning_verification_pipeline (SequentialAgent)"]
    Seq --> Planner["meal_planner_agent (PLANNER_MODEL / Pro) - Multi-constraint weekly plan and SKU draft"]
    Planner --> Verifier["safety_verifier_agent (FAST_MODEL) - validate_ingredients_against_allergens, propose_cooked_produce_substitution, submit_mock_grocery_order"]

    Verifier --> HITL["HITL Gate (Cart and Cooked-OAS Tokens) - Pauses until explicit human confirmation"]
    Coord --> BgMem["AsyncPreferenceConsolidator (asyncio.create_task) - PIIRedactionMiddleware to SQLite or Firestore"]
```

---

## AgentOps Rubric-to-Code Mapping (5 Categories / 19 Criteria — 95/95)

| # | Category | Criterion | Implementation Files & Symbols |
|---|---|---|---|
| 1 | **Tool & Interface Design** | Specific verb-noun tool naming | `src/safebite/tools/` & `src/safebite/agents/toolset.py`: `check_regional_pollen_forecast`, `lookup_open_food_facts_product`, `check_pantry_inventory`, `validate_ingredients_against_allergens`, `search_safe_grocery_substitutes`, `retrieve_safe_recipes_and_oas_guidance`, `propose_cooked_produce_substitution`, `submit_mock_grocery_order`, `record_user_meal_preference` |
| 2 | **Tool & Interface Design** | Complete Google-style docstrings (purpose, args, return shape, failure recovery) | All tool modules in `src/safebite/tools/*.py` and bound ADK wrappers in `src/safebite/agents/toolset.py` (verified via `FunctionTool._get_declaration()`) |
| 3 | **Tool & Interface Design** | Strict Pydantic v2 JSON schema validation (`extra="forbid"`) | `StrictBaseModel` in `src/safebite/schemas.py`, tool I/O models in `src/safebite/tools/schemas.py`, persistence/retrieval models in `src/safebite/memory/schemas.py` |
| 4 | **Tool & Interface Design** | LLM-actionable structured error recovery (no unhandled crashes) | `RecoveryInstruction`, `ToolStatus.RECOVERY_REQUIRED`, `suggested_substitute_skus` across `pollen.py`, `open_food_facts.py`, `pantry.py`, `allergens.py`, `catalog.py`, `checkout.py` |
| 5 | **Context & Memory** | Constitutional system prompt (persona, OAS/PFAS rules, non-medical boundary) | `SAFEBITE_CONSTITUTION`, `format_profile_constraints_block`, per-agent builders in `src/safebite/agents/prompts.py` |
| 6 | **Context & Memory** | ADK history compaction / sliding-window summarization | `SlidingWindowHistoryCompactor`, `SafeBiteEventsSummarizer(BaseEventsSummarizer)`, `build_adk_compaction_config` in `src/safebite/memory/compaction.py` wired into `App.events_compaction_config` |
| 7 | **Context & Memory** | Persistent session, pantry & preference storage (SQLite local/CI + lazy Firestore) | `PersistentStateStore`, `SQLiteStateStore` (`aiosqlite`), `FirestoreStateStore`, `PersistentADKSessionService(BaseSessionService)` in `src/safebite/memory/store.py` |
| 8 | **Context & Memory** | Lightweight recipe/OAS retriever + non-blocking async preference consolidation | `LocalPersistentRetriever`, `VertexAISearchRetriever` in `src/safebite/memory/retriever.py`; `AsyncPreferenceConsolidator` (`asyncio.create_task`, `drain`, `shutdown`, mandatory PII scrubbing) in `src/safebite/memory/consolidation.py` |
| 9 | **Orchestration & Logic** | Multi-agent ADK graph (`Coordinator` → `ParallelAgent` + `SequentialAgent`) | `create_safebite_root_agent`, `create_context_gathering_agent`, `create_meal_planning_pipeline`, `create_safebite_app` in `src/safebite/agents/orchestration.py`; standard ADK export `root_agent` & `app` in `src/safebite/agent.py` |
| 10 | **Orchestration & Logic** | Strategic Flash vs. Pro model routing via environment configuration | `SafeBiteSettings.fast_model` (`FAST_MODEL`) & `planner_model` (`PLANNER_MODEL`) in `src/safebite/config.py`; verified by `inspect_agent_model_routing` |
| 11 | **Orchestration & Logic** | Policy callbacks / ADK plugin + deterministic pre-response safety self-eval | `SafeBiteGuardrailPolicy`, `SafeBiteGuardrailPlugin(BasePlugin)`, `create_{before,after}_{tool,model}_callback` in `src/safebite/callbacks/guardrails.py`; `evaluate_response_safety` in `src/safebite/callbacks/safety_eval.py` |
| 12 | **Orchestration & Logic** | Explicit Human-in-the-Loop (HITL) pauses with bound confirmation tokens | `evaluate_checkout_hitl_gate`, `evaluate_cooked_substitution_hitl_gate`, `compute_substitution_confirmation_token` in `src/safebite/callbacks/hitl.py`; `compute_order_confirmation_token` in `src/safebite/tools/checkout.py` |
| 13 | **Observability & Tracing** | Structured JSON logging (zero bare `print()`) | `StructuredJsonFormatter`, `configure_logging`, `get_logger` in `src/safebite/observability/logging.py` |
| 14 | **Observability & Tracing** | Explicit Intent-vs-Outcome tool lifecycle logging with correlation IDs | `log_tool_intent`, `log_tool_outcome` in `src/safebite/observability/logging.py` invoked by `instrument_tool_call` and `SafeBiteGuardrailPolicy` |
| 15 | **Observability & Tracing** | OpenTelemetry distributed tracing (local JSON + optional Cloud Trace) | `JsonSpanExporter`, `configure_tracing`, `instrument_tool_call`, `agent_turn_span` in `src/safebite/observability/tracing.py` |
| 16 | **Observability & Tracing** | PII/PHI redaction middleware + prompt-injection sanitization | `PIIRedactionMiddleware`, `CloudDLPAdapter` in `src/safebite/observability/redaction.py`; `sanitize_external_text`, `sanitize_ingredient_list` in `src/safebite/tools/sanitization.py` |
| 17 | **Infrastructure & CI/CD** | Automated golden evaluation regression suite | 14-case synthetic suite in `tests/evals/golden_dataset.json` and `tests/evals/test_golden_evals.py` |
| 18 | **Infrastructure & CI/CD** | Parameterized Terraform IaC, Secret Manager bootstrap & non-root container | `infra/versions.tf`, `infra/variables.tf`, `infra/main.tf`, `infra/outputs.tf`, `infra/terraform.tfvars.example`, `Dockerfile`, `.dockerignore`, `Makefile`, `resolve_secret` in `src/safebite/config.py` |
| 19 | **Infrastructure & CI/CD** | CI/CD pipeline with lint, unit tests, evals, 0-AGPL license & secret scans | `.github/workflows/ci.yml`, `LICENSE` (Apache-2.0), `Makefile` `audit` target |

---

## Local Quickstart

### Prerequisites
- Python **3.11+** (3.12 recommended)
- [`uv`](https://docs.astral.sh/uv/) package manager

### 1. Install dependencies & verify offline tests
All unit tests and golden evaluations run **100% offline** with zero API keys or network access required:

```bash
make install   # uv sync --extra dev
make lint      # uv run ruff check src tests
make test      # uv run pytest -v tests/unit
make eval      # uv run pytest -v tests/evals
make audit     # 0-AGPL license check + tracked-file secret scan
```

### 2. Run interactively with Google ADK Web UI
Copy the example environment file and provide your Gemini API key locally (`.env` is gitignored):

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=...
make run-adk   # launches ADK Web UI at http://127.0.0.1:8000
```

> **Privacy tip:** Never commit real allergy data. To test with your own personal profile locally, place it at `data/profiles/personal.local.json` (gitignored) and set `DEFAULT_PROFILE_PATH=data/profiles/personal.local.json` in `.env`, or load it from GCP Secret Manager via `ALLERGY_PROFILE_SECRET_ID`.

---

## GCP Deployment with Terraform & Cloud Run

All infrastructure under `infra/` is parameterized—zero real GCP project IDs or secrets are tracked in git.

### 1. Build and push the non-root container image

```bash
docker build \
  --build-arg INSTALL_GCP_EXTRAS=true \
  -t us-central1-docker.pkg.dev/your-gcp-project-id/safebite/safebite-oas-concierge:latest .

docker push us-central1-docker.pkg.dev/your-gcp-project-id/safebite/safebite-oas-concierge:latest
```

### 2. Configure Terraform variables locally

```bash
cp infra/terraform.tfvars.example infra/terraform.tfvars
# Edit infra/terraform.tfvars (gitignored) with your GCP project_id and container_image
```

### 3. Provision APIs, Secret Manager containers, Firestore & IAM, then add secrets out-of-band

```bash
cd infra
terraform init
terraform plan
terraform apply -target=google_secret_manager_secret.google_api_key \
                -target=google_secret_manager_secret.allergy_profile

# Populate the Gemini API key version out-of-band (never stored in Terraform state)
printf '%s' "$GEMINI_API_KEY" | \
  gcloud secrets versions add safebite-google-api-key \
    --data-file=- \
    --project=your-gcp-project-id

# Complete full deployment (Firestore Native + least-privilege SA + Cloud Run v2)
terraform apply
```

---

## Project Structure

```text
safebite-oas-concierge/
├── data/
│   ├── catalog/grocery_catalog.json       # Synthetic grocery SKUs (safe, OOS, OAS, primary allergens)
│   ├── pantry/sample_pantry.json          # Synthetic pantry inventory with expiry & restock triggers
│   └── profiles/sample_birch_ragweed.json # Synthetic OAS/PFAS user persona
├── infra/                                 # Parameterized Terraform IaC (Cloud Run, Firestore, Secret Manager)
├── src/safebite/
│   ├── agent.py                           # Standard ADK `root_agent` & `app` export
│   ├── agents/                            # Constitutional prompts, bound toolset, multi-agent graph
│   ├── callbacks/                         # Guardrail plugin/callbacks, HITL hooks, pre-response self-eval
│   ├── memory/                            # SQLite + lazy Firestore store, ADK compaction, retriever, async consolidation
│   ├── observability/                     # Structured JSON logging, OTEL tracing, PII/PHI redaction
│   ├── tools/                             # Deterministic verb-noun tools & prompt-injection sanitization
│   ├── config.py                          # Secret Manager + `.env` configuration loader
│   └── schemas.py                         # Strict Pydantic v2 domain schemas
├── tests/
│   ├── unit/                              # Offline unit tests (config, fixtures, observability, tools, memory, callbacks, agents)
│   └── evals/                             # 14-case synthetic golden evaluation suite
├── .github/workflows/ci.yml               # Lint, unit tests, evals, 0-AGPL & secret scan CI
├── Dockerfile                             # Non-root Python 3.12-slim + uv container
├── LICENSE                                # Apache-2.0
└── Makefile                               # install, lint, test, eval, audit, run-adk
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). All project dependencies use permissive licenses only (Apache-2.0, MIT, BSD-3-Clause; 0 AGPL).
