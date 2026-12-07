# SafeBite OAS Concierge — Agent Development Rules

## Project Goal
Build **SafeBite**, a Pollen & Produce Allergy-Aware Meal and Grocery Concierge using Google ADK (Python).
It uses 100% public/synthetic data (Open-Meteo Pollen API, Open Food Facts API, and a local synthetic pantry/grocery catalog) to plan safe weekly meals and build a mock grocery cart for users with Oral Allergy Syndrome / Pollen Food Allergy Syndrome (OAS/PFAS).

## Non-Negotiable Security, Privacy & Compliance Rules (Public GitHub Repo)
1. **Zero proprietary or internal data:** Never include internal URLs, corporate identifiers, or real GCP project IDs in any tracked file. Parameterize project IDs via environment variables and Terraform variables.
2. **Zero real personal health data in git:** All committed profiles and tests MUST use synthetic personas under `data/profiles/sample_*.json`. Real personal allergy profiles live ONLY in `data/profiles/personal.local.json` (gitignored) or GCP Secret Manager.
3. **Zero hardcoded secrets:** Never hardcode API keys or tokens. Load secrets via GCP Secret Manager with a local `.env` fallback. Commit `.env.example` and `terraform.tfvars.example` only.
4. **Always maintain `.gitignore`:** Ensure `.env`, `*.local.json`, `*.db`, `*.sqlite*`, `terraform.tfstate*`, `terraform.tfvars`, and `__pycache__/` are gitignored before the first commit.
5. **Untrusted external data:** Sanitize all text returned by external APIs (e.g., Open Food Facts ingredient strings) and validate outputs against strict Pydantic schemas to defend against prompt injection.
6. **Non-medical safety boundary:** Never diagnose allergies, recommend medications, or guarantee a food is medically safe. Always enforce allergen checks in deterministic Python code—never rely on the LLM alone.
7. **No AI author or co-author tags in git commits:** Never list any AI tool or model as a git commit author or in `Co-Authored-By:` trailers in commit messages.
8. **No AGPL dependencies (permissive licenses only):** Never add AGPL or other restrictive/copyleft-viral licensed packages. Prefer permissive licenses (Apache-2.0, MIT, BSD-3-Clause) and state the license of any new dependency before adding it.

## Architecture & Rubric Checklist (Target: 95/95)

### 1. Tool & Interface Design
- Give every tool a highly specific verb-noun name (e.g., `check_regional_pollen_forecast`, `validate_ingredients_against_allergens`, `search_safe_grocery_substitutes`, `submit_mock_grocery_order`).
- Include complete Google-style docstrings explaining purpose, arguments, return shape, and failure recovery.
- Validate all tool inputs and outputs with strict Pydantic v2 `BaseModel` JSON schemas.
- Return structured, LLM-actionable recovery instructions on errors (e.g., out-of-stock item returns safe substitute SKUs; allergen hit explains the conflicting pollen/food trigger) instead of crashing.

### 2. Context & Memory
- Define a clear constitutional system prompt (persona, OAS/PFAS cross-reactivity awareness, strict safety/non-medical rules).
- Implement ADK history compaction / sliding-window summarization to prevent context bloat.
- Persist session state, pantry inventory, and user preferences in a persistent DB (SQLite for local/CI mode, Firestore/Vertex AI option for GCP).
- Consolidate long-term meal preferences asynchronously in the background (`asyncio.create_task`) without blocking user responses.

### 3. Orchestration & Logic
- Use ADK multi-agent patterns: a Coordinator agent orchestrating a `ParallelAgent` (Pollen Risk Agent + Pantry/Catalog Agent) and a `SequentialAgent` (Meal Planner → Safety Verifier).
- Route models via configurable env vars: `FAST_MODEL` (Gemini Flash) for routing/API lookups and `PLANNER_MODEL` (Gemini Pro) for multi-constraint meal planning.
- Implement ADK policy callbacks (`before_tool_callback` / `after_tool_callback`) enforcing deterministic primary-allergen blocking, cross-reactivity warnings, and a weekly budget cap.
- Implement explicit Human-in-the-Loop (HITL) confirmation stops before `submit_mock_grocery_order` or any conditional cooked-produce substitution.

### 4. Observability & Tracing
- Use structured JSON logging (never bare `print()`).
- Log explicit **Intent** (before tool execution) and **Outcome** (after tool execution) events for every tool call.
- Instrument agent turns and tool calls with OpenTelemetry spans (local console/JSON exporter + Cloud Trace exporter when configured).
- Run a PII/PHI redaction middleware (Cloud DLP API adapter with deterministic regex/entity fallback) to scrub names, addresses, emails, phone numbers, and personal health notes before writing to logs or memory.

### 5. Infrastructure & CI/CD
- Include a golden evaluation test suite (`tests/evals/`) verifying: 0% primary-allergen leaks, budget cap enforcement, HITL pause before checkout, PII redaction in logs, and guided error recovery.
- Provide Terraform IaC (`infra/`) for Secret Manager, Firestore, Cloud Run, and a least-privilege service account, plus a `Dockerfile`.
- Add a GitHub Actions workflow (`.github/workflows/ci.yml`) that runs unit/eval tests and checks for leaked secrets.

## Working Style
- Build incrementally phase by phase; keep diffs clean and run `pytest` after every change.
- Ask before installing heavy dependencies or executing `git push`.
