# Agentic AI Teacher

An interactive, production-grade **Agentic AI Visual Tutor** for middle schoolers (grades 6–8) built with **Google Agent Development Kit (ADK) for Python**, **FastAPI**, and **Mermaid.js**. Instead of dense walls of text, every concept is taught with a 2–3 sentence everyday analogy on the left and a validated `<= 7`-node visual diagram on the right.

---

## Architecture

```mermaid
flowchart TB
    Student["Middle-School Student Browser (Two-Pane Mermaid.js UI)"]
    FastAPI["FastAPI Web Service (/api/chat, /api/confirm, /api/progress)"]
    Plugin["AgentOpsPlugin (Cloud DLP + Regex PII Scrubber, Safety Settings, OTel + JSON Logs)"]
    Coord["tutor_coordinator (gemini-3.8-flash)"]
    Seq["explain_and_diagram_pipeline (SequentialAgent)"]
    Explainer["1. concept_explainer_agent (gemini-4-neon)"]
    Architect["2. diagram_architect_agent (gemini-4-neon)"]
    CriticLoop["3. clarity_critic_loop (LoopAgent, max_iterations=2, gemini-3.8-flash)"]
    ProgAgent["progress_and_export_agent (gemini-3.8-flash + HITL Confirmation)"]
    Persistence["DatabaseSessionService / VertexAiSessionService + Async Memory Consolidation"]

    Student <-->|"JSON + HITL Approval"| FastAPI
    FastAPI --> Plugin
    Plugin --> Coord
    Coord --> Seq
    Coord --> ProgAgent
    Seq --> Explainer --> Architect --> CriticLoop
    Coord -.->|"asyncio.create_task"| Persistence
```

### Core Capabilities

- **Pedagogy Constitution (`app/prompts.py`)**: Grade 6–8 voice, everyday analogies, max 3 short bullets + 1 diagram, zero academic buzzwords, explicit off-topic/unsafe refusals, and `{student_level?}` / `{learned_concepts?}` session state templating.
- **Multi-Agent + Tiered Model Routing (`app/agent.py`)**:
  - `tutor_coordinator` (`FAST_MODEL`, `gemini-3.8-flash`) routes turns and triggers `EventsCompactionConfig` history compaction.
  - `explain_and_diagram_pipeline` (`SequentialAgent`) chains `concept_explainer_agent` (`REASONING_MODEL`), `diagram_architect_agent` (`REASONING_MODEL`), and `clarity_critic_loop` (`LoopAgent`, `max_iterations=2`, `include_contents="none"` reading explicit `{draft_explanation}`).
  - `progress_and_export_agent` (`FAST_MODEL`) wraps `record_concept_mastery` and Human-in-the-Loop gated `export_study_guide` & `reset_learning_progress` (`require_confirmation=True`).
- **Privacy, Guardrails & AgentOps (`app/security/`, `app/plugins/`, `app/telemetry.py`)**:
  - Pre-model PII scrubbing via Google Cloud DLP (`DLP_ENABLED=true`) + deterministic offline regex fallback (emails, phone numbers, SSNs, self-introduced names and schools).
  - Structured `structlog` JSON telemetry (`session_id`, `user_id`, `agent_name`, `tool_name`, `latency_ms`, `correlation_id`) + OpenTelemetry `CloudTraceSpanExporter` (`CLOUD_TRACE_ENABLED=true`).
- **Persistent Sessions & Off-Path Memory (`app/services.py`)**:
  - Uses `VertexAiSessionService` + `VertexAiMemoryBankService` when `AGENT_ENGINE_ID` is set, or `DatabaseSessionService` (Cloud SQL Postgres / SQLite) + `SqliteMemoryService` otherwise—never `InMemorySessionService` in application paths.

---

## Local Quickstart

1. **Configure local environment** (never committed to git):
   ```bash
   cp .env.example .env
   # Edit .env and set GOOGLE_CLOUD_PROJECT=your-gcp-project-id
   gcloud auth application-default login
   ```

2. **Install dependencies with `uv`**:
   ```bash
   uv sync
   ```

3. **Run the Two-Pane Visual Tutor Web App** (`http://localhost:8080`):
   ```bash
   uv run uvicorn app.web.server:app --host 0.0.0.0 --port 8080 --reload
   ```

4. **Or launch the ADK Developer Web UI**:
   ```bash
   uv run adk web .
   ```

---

## Automated Tests & Golden Evaluation Suite

```bash
# Lint & enforce zero print() usage across app/
uv run ruff check .

# Run unit, guardrail, PII, HITL, and FastAPI TestClient suites
uv run pytest -v

# Run deterministic offline golden eval & schema checks (CI safe, no network required)
uv run python tests/eval/run_eval.py --offline

# Run live LLM-backed ADK golden evaluation against Vertex AI
uv run python tests/eval/run_eval.py --live
# Or directly with the ADK CLI:
uv run adk eval app tests/eval/agentic_tutor.evalset.json --config_file_path=tests/eval/test_config.json
```

---

## Cloud Deployment (Cloud Run + Terraform + Cloud Trace)

### Option A: ADK CLI One-Step Cloud Run Deploy (with Cloud Trace)

```bash
uv run adk deploy cloud_run \
  --project=your-gcp-project-id \
  --region=us-central1 \
  --service_name=agentic-ai-teacher \
  --trace_to_cloud \
  --otel_to_cloud \
  app
```

### Option B: Production Container + Terraform IaC

1. **Build and push container image with Cloud Build**:
   ```bash
   gcloud builds submit . \
     --tag=us-central1-docker.pkg.dev/your-gcp-project-id/agentic-ai-teacher/web:latest \
     --project=your-gcp-project-id \
     --quiet
   ```

2. **Provision least-privilege Service Account, IAM, Secret Manager, and Cloud Run via Terraform**:
   ```bash
   cd infra/terraform
   terraform init
   terraform plan \
     -var="project_id=your-gcp-project-id" \
     -var="region=us-central1" \
     -var="container_image=us-central1-docker.pkg.dev/your-gcp-project-id/agentic-ai-teacher/web:latest"
   terraform apply \
     -var="project_id=your-gcp-project-id" \
     -var="region=us-central1" \
     -var="container_image=us-central1-docker.pkg.dev/your-gcp-project-id/agentic-ai-teacher/web:latest"
   ```

3. **Populate the `DATABASE_URL` secret version out-of-band** (never store secret values in `.tf`):
   ```bash
   # Add your Postgres / Cloud SQL async connection string via gcloud secrets versions add,
   # then re-apply with -var="mount_database_secret_env=true".
   ```
