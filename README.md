# ShopGuard Ops Agent (NovaCart Synthetic E-Commerce Support & Refund Ops)

A strictly synthetic **Enterprise Agent** built with **Google ADK (Python)** and scaffolded with **`agents-cli`**, demonstrating production-grade AgentOps engineering across tool design, context & memory, multi-agent orchestration, observability, and Terraform IaC.

> **Security Notice**: All orders, customers, policies, and ledgers in this repository belong to the fictional **NovaCart** storefront. Zero proprietary code, internal URLs, real customer data, or hardcoded credentials exist in this project.

## Architecture

```mermaid
flowchart TD
    User["Customer / Supervisor"] --> Plugin["ShopGuardPolicyPlugin (BasePlugin)\nPrompt-Injection Defense · PII Redaction · Intent vs Outcome Audit"]
    Plugin --> Coord["shopguard_coordinator (Gemini 2.5 Flash)\nConstitutional System Prompt · State Init"]
    Coord --> Pipeline["resolution_pipeline (SequentialAgent)"]
    subgraph Pipeline
        direction TB
        Par["parallel_investigation_agent (ParallelAgent)"]
        Par --> Lookup["order_lookup_specialist\n(Gemini 2.5 Flash)"]
        Par --> Policy["policy_research_specialist\n(Gemini 2.5 Flash · SQLite Vector Store)"]
        Lookup --> Planner["policy_reasoning_planner\n(Gemini 2.5 Pro · Strategic Routing)"]
        Policy --> Planner
        Planner --> Exec["refund_execution_agent (Gemini 2.5 Flash)\nHITL Confirmation > $100 & Disputes"]
        Exec --> Critic["response_self_evaluator\n(Self-Eval Grounding & PII Critic)"]
    end
    Exec -.-> AsyncMem["AsyncMemoryConsolidator\n(Background asyncio.Task + PII Redactor)"]
    Coord -.-> SessionDB["DatabaseSessionService\n(Cloud SQL Postgres / Local SQLite)"]
    Plugin -.-> OTel["OpenTelemetry + Structured JSON Logs\n(Cloud Trace & Cloud Logging)"]
```

## 95-Point AgentOps Rubric Coverage Matrix

| Category | Criteria | Implementation Evidence |
| --- | --- | --- |
| **1. Tool & Interface Design** | Comprehensive Tool Docstrings | [`app/tools/order_tools.py`](app/tools/order_tools.py) — Google-style docstrings documenting purpose, args, constraints, return schema, and failure modes. |
| | Descriptive Naming | Specific action-oriented tool names: `lookup_customer_order_details`, `search_refund_policy_knowledge_base`, `check_refund_eligibility_and_limits`, `issue_instant_customer_refund`, `create_high_priority_dispute_ticket`, `flag_suspicious_order_for_fraud_review`, `save_customer_preference_to_memory`. |
| | Explicit JSON Schemas | [`app/schemas/tool_schemas.py`](app/schemas/tool_schemas.py) — Strict Pydantic v2 `BaseModel` request/response schemas (`extra="forbid"`, regex patterns, bounds, `Literal`s). |
| | Guided Error Handling | `ToolErrorResponse` returns machine-readable `error_code`, `message`, `retryable`, and explicit `recovery_instructions` back to the LLM instead of crashing. |
| **2. Context & Memory** | Robust System Instructions | [`app/prompts/constitution.py`](app/prompts/constitution.py) — Constitutional prompts defining persona, domain rules, hard constraints, escalation rules, and state injection. |
| | History Compaction | [`app/memory/compaction.py`](app/memory/compaction.py) & [`app/agent.py`](app/agent.py) — ADK `EventsCompactionConfig` (`LlmEventSummarizer`), `ContextCacheConfig`, and deterministic `SlidingWindowContextCompactor`. |
| | Persistent Session State | [`app/app_utils/services.py`](app/app_utils/services.py) (`DatabaseSessionService` on Cloud SQL Postgres / local SQLite) + [`app/memory/vector_store.py`](app/memory/vector_store.py) (persistent SQLite policy vector store). |
| | Async Memory Operations | [`app/memory/async_memory.py`](app/memory/async_memory.py) — `AsyncMemoryConsolidator` schedules PII-scrubbed background `asyncio.Task` writes without blocking responses. |
| **3. Orchestration & Logic** | Multi-Agent Patterns | [`app/agents/specialists.py`](app/agents/specialists.py) & [`app/agent.py`](app/agent.py) — Coordinator + `SequentialAgent` + `ParallelAgent` + specialist agents in ADK. |
| | Strategic Model Routing | [`app/config/model_router.py`](app/config/model_router.py) — Routes fast tasks (`coordinator`, lookup, RAG, compaction, self-eval) to `gemini-2.5-flash` and complex policy/fraud reasoning to `gemini-2.5-pro`. |
| | Guardrails & Policy Plugins | [`app/plugins/guardrails_plugin.py`](app/plugins/guardrails_plugin.py) (`ShopGuardPolicyPlugin(BasePlugin)`) + `response_self_evaluator` critic for prompt-injection defense, output PII scrubbing, and self-evaluation. |
| | Human-in-the-Loop Hooks | [`app/tools/order_tools.py`](app/tools/order_tools.py) & [`app/agent.py`](app/agent.py) — `ResumabilityConfig(is_resumable=True)`, `FunctionTool(..., require_confirmation=...)`, and `tool_context.request_confirmation(...)` pausing refunds > \$100 and all dispute tickets. |
| **4. Observability & Tracing** | Structured JSON Logging | [`app/observability/logging.py`](app/observability/logging.py) — `StructuredJsonFormatter` emits Cloud Logging–compatible JSON with OpenTelemetry `trace_id`/`span_id` (zero `print()` statements). |
| | Intent vs. Outcome Capture | [`app/observability/audit.py`](app/observability/audit.py) & `ShopGuardPolicyPlugin` — Paired `AGENT_TOOL_INTENT` (before execution) and `AGENT_TOOL_OUTCOME` (after execution) logs with correlation IDs and latency. |
| | Distributed Tracing | [`app/observability/tracing.py`](app/observability/tracing.py) & [`app/app_utils/telemetry.py`](app/app_utils/telemetry.py) — OpenTelemetry spans linked across requests, agents, tools, and memory tasks with GCP Cloud Trace exporter. |
| | PII Redaction | [`app/observability/pii_redactor.py`](app/observability/pii_redactor.py) — Google Cloud DLP (`google-cloud-dlp`) de-identification with deterministic local regex/field scrubber before logging and memory persistence. |
| **5. Infrastructure & CI/CD** | Automated Evaluation Suites | [`tests/eval/datasets/basic-dataset.json`](tests/eval/datasets/basic-dataset.json), [`tests/eval/eval_config.yaml`](tests/eval/eval_config.yaml), [`tests/unit/test_shopguard.py`](tests/unit/test_shopguard.py), and [`.github/workflows/pr_checks.yaml`](.github/workflows/pr_checks.yaml). |
| | Infrastructure as Code | [`deployment/terraform/`](deployment/terraform/) (Cloud Run, Cloud SQL, Secret Manager, BigQuery telemetry, WIF, GitHub CI/CD) + [`agents-cli-manifest.yaml`](agents-cli-manifest.yaml). |
| | Secure Secret Management | [`app/config/secrets.py`](app/config/secrets.py) (`google-cloud-secret-manager`) + Terraform `google_secret_manager_secret` / `secret_key_ref` bindings. |

## Quickstart

### 1. Install dependencies & run offline tests
```bash
uv sync --dev --extra lint
uv run ruff check app tests
uv run pytest tests/unit -v
```

### 2. Run the ADK playground locally
Copy `.env.example` to `.env`, configure either Vertex AI (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_GENAI_USE_VERTEXAI=true`) or Google AI Studio (`GEMINI_API_KEY`), and run:
```bash
agents-cli playground
```

### 3. Run the automated evaluation suite
```bash
agents-cli eval run
```

### 4. Provision Google Cloud infrastructure (Terraform + `agents-cli`)
```bash
agents-cli infra single-project --project <YOUR_GCP_PROJECT_ID>
agents-cli deploy
```
