# FinPulse AI

**Live Demo:** https://finpulse-ai-1-eudb.onrender.com/

An AI-powered personal & team expense intelligence system combining a sub-millisecond deterministic rule engine, optional LLM structured extraction fallback, human-in-the-loop merchant overrides, spend anomaly detection, and a dark-minimalist FastAPI dashboard.

## Architecture

```mermaid
flowchart LR
    IN["Raw SMS / UPI Alert / CSV"] --> PARSE["Deterministic Parser & Rules"]
    OVR[("SQLite merchant_overrides")] --> PARSE
    PARSE -->|"confidence >= 0.75"| GUARD["Anomaly Guardrails"]
    PARSE -->|"ambiguous or confidence < 0.75"| GATE{"LLM_API_KEY configured?"}
    GATE -->|"Yes"| LLM["OpenAI-Compatible JSON Schema + Pydantic Validation"]
    GATE -->|"No"| HEUR["Local Heuristic Fallback"]
    LLM -->|"Success"| GUARD
    LLM -->|"Timeout or Malformed JSON"| HEUR
    HEUR --> GUARD
    GUARD -->|"Duplicate / 2.5x Spike / Budget 90%-100%"| DB[("SQLite expenses & budgets")]
    DB --> API["FastAPI REST API & Dark Dashboard"]
    API -->|"User Re-classifies Badge"| OVR
```

## Quickstart

### 1. Install

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e .
```

### 2. Configure (Optional)

FinPulse AI works **100% offline** with zero API keys. To enable the LLM structured fallback for ambiguous merchants:

```bash
cp .env.example .env
# Set LLM_API_KEY, and optionally LLM_MODEL (default: gpt-4o-mini) and DB_PATH (default: finpulse.db)
```

### 3. Load Demo Data & Start the Server

```bash
# Optional: pre-seed realistic sample budgets & transactions via CLI
python -m finpulse.seed --demo

# Start FastAPI + interactive dashboard
uvicorn finpulse.api:app --reload
```

Open `http://127.0.0.1:8000` in your browser (or click **Load Demo Data** directly in the top-right header).

### 4. Run Tests & Extraction Benchmark

```bash
pytest -v
python -m evals.eval_extraction
```

## Evaluation Results

Measured offline (`LLM_API_KEY` unset) across the 25-sample benchmark in [`evals/eval_extraction.py`](evals/eval_extraction.py) covering UPI VPA alerts, bank card swipes, NetBanking debits, split/cashback edge cases, unprefixed amounts, and ambiguous merchants:

| Metric | Score | Accuracy / Value |
| --- | --- | --- |
| Merchant Extraction | 25/25 | 100.0% |
| Amount Extraction | 25/25 | 100.0% |
| Date Extraction | 25/25 | 100.0% |
| Payment Mode Extraction | 25/25 | 100.0% |
| Category Classification (Offline) | 23/25 | 92.0% |
| Average Extraction Latency | — | 0.152 ms |

### Fallback Distribution (Offline Run)

| Extraction Source | Count | Share |
| --- | --- | --- |
| `rule` | 22 | 88.0% |
| `user_override` | 0 | 0.0% |
| `ai_fallback` | 0 | 0.0% |
| `heuristic_fallback` | 3 | 12.0% |

*The 2 offline misclassifications are intentionally ambiguous local vendor names (`Kaveri Artisans Collective`, `UrbanCraft Decor`) that fall below the `0.75` rule confidence threshold—routing to the LLM fallback when `LLM_API_KEY` is configured or resolving permanently on first user correction.*

## Design Trade-offs

- **Deterministic Rules First vs. LLM-Everywhere:** Common UPI handles, food delivery, transit, utilities, and subscriptions resolve locally in `< 0.2 ms` at zero marginal token cost. External `/chat/completions` calls are gated behind `confidence < 0.75` or missing core fields (`merchant`/`amount`), keeping p50 latency negligible and preserving full offline availability.
- **Human-in-the-Loop Merchant Overrides:** Re-classifying any transaction (`PATCH /api/expenses/{id}/category`) normalizes the merchant key and persists a `merchant_overrides` entry. Subsequent transactions from that vendor resolve at `1.0` confidence via `user_override` before regex rules or LLM fallbacks ever execute.
- **Strict Pydantic Validation Against Hallucinated Schemas:** All LLM responses use `response_format={"type": "json_schema", "strict": True}` and are validated through `_LLMExpensePayload` (enforcing positive `amount`, valid `Category` enum membership, and bounded `confidence`). Malformed JSON, schema violations, or network errors trigger bounded retries followed by deterministic heuristic recovery—never corrupting SQLite state.

## API Overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Single-page dark minimalist dashboard |
| `POST` | `/api/expenses/parse` | Parse & ingest single SMS, batch lines, or CSV |
| `GET` | `/api/expenses` | List expenses (`month`, `category`, `anomalies_only`) |
| `PATCH` | `/api/expenses/{id}/category` | Re-classify expense & save `merchant_override` |
| `GET` | `/api/summary?month=YYYY-MM` | Monthly spend, budgets, anomalies & source stats |
| `POST` | `/api/budgets` | Set/update monthly category budget limit |
| `POST` | `/api/demo/seed` | Seed realistic sample transactions & budgets |
