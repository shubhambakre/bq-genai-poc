# bq-genai-poc — Guardrailed BigQuery NL-to-SQL Assistant

[![CI](https://github.com/shubhambakre/bq-genai-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/shubhambakre/bq-genai-poc/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Natural-language-to-SQL reference POC for BigQuery with strict read-only SQL guardrails, cost-cap checks, transparent SQL display, and configurable `MODEL_NAME` (default `gemini-2.5-flash`). Mirrors the public-safe architecture behind a 550M-SKU production NL-to-SQL system.

Design Doc: [shubhambakre.com/case-studies/nl2sql-and-ratings-scale.html](https://shubhambakre.com/case-studies/nl2sql-and-ratings-scale.html) · [ADR-001](docs/ADR-001.md).

---

## The Problem

Ad-hoc analytics questions over multi-hundred-million-SKU warehouse tables take hours when every slice waits on an engineering ticket. Directly executing LLM-generated SQL solves latency poorly if it enables DDL/DML mutations, prompt-injected multi-statements, or unbounded full-table scans.

---

## Architecture & Failure-Path Diagram

```mermaid
flowchart LR
    U[Business Question] --> UI[Streamlit UI<br/>app.py]
    UI --> GEN[GenAIChain<br/>MODEL_NAME=gemini-2.5-flash]
    GEN --> CLN[clean_sql_response<br/>strip fences/prefix]
    CLN --> G{validate_readonly_sql<br/>SELECT/WITH only?}
    G -->|DDL/DML / comment / ;| BLK[Reject Query<br/>ValueError]
    G -->|read-only OK| CAP{check_cost_cap<br/>BQ_MAX_BYTES_BILLED}
    CAP -->|over budget| BLK
    CAP -->|within cap| BQ[(BigQuery<br/>Data Viewer IAM)]
    BQ --> SYN[Plain-English Answer<br/>+ Visible SQL & Rows]
```

---

## 2-Minute Quickstart

```bash
git clone https://github.com/shubhambakre/bq-genai-poc.git
cd bq-genai-poc
cp .env.example .env

# Zero-GCP-key unit tests & SQL-guardrail suite
pytest -v
python3 scripts/bench.py

# Live Streamlit app (requires GCP service account + GOOGLE_API_KEY)
pip install -r requirements.txt
streamlit run app.py
```

---

## Benchmarks & Guardrail Test Matrix

*Offline deterministic guardrail suite (`python3 scripts/bench.py`) verified with zero GCP credentials; production outcomes noted separately from public-safe resume baseline.*

| Check / Failure Case | Scenario | Result | Status |
| :--- | :--- | :--- | :---: |
| **Read-only SQL allowlist** | Simple `SELECT`, `WITH` CTE, fenced SQL | **3/3 allowed** | Pass |
| **Mutation / injection blocking** | `DROP`, `DELETE`, `MERGE`, `;` multi-stmt, `--` / `/*` comments | **6/6 blocked** (`ValueError`) | Pass |
| **Cost-cap enforcement** | `20 GiB` estimate vs. `10 GiB` cap | **Blocked** prior to execution | Pass |
| **Production baseline (Walmart 550M SKUs)** | Read-only NL-to-SQL over BigQuery | **Hours → `<15s`** · **`>90%` exec-valid SQL** | Baseline |

---

## Production Guardrails Checklist

- [x] **Secrets hygiene:** `.env` and `credentials.json` gitignored; `.env.example` synced with `MODEL_NAME=gemini-2.5-flash`.
- [x] **Read-only enforcement:** `execute_sql()` invokes `validate_readonly_sql()` prior to touching `self.db.run()`.
- [x] **Cost-cap guard:** `check_cost_cap()` bounds query bytes (`BQ_MAX_BYTES_BILLED`).
- [x] **Query transparency:** UI displays the generated SQL and raw rows alongside the synthesized answer.
- [x] **CI checks:** `.github/workflows/ci.yml` runs `ruff check`, `pytest -v`, and `scripts/bench.py`.
