"""Read-only SQL guardrails and cost-cap checks (zero external SDK imports)."""

from __future__ import annotations

import re

DEFAULT_MAX_BYTES_BILLED = 10 * 1024 * 1024 * 1024  # 10 GiB default safety cap

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|MERGE|GRANT|REVOKE|CALL|EXECUTE|EXPORT|LOAD)\b",
    re.IGNORECASE,
)


def clean_sql_response(response: str) -> str:
    """Strip markdown code fences and optional SQLQuery: prefixes from LLM output."""
    sql = response.strip()
    if sql.startswith("```sql"):
        sql = sql[6:]
    elif sql.startswith("```"):
        sql = sql[3:]
    if sql.endswith("```"):
        sql = sql[:-3]
    sql = sql.strip()
    if sql.lower().startswith("sqlquery:"):
        sql = sql[9:].strip()
    return sql


def validate_readonly_sql(sql_query: str) -> str:
    """Enforce single-statement, read-only SELECT/WITH SQL with no comment smuggling."""
    sql = clean_sql_response(sql_query)
    if not sql:
        raise ValueError("Empty SQL query rejected.")

    if "--" in sql or "/*" in sql or "*/" in sql:
        raise ValueError("SQL comments are disallowed by read-only guardrail.")

    # Allow at most one trailing semicolon; reject embedded statement separators.
    stripped = sql.rstrip()
    if stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()
    if ";" in stripped:
        raise ValueError("Multi-statement SQL rejected.")

    upper = stripped.upper()
    if not (upper.startswith("SELECT ") or upper.startswith("WITH ")):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")

    match = _FORBIDDEN_KEYWORDS.search(stripped)
    if match:
        raise ValueError(f"Forbidden SQL keyword rejected: {match.group(1).upper()}")

    return stripped


def check_cost_cap(
    estimated_bytes: int,
    max_bytes_billed: int = DEFAULT_MAX_BYTES_BILLED,
) -> None:
    """Reject queries whose BigQuery dry-run byte estimate exceeds the configured cap."""
    if estimated_bytes < 0 or max_bytes_billed <= 0:
        raise ValueError("Byte estimates and caps must be non-negative / positive.")
    if estimated_bytes > max_bytes_billed:
        raise ValueError(
            f"Query exceeds cost cap: estimated {estimated_bytes:,} bytes > "
            f"cap {max_bytes_billed:,} bytes."
        )
