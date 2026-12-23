"""Offline unit tests for NL-to-SQL read-only guardrails and cost caps."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sql_guardrails import check_cost_cap, clean_sql_response, validate_readonly_sql  # noqa: E402


def test_clean_sql_strips_fences_and_prefix() -> None:
    prefixed = "SQLQuery: SELECT category, COUNT(*) FROM sales GROUP BY 1;"
    assert clean_sql_response(prefixed) == "SELECT category, COUNT(*) FROM sales GROUP BY 1;"
    fenced = "```sql\nSELECT 1\n```"
    assert clean_sql_response(fenced) == "SELECT 1"


def test_validate_readonly_allows_select_and_with() -> None:
    assert validate_readonly_sql("SELECT sku_id FROM inv LIMIT 10;") == "SELECT sku_id FROM inv LIMIT 10"
    cte = "WITH top_cat AS (SELECT cat FROM inv) SELECT * FROM top_cat"
    assert validate_readonly_sql(cte) == cte


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "DROP TABLE inventory_550m",
        "DELETE FROM sales WHERE 1=1",
        "SELECT 1; DROP TABLE sales",
        "SELECT 1 -- comment smuggling",
        "SELECT /* block */ 1",
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE",
        "UPDATE inventory SET qty = 0",
    ],
)
def test_validate_readonly_blocks_unsafe_sql(bad_sql: str) -> None:
    with pytest.raises(ValueError):
        validate_readonly_sql(bad_sql)


def test_cost_cap_enforced() -> None:
    check_cost_cap(500_000_000, max_bytes_billed=1_000_000_000)
    with pytest.raises(ValueError, match="cost cap"):
        check_cost_cap(2_000_000_000, max_bytes_billed=1_000_000_000)
