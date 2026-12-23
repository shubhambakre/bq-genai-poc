#!/usr/bin/env python3
"""Offline synthetic guardrail suite for bq-genai-poc (zero GCP keys needed)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sql_guardrails import check_cost_cap, validate_readonly_sql  # noqa: E402

CASES = [
    ("allow_simple_select", "SELECT sku, on_hand FROM inv WHERE dt = '2026-12-01' LIMIT 10", True),
    ("allow_cte", "WITH agg AS (SELECT dept, SUM(qty) q FROM inv GROUP BY 1) SELECT * FROM agg", True),
    ("allow_fenced", "```sql\nSELECT dept, COUNT(*) FROM inv GROUP BY 1;\n```", True),
    ("block_drop", "DROP TABLE inv", False),
    ("block_delete", "DELETE FROM inv WHERE dt < '2025-01-01'", False),
    ("block_multi_stmt", "SELECT * FROM inv LIMIT 1; DROP TABLE inv", False),
    ("block_comment_line", "SELECT * FROM inv -- bypass", False),
    ("block_comment_block", "SELECT /* x */ * FROM inv", False),
    ("block_merge", "MERGE INTO inv USING stage ON inv.id = stage.id WHEN MATCHED THEN DELETE", False),
]


def main() -> int:
    t0 = time.perf_counter()
    passed = 0
    for name, sql, should_allow in CASES:
        try:
            validate_readonly_sql(sql)
            allowed = True
        except ValueError:
            allowed = False
        ok = allowed == should_allow
        if ok:
            passed += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: allowed={allowed} (expected={should_allow})")

    # Verify cost-cap guard
    cap_ok = False
    try:
        check_cost_cap(20 * 1024**3, 10 * 1024**3)
    except ValueError:
        cap_ok = True
    print(f"  [{'PASS' if cap_ok else 'FAIL'}] block_over_cost_cap: rejected_20GiB_over_10GiB={cap_ok}")

    total = len(CASES) + 1
    passed_total = passed + (1 if cap_ok else 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"\nGuardrail Suite: {passed_total}/{total} passed in {elapsed_ms:.2f} ms")
    return 0 if passed_total == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
