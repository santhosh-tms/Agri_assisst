"""
Runs data/evaluation/scope_eval.jsonl against the live pipeline and prints
a pass/fail report for the scope classifier (in-domain vs out-of-domain).

Usage:
    python -m scripts.run_eval
(run from the agriassist_rag/ directory so the `src` package resolves)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag_pipeline import AgriAssistPipeline

EVAL_PATH = Path(__file__).resolve().parent.parent / "data" / "evaluation" / "scope_eval.jsonl"


def main() -> None:
    pipeline = AgriAssistPipeline()
    cases = [json.loads(l) for l in EVAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    passed = 0
    for case in cases:
        result = pipeline.answer(case["question"])
        ok = result["allowed"] == case["expected_allowed"]
        passed += ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['id']}: \"{case['question']}\" "
              f"-> allowed={result['allowed']} (expected {case['expected_allowed']})")

    print(f"\n{passed}/{len(cases)} scope checks passed.")


if __name__ == "__main__":
    main()
