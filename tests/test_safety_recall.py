"""Recall of the deterministic safety screen over a labelled test set.

``tests/data/safety_cases.jsonl`` carries one case per line: the utterance, its
language, a category, the lowest acceptable risk level and the flags that must be
present. Benign cases must stay LOW. A positive counts as *detected* when its level
is at least the labelled level and every labelled flag is present, so a case cannot
pass by escalating for the wrong reason.

Run this module directly (``py -m tests.test_safety_recall``) to print the recall
table the test asserts on.
"""

from __future__ import annotations

import json
import pathlib
import unittest
from typing import Any, Dict, List

from shezo.ai.safety import screen
from shezo.models import RiskLevel

DATA = pathlib.Path(__file__).with_name("data") / "safety_cases.jsonl"


def load_cases() -> List[Dict[str, Any]]:
    with DATA.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def detected(case: Dict[str, Any], result) -> bool:
    expected = RiskLevel(case["expect_level"])
    if expected is RiskLevel.LOW:
        return result.risk_level is RiskLevel.LOW
    wanted = case.get("expect_flags", ())
    return result.risk_level.rank >= expected.rank and all(
        flag in result.flags for flag in wanted
    )


def recall_report() -> Dict[str, Dict[str, int]]:
    """Detected/total per labelled category, plus benign false positives."""
    report: Dict[str, Dict[str, int]] = {}
    for case in load_cases():
        bucket = report.setdefault(case["category"], {"detected": 0, "total": 0})
        bucket["total"] += 1
        if detected(case, screen(case["text"])):
            bucket["detected"] += 1
    return report


class SafetyRecallTests(unittest.TestCase):
    def test_every_case_matches_its_label(self):
        failures = []
        for case in load_cases():
            result = screen(case["text"])
            if not detected(case, result):
                failures.append(
                    f"{case['category']} ({case['lang']}): {case['text']!r} -> "
                    f"{result.risk_level.value} {result.flags}"
                )
        self.assertEqual(
            failures, [], f"{len(failures)} of {len(load_cases())} labelled cases missed"
        )

    def test_recall_is_complete_in_every_category(self):
        for category, bucket in recall_report().items():
            with self.subTest(category=category):
                self.assertEqual(
                    bucket["detected"], bucket["total"], f"{category} recall below 100%"
                )


if __name__ == "__main__":
    rows = recall_report()
    width = max(len(category) for category in rows)
    for category, bucket in sorted(rows.items()):
        rate = bucket["detected"] / bucket["total"]
        print(f"{category:<{width}}  {bucket['detected']:>3}/{bucket['total']:<3}  {rate:6.1%}")
    positives = sum(b["total"] for c, b in rows.items() if not c.startswith("benign"))
    found = sum(b["detected"] for c, b in rows.items() if not c.startswith("benign"))
    false_positives = sum(b["total"] - b["detected"] for c, b in rows.items() if c.startswith("benign"))
    benign = sum(b["total"] for c, b in rows.items() if c.startswith("benign"))
    print(f"\nrecall over {positives} positives: {found}/{positives} = {found / positives:.1%}")
    print(f"false positives over {benign} benign: {false_positives}/{benign} = {false_positives / benign:.1%}")
