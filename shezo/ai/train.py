"""Train the Shezo text models and report cross-validated quality.

    py -m shezo.ai.train          # fit, print metrics, write shezo/ai/models/*.json
    py -m shezo.ai.train --check  # fit and print only, leave the artifacts alone

The trainer writes the same JSON the runtime loads, so retraining after editing
``shezo/ai/corpus.py`` is one command and the diff is the weights.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from typing import Callable, Dict, List, Sequence, Tuple

from . import corpus
from .learned import MODEL_DIR, Model

TASKS: Dict[str, Callable[[], List[Tuple[str, str]]]] = {
    "claim_modality": corpus.claim_modality_examples,
    "claim_command": corpus.claim_command_examples,
    "safety": corpus.safety_examples,
    "safety_denied": corpus.denial_examples,
}

FOLDS = 5
SEED = 7


def _stratified_folds(rows: Sequence[Tuple[str, str]], folds: int, seed: int = SEED):
    grouped: Dict[str, List[Tuple[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row[1], []).append(row)
    rng = random.Random(seed)
    buckets: List[List[Tuple[str, str]]] = [[] for _ in range(folds)]
    for label in sorted(grouped):
        items = list(grouped[label])
        rng.shuffle(items)
        for index, item in enumerate(items):
            buckets[index % folds].append(item)
    return buckets


def _prf(actual: Sequence[str], predicted: Sequence[str], labels: Sequence[str]) -> Dict[str, Tuple[float, float, float, int]]:
    table: Dict[str, Tuple[float, float, float, int]] = {}
    for label in labels:
        true_positive = sum(1 for a, p in zip(actual, predicted) if a == label and p == label)
        false_positive = sum(1 for a, p in zip(actual, predicted) if a != label and p == label)
        false_negative = sum(1 for a, p in zip(actual, predicted) if a == label and p != label)
        support = true_positive + false_negative
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        table[label] = (precision, recall, f1, support)
    return table


def cross_validate(rows: Sequence[Tuple[str, str]], folds: int = FOLDS) -> Tuple[float, Dict[str, Tuple[float, float, float, int]]]:
    """Out-of-fold predictions, so the model is never scored on its own training text."""
    buckets = _stratified_folds(rows, folds)
    actual: List[str] = []
    predicted: List[str] = []
    for index, held_out in enumerate(buckets):
        training = [row for position, bucket in enumerate(buckets) if position != index for row in bucket]
        model = Model.fit(training)
        for text, label in held_out:
            actual.append(label)
            predicted.append(model.predict(text).label)
    accuracy = sum(1 for a, p in zip(actual, predicted) if a == p) / len(actual)
    return accuracy, _prf(actual, predicted, sorted({label for _, label in rows}))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="print metrics without writing models")
    options = parser.parse_args(argv)

    MODEL_DIR.mkdir(exist_ok=True)
    for task, build in TASKS.items():
        rows = build()
        accuracy, report = cross_validate(rows)
        print(f"\n{task}: {len(rows)} documents, {len({label for _, label in rows})} labels")
        print(f"  {FOLDS}-fold accuracy: {accuracy:.1%}")
        print(f"  {'label':<18}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
        for label, (precision, recall, f1, support) in report.items():
            print(f"  {label:<18}{precision:>10.1%}{recall:>9.1%}{f1:>8.1%}{support:>9}")
        if not options.check:
            model = Model.fit(rows)
            path = MODEL_DIR / f"{task}.json"
            with path.open("w", encoding="utf-8") as handle:
                json.dump(model.to_dict(), handle, ensure_ascii=False, separators=(",", ":"))
            size_kb = path.stat().st_size / 1024
            print(f"  wrote {path.relative_to(MODEL_DIR.parents[2])} ({size_kb:.0f} KB)")

    if any(row for task in TASKS.values() for row in task()):
        print("\nTraining complete. Run the test suite: py -m unittest discover -s tests -t .")
    return 0


if __name__ == "__main__":
    sys.exit(main())
