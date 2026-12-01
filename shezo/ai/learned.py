"""Trained text classifiers: the learned models behind claim parsing and the
free-text safety layer.

The project installs nothing, so training and inference are pure Python: a
multinomial logistic regression over word unigrams, word bigrams and character
4/5-grams. The character n-grams are why the model sees "cutting" when it was
trained on "cut", and Arabic forms the training text never used verbatim. Weights
ship as JSON in ``shezo/ai/models/``; ``py -m shezo.ai.train`` rebuilds them from
``shezo.ai.corpus`` and prints out-of-fold accuracy.

A missing or unreadable model file makes ``classify`` return ``None``; callers
fall back to their rule path, so a checkout without the weights still runs.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MODEL_DIR = Path(__file__).with_name("models")
MODEL_FORMAT = "shezo-softmax-1"

_WORD = re.compile(r"\w+", re.UNICODE)
_ARABIC_FOLD = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي", "ى": "ي", "ة": "ه", "ء": "", "ک": "ك", "ی": "ي"}
)
_ARABIC_MARKS = re.compile(r"[\u0640\u064b-\u0652\u0670\u06d6-\u06ed]")

MAX_TOKENS = 90

#: Denial and stated intent share almost every content word ("I don't want to
#: die" / "I want to die"), so the bag of words alone cannot separate them. These
#: document-level negation features give the denial model the contrast it needs.
_NEGATORS = frozenset(
    {
        "not", "never", "dont", "doesnt", "didnt", "wont", "wouldnt", "cant",
        "cannot", "couldnt", "shouldnt", "isnt", "arent", "wasnt", "werent",
        "havent", "hasnt", "no", "لا", "لن", "ما", "مش", "مو", "بدون", "ولا",
    }
)


def normalise(text: str) -> str:
    """Lowercase and fold Arabic spelling so one form reaches the features."""
    lowered = (text or "").lower()
    return _ARABIC_MARKS.sub("", lowered).translate(_ARABIC_FOLD)


def features(text: str) -> List[str]:
    """Word unigrams, adjacent-word bigrams and character n-grams."""
    tokens = [token for token in _WORD.findall(normalise(text)) if len(token) <= 24][:MAX_TOKENS]
    found: List[str] = [f"u:{token}" for token in tokens]
    found.extend(f"b:{left}_{right}" for left, right in zip(tokens, tokens[1:]))
    for token in tokens:
        if 4 <= len(token) <= 18:
            padded = f"^{token}$"
            for size in (4, 5):
                found.extend(f"c:{padded[i:i + size]}" for i in range(len(padded) - size + 1))
    negators = sum(1 for token in tokens if token in _NEGATORS)
    if negators == 1:
        found.append("g:one_negator")
    elif negators >= 2:
        found.append("g:many_negators")
    return found


@dataclass
class Prediction:
    label: str
    confidence: float
    scores: Dict[str, float]


class Model:
    """Softmax regression: one weight vector per label over sparse n-gram features."""

    def __init__(
        self,
        labels: Sequence[str],
        bias: Sequence[float],
        weights: Dict[str, Sequence[float]],
    ) -> None:
        self.labels = list(labels)
        self.bias = list(bias)
        self.weights = weights

    # ------------------------------------------------------------------ train
    @classmethod
    def fit(
        cls,
        examples: Iterable[Tuple[str, str]],
        min_df: int = 2,
        max_features: int = 20000,
        epochs: int = 24,
        learning_rate: float = 0.6,
        l2: float = 1e-5,
        seed: int = 11,
    ) -> "Model":
        rows = list(examples)
        if not rows:
            raise ValueError("no training examples")
        labels = sorted({label for _, label in rows})
        index = {label: position for position, label in enumerate(labels)}
        classes = len(labels)
        docs = [(features(text), index[label]) for text, label in rows]

        document_frequency: Counter = Counter()
        for feats, _ in docs:
            document_frequency.update(set(feats))
        vocab = [feature for feature, count in document_frequency.most_common() if count >= min_df][:max_features]
        weights: Dict[str, List[float]] = {feature: [0.0] * classes for feature in vocab}
        bias = [0.0] * classes

        rng = random.Random(seed)
        order = list(range(len(docs)))
        for epoch in range(epochs):
            rng.shuffle(order)
            rate = learning_rate / (1 + epoch * 0.15)
            for position in order:
                feats, target = docs[position]
                counts: Counter = Counter(feature for feature in feats if feature in weights)
                if not counts:
                    continue
                scores = list(bias)
                for feature, count in counts.items():
                    row = weights[feature]
                    weight = min(count, 3)
                    for label_index in range(classes):
                        scores[label_index] += row[label_index] * weight
                best = max(scores)
                exponent = [math.exp(score - best) for score in scores]
                total = sum(exponent)
                for label_index in range(classes):
                    gradient = (1.0 if label_index == target else 0.0) - exponent[label_index] / total
                    bias[label_index] += rate * gradient
                    for feature, count in counts.items():
                        row = weights[feature]
                        row[label_index] += rate * (
                            gradient * min(count, 3) - l2 * row[label_index]
                        )

        rounded = {feature: [round(value, 4) for value in row] for feature, row in weights.items()}
        return cls(labels, [round(value, 4) for value in bias], rounded)

    # ----------------------------------------------------------------- infer
    def predict(self, text: str) -> Prediction:
        scores = list(self.bias)
        counted: Counter = Counter(feature for feature in features(text) if feature in self.weights)
        for feature, count in counted.items():
            row = self.weights[feature]
            weight = min(count, 3)
            for label_index, value in enumerate(row):
                scores[label_index] += value * weight
        best = max(scores)
        exponent = [math.exp(score - best) for score in scores]
        total = sum(exponent)
        probabilities = [value / total for value in exponent]
        winner = max(range(len(probabilities)), key=probabilities.__getitem__)
        return Prediction(
            label=self.labels[winner],
            confidence=round(probabilities[winner], 4),
            scores={label: round(probability, 4) for label, probability in zip(self.labels, probabilities)},
        )

    def probability(self, text: str, label: str) -> float:
        return self.predict(text).scores.get(label, 0.0)

    # ------------------------------------------------------------------- i/o
    def to_dict(self) -> dict:
        return {
            "format": MODEL_FORMAT,
            "labels": self.labels,
            "bias": self.bias,
            "weights": self.weights,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Model":
        if payload.get("format") != MODEL_FORMAT:
            raise ValueError(f"unsupported model format: {payload.get('format')!r}")
        return cls(payload["labels"], payload["bias"], payload["weights"])


@lru_cache(maxsize=None)
def load(task: str) -> Optional[Model]:
    """Load a task model, or ``None`` when the artifact is absent."""
    path = MODEL_DIR / f"{task}.json"
    try:
        with path.open(encoding="utf-8") as handle:
            return Model.from_dict(json.load(handle))
    except (OSError, ValueError, KeyError):
        return None


def classify(task: str, text: str) -> Optional[Prediction]:
    model = load(task)
    if model is None:
        return None
    return model.predict(text)
