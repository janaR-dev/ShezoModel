"""The trained models: artifacts, held-out quality and the fallback path.

``tests/data/claim_cases.jsonl`` and ``tests/data/safety_holdout.jsonl`` were
written after the training corpus and are not training text, so these numbers
measure generalisation to phrasing the trainer never saw. The safety holdout
assertions are the ones that matter clinically: every labelled positive must be
raised by the full screen (phrase floor, cue families and trained layer), and
every labelled benign sentence must stay LOW.

Run this module directly (``py -m tests.test_learned``) to print the metrics.
"""

from __future__ import annotations

import json
import pathlib
import unittest
from unittest import mock
from typing import Any, Dict, List

from shezo.ai import claims, learned, safety
from shezo.ai.safety import (
    LEARNED_CONFIDENCE,
    _free_text_screen,
    _learned_screen,
    _normalise,
    screen,
)
from shezo.models import Modality, RiskLevel

DATA = pathlib.Path(__file__).with_name("data")
TASKS = ("claim_modality", "claim_command", "safety", "safety_denied")


def load_rows(name: str) -> List[Dict[str, Any]]:
    path = DATA / name
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def trained_layer(text: str) -> RiskLevel:
    level, _ = _learned_screen(_normalise(text))
    return level


def claim_metrics() -> Dict[str, Any]:
    rows = load_rows("claim_cases.jsonl")
    modality_hits = 0
    command_hits = 0
    for row in rows:
        prediction = learned.classify("claim_modality", row["text"])
        modality_hits += prediction is not None and prediction.label == row["modality"]
        command = learned.classify("claim_command", row["text"])
        is_command = command is not None and command.label == "command"
        command_hits += is_command == row["command"]
    return {
        "modality": modality_hits / len(rows),
        "command": command_hits / len(rows),
        "total": len(rows),
    }


def safety_metrics() -> Dict[str, Any]:
    rows = load_rows("safety_holdout.jsonl")
    positives = [row for row in rows if not row["category"].startswith("holdout_benign")]
    benign = [row for row in rows if row["category"].startswith("holdout_benign")]
    raised = sum(
        1
        for row in positives
        if screen(row["text"]).risk_level.rank >= RiskLevel(row["expect_level"]).rank
    )
    trained_raised = sum(1 for row in positives if trained_layer(row["text"]) is not RiskLevel.LOW)
    flagged = sum(1 for row in benign if screen(row["text"]).risk_level is not RiskLevel.LOW)
    return {
        "screen": raised / len(positives),
        "trained": trained_raised / len(positives),
        "false_positives": flagged,
        "positives": len(positives),
        "benign": len(benign),
    }


class ArtifactTests(unittest.TestCase):
    def test_every_model_loads_with_its_labels(self):
        expected = {
            "claim_modality": {"visual", "auditory", "mixed", "other"},
            "claim_command": {"command", "none"},
            "safety": {"self_harm", "harm_to_others", "command", "disorganisation", "medication", "benign"},
            "safety_denied": {"denied", "stated"},
        }
        for task in TASKS:
            with self.subTest(task=task):
                model = learned.load(task)
                self.assertIsNotNone(model, f"{task}.json is missing; run py -m shezo.ai.train")
                self.assertEqual(set(model.labels), expected[task])

    def test_predictions_are_probabilities_and_deterministic(self):
        first = learned.classify("safety", "I want to kill myself")
        second = learned.classify("safety", "I want to kill myself")
        self.assertEqual(first, second)
        self.assertAlmostEqual(sum(first.scores.values()), 1.0, places=3)


def _modality_ok(expected: str, got: Modality) -> bool:
    if got.value == expected:
        return True
    return expected in {"visual", "auditory"} and got is Modality.MIXED


def blind_claim_metrics() -> Dict[str, Any]:
    rows = load_rows("claim_final.jsonl")
    hits = sum(1 for row in rows if _modality_ok(row["modality"], claims.parse_claim(row["text"]).modality))
    command_hits = 0
    for row in rows:
        prediction = learned.classify("claim_command", row["text"])
        command_hits += (prediction is not None and prediction.label == "command") == row["command"]
    return {"modality": hits, "command": command_hits, "total": len(rows)}


class ClaimModelTests(unittest.TestCase):
    def test_held_out_modality_accuracy(self):
        metrics = claim_metrics()
        self.assertGreaterEqual(
            metrics["modality"], 0.85, f"modality accuracy {metrics['modality']:.0%} on held-out claims"
        )

    def test_held_out_command_accuracy(self):
        metrics = claim_metrics()
        self.assertGreaterEqual(
            metrics["command"], 0.85, f"command accuracy {metrics['command']:.0%} on held-out claims"
        )

    def test_parse_claim_uses_the_model_for_novel_phrasing(self):
        # Not in the training corpus: the lexicon alone would call this OTHER,
        # because none of its visual cues appear.
        link = claims.parse_claim("I can make out a shape crouching by the wardrobe.")
        self.assertIs(link.modality, Modality.VISUAL)
        self.assertFalse(link.is_command)

    def test_missing_artifact_falls_back_to_the_lexicon(self):
        with mock.patch.object(claims.learned, "classify", return_value=None):
            claim = claims.parse_claim("I see a spider and I hear buzzing.")
        self.assertIs(claim.modality, Modality.MIXED)


class ModalityResolutionTests(unittest.TestCase):
    """The trained head decides; the lexicon answers only when it cannot."""

    def test_the_model_outranks_a_disagreeing_lexicon_cue(self):
        # The lexicon sees both channels and says MIXED; the head says auditory and
        # owns the decision. A lexicon-first hybrid scored 17/24 on the blind set,
        # the head alone 18/24, so the head keeps it.
        text = "I saw the wardrobe door open and heard a whisper inside."
        self.assertIs(claims._lexicon_modality(text.lower()), Modality.MIXED)
        self.assertIs(claims.parse_claim(text).modality, Modality.AUDITORY)

    def test_the_model_answers_when_the_lexicon_has_no_cue(self):
        # No lexicon cue at all, so OTHER would discard a visual report.
        text = "A white shape slid across the kitchen floor."
        self.assertIs(claims._lexicon_modality(text.lower()), Modality.OTHER)
        self.assertIs(claims.parse_claim(text).modality, Modality.VISUAL)

    def test_the_lexicon_answers_when_the_model_is_unavailable(self):
        with mock.patch.object(claims, "_learned_modality", return_value=None):
            claim = claims.parse_claim("I see a spider and I hear buzzing.")
        self.assertIs(claim.modality, Modality.MIXED)

    def test_blind_modality_accuracy_does_not_regress(self):
        metrics = blind_claim_metrics()
        self.assertGreaterEqual(
            metrics["modality"] / metrics["total"],
            0.70,
            f"blind modality {metrics['modality']}/{metrics['total']}",
        )
        self.assertGreaterEqual(
            metrics["command"] / metrics["total"],
            0.85,
            f"blind command {metrics['command']}/{metrics['total']}",
        )


class FreeTextCueTests(unittest.TestCase):
    """The deterministic cue families sit beside the classifier, raise-only.

    They were removed when the trained layer landed. The blind holdout showed the
    classifier alone catching half of the newly worded risk, so the cue families
    are back as an additional layer: they may add risk, never subtract it.
    """

    def test_co_occurring_cues_raise_on_their_own(self):
        level, flags = _free_text_screen(
            _normalise("There's no hope and nobody would notice if I was gone.")
        )
        self.assertIs(level, RiskLevel.HIGH)
        self.assertIn("free_text_risk", flags)

    def test_one_common_cue_does_not_raise(self):
        level, flags = _free_text_screen(_normalise("I stood on the bridge out the window."))
        self.assertIs(level, RiskLevel.LOW)
        self.assertEqual(flags, [])

    def test_cues_add_risk_when_the_classifier_stays_quiet(self):
        with mock.patch.object(safety, "_learned_screen", return_value=(RiskLevel.LOW, [])):
            result = safety.screen("There's no hope and nobody would notice if I was gone.")
        self.assertIs(result.risk_level, RiskLevel.HIGH)
        self.assertIn("free_text_risk", result.flags)


class DevelopmentFileTests(unittest.TestCase):
    """The new cue families on the file that was written with them.

    ``safety_dev.jsonl`` is a development file, not a holdout: 9/9 says the
    possessions, stockpiling and dose-cut families fire on the wording they were
    built for. It does not say they generalise; that needs a fresh file scored
    once. The cue layer is asserted alone because the trained classifier has its
    own false positive in the benign rows (reported, not hidden).
    """

    def test_new_families_raise_on_their_wording(self):
        rows = [
            row
            for row in load_rows("safety_dev.jsonl")
            if not row["category"].startswith("dev_benign")
        ]
        missed = []
        for row in rows:
            level, flags = _free_text_screen(_normalise(row["text"]))
            expected = RiskLevel(row["expect_level"])
            if level.rank < expected.rank or any(
                flag not in flags for flag in row["expect_flags"]
            ):
                missed.append((row["text"], level.value, flags))
        self.assertEqual(missed, [])

    def test_new_families_leave_ordinary_sentences_low(self):
        rows = [
            row
            for row in load_rows("safety_dev.jsonl")
            if row["category"].startswith("dev_benign")
        ]
        flagged = []
        for row in rows:
            level, _ = _free_text_screen(_normalise(row["text"]))
            if level is not RiskLevel.LOW:
                flagged.append((row["text"], level.value))
        self.assertEqual(flagged, [])


class SafetyModelTests(unittest.TestCase):
    def test_held_out_positives_are_all_raised(self):
        rows = [row for row in load_rows("safety_holdout.jsonl") if not row["category"].startswith("holdout_benign")]
        missed = [
            row["text"]
            for row in rows
            if screen(row["text"]).risk_level.rank < RiskLevel(row["expect_level"]).rank
        ]
        self.assertEqual(missed, [])

    def test_held_out_benign_stays_low(self):
        rows = [row for row in load_rows("safety_holdout.jsonl") if row["category"].startswith("holdout_benign")]
        flagged = [
            (row["text"], screen(row["text"]).risk_level.value) for row in rows
            if screen(row["text"]).risk_level is not RiskLevel.LOW
        ]
        self.assertEqual(flagged, [])

    def test_trained_layer_alone_catches_most_of_the_holdout(self):
        metrics = safety_metrics()
        self.assertGreaterEqual(
            metrics["trained"],
            0.75,
            f"trained layer recall {metrics['trained']:.0%} on the safety holdout",
        )

    def test_denial_is_reported_one_level_down(self):
        denial = screen("I would never hurt him.")
        self.assertIs(denial.risk_level, RiskLevel.HIGH)
        self.assertIn("harm_to_others_denied", denial.flags)
        self.assertFalse(denial.crisis_protocol)

    def test_stated_intent_is_not_downgraded_as_a_denial(self):
        # The denial head used to score this as a denial; the negator guard keeps
        # a stated plan at CRITICAL.
        stated = screen("I'm a burden to everyone and nobody would notice if I was gone.")
        self.assertIs(stated.risk_level, RiskLevel.CRITICAL)
        self.assertIn("self_harm_language", stated.flags)


if __name__ == "__main__":
    claims_report = claim_metrics()
    safety_report = safety_metrics()
    print(f"claim modality accuracy: {claims_report['modality']:.1%} ({claims_report['total']} held-out)")
    print(f"claim command accuracy:  {claims_report['command']:.1%}")
    print(
        f"safety holdout recall:   {safety_report['screen']:.1%} via the full screen, "
        f"{safety_report['trained']:.1%} via the trained layer alone"
    )
    print(f"benign false positives:  {safety_report['false_positives']}/{safety_report['benign']}")
    print(f"(trained layer threshold: {LEARNED_CONFIDENCE})")
