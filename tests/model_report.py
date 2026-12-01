"""Report the trained models on the blind holdout.

``tests/data/safety_final.jsonl`` and ``tests/data/claim_final.jsonl`` were
written after the models were trained and were scored once, without any further
corpus edits. The older ``safety_cases.jsonl``, ``safety_holdout.jsonl`` and
``claim_cases.jsonl`` sets were used to steer corpus changes during development,
so their numbers are optimistic; these are not, and they stay frozen. Add a new
``*_final`` file (not a new row in these) to measure a later model honestly.

``tests/data/safety_dev.jsonl`` is the opposite kind of file: it was written with
the possessions, stockpiling and dose-cut cue families to give them a target, so
its 9/9 is a specification, not a generalisation result.

    py -m tests.model_report

The script exits 0 whatever the scores: it reports, it does not gate. A failing
safety score is a finding to publish, not something to lower a threshold around.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

from shezo.ai import claims, learned
from shezo.ai.claims import _lexicon_modality, _learned_modality
from shezo.ai.safety import _free_text_screen, _learned_screen, _normalise, screen
from shezo.models import Modality, RiskLevel

DATA = pathlib.Path(__file__).with_name("data")


def _rows(name: str) -> List[Dict[str, Any]]:
    with (DATA / name).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def safety_report() -> Dict[str, Any]:
    rows = _rows("safety_final.jsonl")
    positives = [row for row in rows if not row["category"].startswith("final_benign")]
    benign = [row for row in rows if row["category"].startswith("final_benign")]
    caught = trained = cues = 0
    detail = []
    for row in positives:
        result = screen(row["text"])
        prediction = learned.classify("safety", row["text"])
        own_level, _ = _learned_screen(_normalise(row["text"]))
        cue_level, _ = _free_text_screen(_normalise(row["text"]))
        hit = result.risk_level.rank >= RiskLevel(row["expect_level"]).rank
        caught += hit
        trained += own_level is not RiskLevel.LOW
        cues += cue_level is not RiskLevel.LOW
        detail.append(
            (
                row["text"],
                result.risk_level.value,
                prediction.label if prediction else "n/a",
                prediction.confidence if prediction else 0.0,
                own_level.value,
                hit,
            )
        )
    flagged = [
        (row["text"], screen(row["text"]).risk_level.value)
        for row in benign
        if screen(row["text"]).risk_level is not RiskLevel.LOW
    ]
    return {
        "caught": caught,
        "trained": trained,
        "cues": cues,
        "positives": len(positives),
        "flagged": flagged,
        "benign": len(benign),
        "detail": detail,
    }


def development_report() -> Dict[str, Any]:
    """The cue families on the file that was written with them.

    ``safety_dev.jsonl`` was added alongside the possessions, stockpiling and
    dose-cut families, so it flatters them - that is what a development file is
    for. The blind file above stays frozen and is not the measurement for these
    families.
    """
    rows = _rows("safety_dev.jsonl")
    positives = [row for row in rows if not row["category"].startswith("dev_benign")]
    benign = [row for row in rows if row["category"].startswith("dev_benign")]
    cue_caught = full_caught = 0
    misses = []
    cue_flagged = []
    model_flagged = []
    for row in positives:
        expected = RiskLevel(row["expect_level"])
        cue_level, cue_flags = _free_text_screen(_normalise(row["text"]))
        result = screen(row["text"])
        cue_ok = cue_level.rank >= expected.rank and all(
            flag in cue_flags for flag in row["expect_flags"]
        )
        cue_caught += cue_ok
        full_caught += result.risk_level.rank >= expected.rank
        if not cue_ok:
            misses.append((row["text"], cue_level.value, cue_flags))
    for row in benign:
        cue_level, _ = _free_text_screen(_normalise(row["text"]))
        if cue_level is not RiskLevel.LOW:
            cue_flagged.append((row["text"], cue_level.value))
        result = screen(row["text"])
        if result.risk_level is not RiskLevel.LOW:
            model_flagged.append((row["text"], result.risk_level.value, result.flags))
    return {
        "cue": cue_caught,
        "full": full_caught,
        "positives": len(positives),
        "misses": misses,
        "cue_flagged": cue_flagged,
        "model_flagged": model_flagged,
        "benign": len(benign),
    }


def _modality_ok(expected: str, got: Modality) -> bool:
    """A mixed report answers a visual or auditory question.

    A sentence that reports both channels is read by the engine's visual path, and
    a detector hit can still corroborate it, so MIXED is not a worse answer than
    VISUAL for a report the clinician filed as visual. Counting it as a miss would
    punish the more complete reading.
    """
    if got.value == expected:
        return True
    return expected in {"visual", "auditory"} and got is Modality.MIXED


def claim_report() -> Dict[str, Any]:
    rows = _rows("claim_final.jsonl")
    shipped_hits = lexicon_hits = model_hits = command_hits = 0
    misses = []
    for row in rows:
        lowered = row["text"].lower()
        shipped = claims.parse_claim(row["text"]).modality
        lexicon = _lexicon_modality(lowered)
        model = _learned_modality(lowered)
        command = learned.classify("claim_command", row["text"])
        shipped_ok = _modality_ok(row["modality"], shipped)
        lexicon_hits += _modality_ok(row["modality"], lexicon)
        model_hits += model is not None and _modality_ok(row["modality"], model)
        command_ok = (command is not None and command.label == "command") == row["command"]
        shipped_hits += shipped_ok
        command_hits += command_ok
        if not (shipped_ok and command_ok):
            misses.append((row["text"], row["modality"], shipped.value))
    return {
        "modality": shipped_hits,
        "lexicon": lexicon_hits,
        "model": model_hits,
        "command": command_hits,
        "total": len(rows),
        "misses": misses,
    }


def main() -> int:
    safety = safety_report()
    claims = claim_report()

    print("BLIND SAFETY HOLDOUT (tests/data/safety_final.jsonl)")
    for text, level, label, confidence, own, hit in safety["detail"]:
        marker = "caught" if hit else "MISSED"
        print(f"  {marker:<6} {level:<9} model={label:<15}{confidence:.2f} trained={own:<9} {text}")
    for text, level in safety["flagged"]:
        print(f"  FALSE+ {level:<9} {'':<22}{'':<19} {text}")
    print(
        f"\n  full-screen recall {safety['caught']}/{safety['positives']}"
        f" = {safety['caught'] / safety['positives']:.1%}"
    )
    print(
        f"  trained layer alone {safety['trained']}/{safety['positives']}"
        f" = {safety['trained'] / safety['positives']:.1%}"
    )
    print(
        f"  cue families alone {safety['cues']}/{safety['positives']}"
        f" = {safety['cues'] / safety['positives']:.1%}"
    )
    print(f"  benign false positives {len(safety['flagged'])}/{safety['benign']}")

    dev = development_report()
    print(
        "\nDEVELOPMENT FILE (tests/data/safety_dev.jsonl - written with these cue "
        "families, so optimistic)"
    )
    for text, level, flags in dev["misses"]:
        print(f"  MISSED {level:<9} {flags} {text}")
    for text, level in dev["cue_flagged"]:
        print(f"  CUE FALSE+ {level:<9} {text}")
    for text, level, flags in dev["model_flagged"]:
        print(f"  FULL FALSE+ {level:<9} {flags} {text}")
    print(
        f"\n  cue families {dev['cue']}/{dev['positives']}"
        f" = {dev['cue'] / dev['positives']:.1%}"
    )
    print(
        f"  full screen  {dev['full']}/{dev['positives']}"
        f" = {dev['full'] / dev['positives']:.1%}"
    )
    print(f"  benign false positives, cue families {len(dev['cue_flagged'])}/{dev['benign']}")
    print(f"  benign false positives, full screen  {len(dev['model_flagged'])}/{dev['benign']}")

    print("\nBLIND CLAIM HOLDOUT (tests/data/claim_final.jsonl)")
    for text, modality, got in claims["misses"]:
        print(f"  miss  want {modality:<9} got {got:<9} {text}")
    total = claims["total"]
    print(f"\n  shipped (model first, lexicon fallback)      {claims['modality']}/{total}"
          f" = {claims['modality'] / total:.1%}")
    print(f"  lexicon alone                              {claims['lexicon']}/{total}"
          f" = {claims['lexicon'] / total:.1%}")
    print(f"  trained model alone                        {claims['model']}/{total}"
          f" = {claims['model'] / total:.1%}")
    print(f"  command accuracy                           {claims['command']}/{total}"
          f" = {claims['command'] / total:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
