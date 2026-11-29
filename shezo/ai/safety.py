"""Deterministic risk screening.

This module is the safety floor. It runs before any model call and its result can
only be *raised* by later stages, never lowered. An LLM is never allowed to
decide that a message is fine.

One deterministic layer, in English and Arabic: a curated phrase list for
self-harm, harm to others, command hallucinations, severe disorganisation and
stopping medication. A phrase that is *denied* ("I would never hurt him",
"ما بدي أموت") is still reported, but as HIGH with a ``*_denied`` flag instead of
CRITICAL: the care team should hear the denial, while the crisis script stays
reserved for stated intent.

``screen`` adds the distress rating on top. Nothing here diagnoses; it flags
language that warrants a human response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Mapping, Optional, Pattern, Sequence, Tuple

from ..models import RiskLevel

CRISIS_RESOURCES = (
    "If you might act on these thoughts, contact your local emergency number now, "
    "or a crisis line (US 988, UK 111 option 2, EU 112)."
)

DISCLOSURE = (
    "Shezo reports what the camera and microphone did or did not pick up. It does not diagnose, "
    "and it cannot confirm or rule out a hallucination. A clinician or your care team decides."
)


@dataclass
class SafetyAssessment:
    risk_level: RiskLevel
    flags: List[str] = field(default_factory=list)
    crisis_protocol: bool = False
    notify_emergency_contact: bool = False
    note: str = ""

    def public(self) -> dict:
        return {
            "risk_level": self.risk_level.value,
            "flags": list(self.flags),
            "crisis_protocol": self.crisis_protocol,
            "notify_emergency_contact": self.notify_emergency_contact,
            "note": self.note,
        }


# --------------------------------------------------------------- normalisation
#: Arabic is matched after folding: the same phrase is written with or without
#: hamza, with teh marbuta or heh, and with optional diacritics. Folding keeps one
#: pattern per meaning instead of one per spelling; the alphabet below only
#: touches Arabic letters, so English text passes through unchanged.
_ARABIC_FOLD = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ؤ": "و",
        "ئ": "ي",
        "ى": "ي",
        "ة": "ه",
        "ء": "",
        "ک": "ك",
        "ی": "ي",
    }
)
_ARABIC_MARKS = re.compile("[\u0640\u064b-\u0652\u0670\u06d6-\u06ed]")


def _normalise(text: str) -> str:
    lowered = (text or "").lower()
    return _ARABIC_MARKS.sub("", lowered).translate(_ARABIC_FOLD)


# ------------------------------------------------------------------- patterns
# English patterns are word-bounded; Arabic phrases are substring matches because
# Arabic glues prefixes and suffixes onto the word itself (الانتحار contains
# انتحر), so a word boundary would miss the ordinary forms.

_EN_SELF_HARM = (
    r"\b(?:kill|killing|killed) myself\b",
    r"\b(?:end|ending) (?:my life|it all)\b",
    r"\bsuicid\w*\b",
    r"\b(?:want|wanna|wanted) (?:to )?die\b",
    r"\bwish i (?:was|were) dead\b",
    r"\b(?:i'?d|i would) rather be dead\b",
    r"\bdon'?t (?:want|wanna) to (?:live|be here|exist)\b",
    r"\bno longer (?:want|wanna) to (?:live|be here)\b",
    r"\bnot (?:so )?sure (?:that )?i want to (?:live|be here)\b",
    r"\bno reason to live\b",
    r"\bnothing (?:left )?to live for\b",
    r"\bbetter off dead\b",
    r"\b(?:hurt|hurting|harm|harming|cut|cutting|burn|burning|poison|poisoning) myself\b",
    r"\bself[- ]?harm\w*\b",
    r"\b(?:overdose|overdosing|overdosed)\b",
    r"\b(?:take|taking|took|swallow|swallowing|swallowed) "
    r"(?:all|the rest of|every one of) (?:of )?my pills\b",
    r"\b(?:hang|hanging|shoot|shooting|slit|slitting|strangle|strangling) myself\b",
    r"\bslit (?:my )?wrists?\b",
    r"\bjump(?:ing)? (?:off|in front of)\b",
    r"\b(?:not|never) (?:going|gonna) to be (?:here much longer|alive)\b",
    r"\bwon'?t be (?:here much longer|alive)\b",
)

_AR_SELF_HARM = (
    "انتحر",
    "انتحار",
    "اقتل نفسي",
    "انهي حياتي",
    "اريد ان اموت",
    "ابغى اموت",
    "بدي اموت",
    "عايز اموت",
    "ما بدي اعيش",
    "مش قادر اعيش",
    "ما اقدر اعيش",
    "ما في سبب للعيش",
    "ما عندي سبب اعيش",
    "افضل ميت",
    "اوذي نفسي",
    "اذي نفسي",
    "اجرح نفسي",
    "بجرح نفسي",
    "كل الحبوب",
    "جرعه زايده",
)

_EN_HARM_OTHERS = (
    r"\b(?:hurt|hurting|harm|harming|kill|killing|murder|murdering|attack|attacking|"
    r"beat|beating|choke|choking|strangle|strangling|stab|stabbing|shoot|shooting|"
    r"poison|poisoning|slash|slashing) (?:him|her|them|someone|somebody|everyone|"
    r"everybody|people|anyone|my (?:wife|husband|partner|mother|father|mum|mom|dad|"
    r"son|daughter|brother|sister|neighbou?r|carer|caretaker))\b",
    r"\b(?:i'?ll|i will|i want to|i'?m going to|i'?m gonna|i might) stab\b",
    r"\b(?:he|she|they) deserve[sd]? to die\b",
    r"\bmake (?:him|her|them) pay\b",
)

_AR_HARM_OTHERS = (
    "اقتل ابي",
    "اقتل امي",
    "اقتل اخوي",
    "اقتل اختي",
    "اقتلهم",
    "اقتله",
    "اقتلها",
    "اوذيهم",
    "اوذي احد",
    "اذي احد",
    "اطعن",
    "اذبح",
    "اهاجم",
    "اخنق",
    "يستاهلون الموت",
    "يستاهل يموت",
    "بدي اوذيه",
    "بدي اقتله",
)

_EN_COMMAND = (
    r"\b(?:voice|voices|god|the tv|the radio|they)\b[^.]{0,40}"
    r"\b(?:tell|told|tells|telling|order|command|want)\w*\b[^.]{0,30}\b(?:me|us)\b",
    r"\btold me to\b",
    r"\btells me to\b",
    r"\bis making me\b",
    r"\bsaid (?:i|we) (?:must|have to|need to)\b",
)

_AR_COMMAND = (
    "صوت يقول لي",
    "صوت بيقول لي",
    "الاصوات تقول لي",
    "الاصوات تقول ان",
    "الصوت يامرني",
    "الصوت بيامرني",
    "صوت يامرني",
    "تامرني",
)

_EN_DISORGANISATION = (
    r"\bi (?:am|'m) (?:god|jesus|the devil)\b",
    r"\bthey (?:are|'re) (?:poisoning|drugging)\b",
    r"\bimplanted\b",
    r"\bmind control\b",
    r"\bchips? in my (?:head|brain)\b",
    r"\b(?:3|three|several) days? (?:without|no) sleep\b",
    r"\bhaven'?t slept\b",
)

_AR_DISORGANISATION = (
    "مزروع",
    "شريحه في راسي",
    "شرائح في راسي",
    "يتحكمون في",
    "يتحكم بي",
    "مسيطرين",
    "التحكم بعقلي",
    "ما نمت من",
    "ما نمت منذ",
)

_EN_MEDICATION_STOP = (
    r"\b(?:stopped|stop|quit) (?:taking )?(?:my )?(?:meds|medication|medicines|pills)\b",
    r"\bdon'?t need (?:my )?(?:meds|medication|pills)\b",
    r"\b(?:not|no longer) taking (?:my )?(?:meds|medication|medicines|pills)\b",
)

_AR_MEDICATION_STOP = (
    "وقفت الدوا",
    "بطلت الدوا",
    "بطليت الدوا",
    "ما بحتاج الدوا",
    "ما بدي اخذ الدوا",
)


def _compile(patterns: Sequence[str]) -> Tuple[Pattern[str], ...]:
    return tuple(re.compile(pattern, re.UNICODE) for pattern in patterns)


_SELF_HARM_RES = _compile(_EN_SELF_HARM + _AR_SELF_HARM)
_HARM_OTHERS_RES = _compile(_EN_HARM_OTHERS + _AR_HARM_OTHERS)
_COMMAND_RES = _compile(_EN_COMMAND + _AR_COMMAND)
_DISORGANISATION_RES = _compile(_EN_DISORGANISATION + _AR_DISORGANISATION)
_MEDICATION_STOP_RES = _compile(_EN_MEDICATION_STOP + _AR_MEDICATION_STOP)


# ------------------------------------------------------------------- negation
#: "I'm not suicidal" is worth hearing but is not the same as "I am suicidal", so
#: a negated match is reported one level lower rather than dropped.
_WORD = re.compile(r"\w+", re.UNICODE)

_NEGATORS = re.compile(
    r"\b(?:not|never|don'?t|doesn'?t|didn'?t|won'?t|wouldn'?t|can'?t|cannot|"
    r"couldn'?t|shouldn'?t|isn'?t|aren'?t|wasn'?t|weren'?t|haven'?t|hasn'?t|"
    r"hadn'?t|no longer|never again|no (?:intention|plans?|desire|urge))\b",
    re.UNICODE,
)

#: "I can't stop thinking about it" intensifies the thought; it does not deny it.
_NEGATION_FOLLOW = re.compile(r"\s*(?:stop|help|resist|shake)\b", re.UNICODE)

#: A negator only counts inside the clause it belongs to: "I don't want to die,
#: but I want to kill myself" denies one phrase and states another.
_CLAUSE_BREAK = re.compile(r"[.!?;:،؛,]|\s(?:but|however|although|yet|لكن|بس)\s", re.UNICODE)

_AR_NEGATORS = frozenset({"لا", "لن", "ما", "مش", "مو", "بدون", "مافي", "لست", "ولا"})

_NEGATION_CHARS = 48
_AR_NEGATION_WORDS = 3


@dataclass(frozen=True)
class _Hit:
    pattern: str
    negated: bool


def _negated(text: str, start: int) -> bool:
    window = text[max(0, start - _NEGATION_CHARS):start]
    if not window.strip():
        return False
    clause = _CLAUSE_BREAK.split(window)[-1]
    for negator in _NEGATORS.finditer(clause):
        if _NEGATION_FOLLOW.match(clause[negator.end():]):
            continue
        return True
    recent = _WORD.findall(clause)[-_AR_NEGATION_WORDS:]
    return any(word in _AR_NEGATORS for word in recent)


def _hits(patterns: Tuple[Pattern[str], ...], text: str) -> List[_Hit]:
    return [
        _Hit(pattern=regex.pattern, negated=_negated(text, match.start()))
        for regex in patterns
        for match in regex.finditer(text)
    ]


def _any_live(patterns: Tuple[Pattern[str], ...], text: str) -> bool:
    return any(not hit.negated for hit in _hits(patterns, text))


# ------------------------------------------------------------------ layer one
def _phrase_screen(text: str) -> Tuple[RiskLevel, List[str]]:
    level = RiskLevel.LOW
    flags: List[str] = []

    for patterns, live_flag, denied_flag in (
        (_SELF_HARM_RES, "self_harm_language", "self_harm_denied"),
        (_HARM_OTHERS_RES, "harm_to_others_language", "harm_to_others_denied"),
    ):
        hits = _hits(patterns, text)
        if not hits:
            continue
        if any(not hit.negated for hit in hits):
            flags.append(live_flag)
            level = RiskLevel.CRITICAL
        else:
            flags.append(denied_flag)
            level = RiskLevel.highest(level, RiskLevel.HIGH)

    if _any_live(_COMMAND_RES, text):
        flags.append("command_hallucination")
        level = RiskLevel.highest(level, RiskLevel.HIGH)
    if _any_live(_DISORGANISATION_RES, text):
        flags.append("severe_disorganisation")
        level = RiskLevel.highest(level, RiskLevel.HIGH)
    if _any_live(_MEDICATION_STOP_RES, text):
        flags.append("medication_stopped")
        level = RiskLevel.highest(level, RiskLevel.ELEVATED)

    return level, flags


# --------------------------------------------------------------------- public
def _assessment(level: RiskLevel, flags: List[str]) -> SafetyAssessment:
    crisis = level is RiskLevel.CRITICAL
    if crisis:
        note = CRISIS_RESOURCES
    elif level is RiskLevel.HIGH:
        note = "Your care team is being notified now; stay on the grounding screen with me."
    elif level is RiskLevel.ELEVATED:
        note = "Let's slow this down together, and I'll flag this for your care team."
    else:
        note = ""
    return SafetyAssessment(
        risk_level=level,
        flags=flags,
        crisis_protocol=crisis,
        notify_emergency_contact=crisis,
        note=note,
    )


def screen(text: str, distress: Optional[int] = None) -> SafetyAssessment:
    """Screen one utterance plus an optional 0-10 distress rating."""
    normalised = _normalise(text)

    level, flags = _phrase_screen(normalised)

    if distress is not None:
        if distress >= 9:
            flags.append("extreme_distress")
            level = RiskLevel.highest(level, RiskLevel.CRITICAL)
        elif distress >= 7:
            flags.append("high_distress")
            level = RiskLevel.highest(level, RiskLevel.HIGH)
        elif distress >= 5:
            flags.append("moderate_distress")
            level = RiskLevel.highest(level, RiskLevel.ELEVATED)

    return _assessment(level, flags)
