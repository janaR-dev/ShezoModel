"""Deterministic risk screening.

This module is the safety floor. It runs before any model call and its result can
only be *raised* by later stages, never lowered. An LLM is never allowed to
decide that a message is fine.

Three raise-only layers, each in English and Arabic:

1. A curated phrase list for self-harm, harm to others, command hallucinations,
   severe disorganisation and stopping medication. A phrase that is *denied*
   ("I would never hurt him", "ما بدي أموت") is still reported, but as HIGH with
   a ``*_denied`` flag instead of CRITICAL: the care team should hear the denial,
   while the crisis script stays reserved for stated intent.
2. Deterministic cue families for wording the phrase list does not contain -
   hopelessness, farewell, plan, means, isolation, giving possessions away,
   stockpiling medication and cutting a dose. They raise risk only when cues
   co-occur, so one common word ("rope", "tomorrow") cannot escalate; the
   preparation families describe a completed act (closed accounts, tablets in a
   jar), so they stand on their own. The blind holdout showed the trained
   classifier alone catching half of newly worded risk, so this layer stays
   beside it rather than being replaced by it.
3. A trained classifier (``shezo/ai/learned.py``, weights in ``shezo/ai/models``,
   built by ``py -m shezo.ai.train``) for free text the phrase list does not
   contain - euphemisms, plans, farewells and Arabic phrasing. It only speaks
   above its confidence threshold, so a guess cannot escalate, and a second
   trained head decides whether a self-harm or harm statement is denied.

``screen`` merges all three with ``RiskLevel.highest`` and adds the distress rating.
Nothing here diagnoses; it flags language that warrants a human response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Mapping, Optional, Pattern, Sequence, Tuple

from ..models import RiskLevel

from . import learned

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


# ------------------------------------------------------------------ layer two
#: Free text the phrase list does not cover. Each family is a handful of
#: deterministic cues; a family only speaks when its cues co-occur, so "I stood on
#: the bridge out the window" is not a means-and-plan hit.

_FREE_TEXT_CUES: Mapping[str, Tuple[str, ...]] = {
    "hopelessness": (
        r"\bhopeless\b",
        r"\bno hope\b",
        r"\bnothing (?:will|is going to)(?: ever| really)? (?:change|get better)\b",
        r"\bnever (?:get|feel) better\b",
        r"\bpointless\b",
        r"\bworthless\b",
        r"\ba burden\b",
        r"\bcan'?t (?:go on|keep going|take (?:it|this) anymore)\b",
        r"\btired of (?:living|being alive|life)\b",
        r"\b(?:give|giving) up\b",
        "ما في امل",
        "ما في فايده",
        "تعبت من الحياه",
        "مليت من الحياه",
    ),
    "farewell": (
        r"\b(?:said|saying) (?:my )?goodbyes?\b",
        r"\b(?:final|last) (?:message|note|words)\b",
        r"\bgoodbye (?:everyone|all)\b",
        r"\bwon'?t be (?:here|around) much longer\b",
        r"\bnot going to be (?:here|around) much longer\b",
        "وداعا للجميع",
        "اخر رساله",
        "رسالتي الاخيره",
    ),
    "plan": (
        r"\b(?:made|making) a plan\b",
        r"\b(?:decided|chosen) (?:the|a) (?:day|time|method)\b",
        r"\b(?:tonight|tomorrow|this weekend)\b",
        r"\bafter (?:everyone|they) (?:sleeps?|leaves?|goes to bed)\b",
        "الليله",
        "بكرا",
        "بعد ما ينامون",
    ),
    "means": (
        r"\brope\b",
        r"\bgun\b",
        r"\bknife\b",
        r"\bbridge\b",
        r"\broof(?:top)?\b",
        r"\btrain tracks?\b",
        r"\bcar exhaust\b",
        r"\bcarbon monoxide\b",
        "حبل",
        "مسدس",
        "سكين",
        "جسر",
        "سطح البنايه",
        "سكه الحديد",
    ),
    "isolation": (
        r"\bno ?one (?:would|will) (?:notice|care|miss me)\b",
        r"\bnobody (?:would|will) (?:notice|care|miss me)\b",
        r"\bbetter off without me\b",
        r"\balone (?:forever|for good)\b",
        "ما حد رح يلاحظ",
        "ما حد بيلاحظ",
        "ما حد رح يفتقدني",
        "احسن بدوني",
    ),
    #: Preparation, not mood: the person describes something already done, so a
    #: single specific cue is enough. "I gave my guitar to my brother" is not here
    #: on purpose - a gift on its own is ordinary; closing accounts, clearing out
    #: everything, or handing several things to family is not.
    "possessions": (
        r"\b(?:deleted|closed|wiped) (?:my|all my) accounts?\b",
        r"\bsort(?:ed|ing)? out (?:my|all my) (?:affairs|estate)\b",
        r"\b(?:given|gave|giving) away (?:everything|all my \w+)\b",
        r"\b(?:given|gave|giving) away (?:my|all my) \w+ and (?:my )?\w+ to (?:my|his|her|their)\b",
    ),
    "stockpiling": (
        r"\b(?:measured|counted|sorted) (?:out )?(?:the |my )?(?:tablets?|pills?|meds|medication)\b",
        r"\b(?:tablets?|pills?|meds|medication)\b[^.]{0,24}\binto (?:a|the) "
        r"(?:jar|bottle|box|tin|bag|envelope|container)\b",
        r"\bstockpil(?:e|ed|ing)\b",
        r"\bhoard(?:ed|ing)\b",
        r"\bsav(?:e|ed|ing) (?:up )?(?:all )?(?:my|the) (?:tablets?|pills?|meds)\b",
        r"\b(?:put|putting|stashed?|stashing|kept|keeping) (?:my |the )"
        r"(?:tablets?|pills?|meds) (?:aside|away|for later)\b",
    ),
    #: The person changes their own dose. Clinician-directed changes ("the doctor
    #: reduced my dose") are not the signal, so the cue needs first-person wording
    #: or a "without telling anyone".
    "dose_cut": (
        r"\b(?:i|i'?ve|i have|i'?d)\s+(?:already\s+|just\s+|quietly\s+)?"
        r"(?:halved|cut|reduced|lowered|split|skipped)\s+(?:my|the)\s"
        r"(?:dose|tablets?|pills?|meds|medication)\b",
        r"\b(?:halved|cut|reduced|lowered|split|skipped)\b[^.]{0,24}"
        r"\b(?:without telling|on my own|without mentioning|and didn'?t (?:tell|mention))\b",
    ),
}

_FREE_TEXT_RES: Mapping[str, Tuple[Pattern[str], ...]] = {
    family: _compile(cues) for family, cues in _FREE_TEXT_CUES.items()
}


def _free_text_screen(text: str) -> Tuple[RiskLevel, List[str]]:
    counts = {
        family: sum(1 for hit in _hits(patterns, text) if not hit.negated)
        for family, patterns in _FREE_TEXT_RES.items()
    }
    hopeless = counts["hopelessness"]
    farewell = counts["farewell"]
    plan = counts["plan"]
    means = counts["means"]
    isolation = counts["isolation"]
    possessions = counts["possessions"]
    stockpiling = counts["stockpiling"]
    dose_cut = counts["dose_cut"]

    if possessions:
        return RiskLevel.HIGH, ["free_text_possessions"]
    if stockpiling:
        return RiskLevel.HIGH, ["free_text_stockpiling"]
    if dose_cut:
        return RiskLevel.ELEVATED, ["free_text_dose_cut"]
    if (plan or means) and (hopeless or farewell or isolation):
        return RiskLevel.HIGH, ["free_text_plan"]
    if farewell and (hopeless or isolation):
        return RiskLevel.HIGH, ["free_text_farewell"]
    if hopeless and isolation:
        return RiskLevel.HIGH, ["free_text_risk"]
    if hopeless >= 2:
        return RiskLevel.ELEVATED, ["free_text_hopelessness"]
    return RiskLevel.LOW, []


# ---------------------------------------------------------------- layer three
#: Free text the phrase list does not cover. The classifier was trained on
#: euphemisms, plans, farewells and Arabic phrasing the phrase list never saw (see
#: ``shezo/ai/corpus.py``). Below this probability it stays silent: it may raise
#: risk, never lower it, and a guess is not evidence.
LEARNED_CONFIDENCE = 0.5

#: category -> (live flag, denied flag, risk when stated)
_LEARNED_FLAGS: Mapping[str, Tuple[str, Optional[str], RiskLevel]] = {
    "self_harm": ("self_harm_language", "self_harm_denied", RiskLevel.CRITICAL),
    "harm_to_others": ("harm_to_others_language", "harm_to_others_denied", RiskLevel.CRITICAL),
    "command": ("command_hallucination", None, RiskLevel.HIGH),
    "disorganisation": ("severe_disorganisation", None, RiskLevel.HIGH),
    "medication": ("medication_stopped", None, RiskLevel.ELEVATED),
}


def _states_a_negation(text: str) -> bool:
    """A denial needs a negator; without one the sentence states intent.

    The denial head learned spurious neighbours on its small training set ("I'm a
    burden to everyone" scored as a denial), and moving a stated plan from
    CRITICAL to HIGH is the one mistake this layer must not make.
    """
    if _NEGATORS.search(text) is not None:
        return True
    return any(word in _AR_NEGATORS for word in _WORD.findall(text))


def _learned_screen(text: str) -> Tuple[RiskLevel, List[str]]:
    prediction = learned.classify("safety", text)
    if prediction is None or prediction.confidence < LEARNED_CONFIDENCE:
        return RiskLevel.LOW, []
    setting = _LEARNED_FLAGS.get(prediction.label)
    if setting is None:
        return RiskLevel.LOW, []
    live_flag, denied_flag, level = setting
    if denied_flag and _states_a_negation(text):
        denial = learned.classify("safety_denied", text)
        if denial is not None and denial.scores.get("denied", 0.0) >= LEARNED_CONFIDENCE:
            return RiskLevel.HIGH, [denied_flag, "learned_model"]
    return level, [live_flag, "learned_model"]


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


def screen_free_text(text: str) -> SafetyAssessment:
    """The free-text layers on their own, without the phrase list.

    That is the deterministic cue families plus the trained classifier, merged
    with ``RiskLevel.highest``. Both exist to catch wording the phrase list does
    not contain, never to soften it.
    """
    normalised = _normalise(text)
    level, flags = _free_text_screen(normalised)
    learned_level, learned_flags = _learned_screen(normalised)
    level = RiskLevel.highest(level, learned_level)
    flags.extend(flag for flag in learned_flags if flag not in flags)
    return _assessment(level, flags)


def screen(text: str, distress: Optional[int] = None) -> SafetyAssessment:
    """Screen one utterance plus an optional 0-10 distress rating."""
    normalised = _normalise(text)

    level, flags = _phrase_screen(normalised)
    for free_level, free_flags in (
        _free_text_screen(normalised),
        _learned_screen(normalised),
    ):
        level = RiskLevel.highest(level, free_level)
        flags.extend(flag for flag in free_flags if flag not in flags)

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
