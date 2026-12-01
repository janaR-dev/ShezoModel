"""Turn a patient's sentence into a structured claim the engine can test.

Modality (visual, auditory, mixed, other) and the command flag come from the
trained models in ``shezo.ai.learned``; their weights live in ``shezo/ai/models``
and are rebuilt by ``py -m shezo.ai.train``. The cue lexicons below are the
fallback for a missing artifact or an unclear prediction. Entities stay a lexicon
lookup on purpose: the sensor layer only needs to know which detector label could
corroborate a report, and a table is the honest way to say that.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from ..models import Modality
from . import learned

_VISUAL_CUES = (
    "see", "seeing", "saw", "look", "looking", "watch", "watching", "staring",
    "standing", "there's", "there is", "there was", "in the corner", "shadow",
    "shadows", "figure", "figures", "silhouette", "face", "faces", "eyes",
    "hand", "hands", "apparition", "ghost", "ghosts", "camera", "cameras",
    "screen", "screens", "light", "lights", "flash", "flashes", "blood",
    "bug", "bugs", "spider", "spiders", "snake", "snakes", "insect",
    "insects", "moving", "crawl", "crawling", "out the window", "behind me",
)

_AUDITORY_CUES = (
    "hear", "hearing", "heard", "voice", "voices", "whisper", "whispers",
    "whispering", "talking", "speak", "speaks", "speaking", "says", "said",
    "noise", "noises", "music", "buzzing", "humming", "screaming",
    "calling my name", "knocking", "static", "tells me", "told me",
)

_COMMAND_CUES = (
    "tells me to", "tell me to", "told me to", "telling me to", "wants me to", "want me to",
    "says i should", "said i should", "commands me", "commanding me",
    "orders me", "is making me", "makes me do", "told me not to tell",
    "said not to tell", "tells me not to tell", "says to hurt",
)

# Entities the vision layer can plausibly detect, plus common benign objects
# that get reported during psychosis. Keys are canonical entity names.
ENTITY_LEXICON = {
    "person": ("person", "man", "woman", "someone", "somebody", "figure", "guy",
               "lady", "child", "kid", "people", "men", "women", "intruder",
               "stranger", "visitor", "apparition", "ghost", "shadow"),
    "face": ("face", "faces", "eyes", "staring", "smiling"),
    "hand": ("hand", "hands", "fingers"),
    "animal": ("dog", "cat", "rat", "mouse", "bird", "snake", "spider", "bug",
               "bugs", "insect", "cockroach", "worm"),
    "camera": ("camera", "cameras", "lens", "webcam"),
    "phone": ("phone", "smartphone", "device"),
    "vehicle": ("car", "van", "truck", "vehicle"),
    "object": ("box", "bag", "chair", "door", "window", "mirror", "tv",
               "television", "computer", "lamp"),
}

_CHECK_CUES = (
    "is this real", "is that real", "check the room", "can you see",
    "can you hear", "am i seeing", "am i hearing", "is it there",
    "reality check", "check reality",
)

_WORD_RE = re.compile(r"[a-z0-9']+")

#: One alternation per cue family instead of one regex search per cue: ~50
#: separate searches per check became one, which matters because claim parsing is
#: the only hot loop. The visual and auditory lexicons are word-bounded, so "see"
#: no longer fires on "foresee" or "hand" on "handsome"; every inflected form a
#: cue needs is listed explicitly instead.

def _any_cue(cues: tuple) -> "re.Pattern[str]":
    ordered = sorted(cues, key=len, reverse=True)
    return re.compile("|".join(re.escape(cue) for cue in ordered))


def _whole_word(words: tuple) -> "re.Pattern[str]":
    ordered = sorted(words, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(word) for word in ordered) + r")\b")


_VISUAL_RE = _whole_word(_VISUAL_CUES)
_AUDITORY_RE = _whole_word(_AUDITORY_CUES)
_COMMAND_RE = _any_cue(_COMMAND_CUES)
_CHECK_RE = _any_cue(_CHECK_CUES)
_ENTITY_RES = {
    canonical: _whole_word(synonyms) for canonical, synonyms in ENTITY_LEXICON.items()
}


#: Below this probability the trained head is not clear enough to answer on its
#: own. The modality decides which sensor path is used, so a coin flip would be
#: worse than saying nothing.
MODEL_CONFIDENCE = 0.45


def _learned_modality(lowered: str) -> Optional[Modality]:
    prediction = learned.classify("claim_modality", lowered)
    if prediction is None or prediction.confidence < MODEL_CONFIDENCE:
        return None
    try:
        return Modality(prediction.label)
    except ValueError:
        return None


def _learned_command(lowered: str) -> Optional[bool]:
    prediction = learned.classify("claim_command", lowered)
    if prediction is None or prediction.confidence < MODEL_CONFIDENCE:
        return None
    return prediction.label == "command"


_ENTITY_TO_LABEL = {
    "person": "person",
    "face": "person",
    "hand": "person",
    "animal": "animal",
    "camera": "camera",
    "phone": "phone",
    "vehicle": "vehicle",
    "object": "object",
}


@dataclass
class Claim:
    text: str
    modality: Modality
    entities: List[str] = field(default_factory=list)
    is_command: bool = False
    asks_for_check: bool = False
    word_count: int = 0

    @property
    def sensor_target(self) -> List[str]:
        """Vision labels that would corroborate this claim."""
        return sorted({_ENTITY_TO_LABEL[e] for e in self.entities if e in _ENTITY_TO_LABEL})

    def public(self) -> dict:
        return {
            "text": self.text,
            "modality": self.modality.value,
            "entities": list(self.entities),
            "is_command": self.is_command,
            "sensor_target": self.sensor_target,
        }


def _lexicon_modality(lowered: str) -> Modality:
    visual = _VISUAL_RE.search(lowered) is not None
    audio = _AUDITORY_RE.search(lowered) is not None
    if visual and audio:
        return Modality.MIXED
    if audio:
        return Modality.AUDITORY
    if visual:
        return Modality.VISUAL
    return Modality.OTHER


def _resolve_modality(lowered: str) -> Modality:
    """The trained head decides; the lexicon answers when the head cannot.

    On the blind holdout the head scored 18/24 against 16/24 for the cues, and a
    lexicon-first hybrid scored 17/24, so the model keeps the decision and the
    lexicon is the fallback for a missing artifact or an unclear prediction.
    """
    return _learned_modality(lowered) or _lexicon_modality(lowered)


def parse_claim(text: str) -> Claim:
    lowered = (text or "").lower()
    words = _WORD_RE.findall(lowered)

    modality = _resolve_modality(lowered)

    entities: List[str] = [
        canonical
        for canonical, pattern in _ENTITY_RES.items()
        if pattern.search(lowered) is not None
    ]

    command = _learned_command(lowered)
    is_command = command if command is not None else _COMMAND_RE.search(lowered) is not None
    asks_for_check = _CHECK_RE.search(lowered) is not None

    return Claim(
        text=(text or "").strip(),
        modality=modality,
        entities=entities,
        is_command=is_command,
        asks_for_check=asks_for_check or not text.strip(),
        word_count=len(words),
    )
