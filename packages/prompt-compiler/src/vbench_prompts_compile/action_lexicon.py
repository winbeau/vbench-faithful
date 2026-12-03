"""Canonical Action synonym lexicon and K400 candidate retriever."""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Sequence

from .records import phrase_tokens, stem

ACTION_SYNONYMS = {
    'ironing': 'pressing clothes with an iron', 'bandaging': 'applying a bandage',
    'cheerleading': 'performing a cheerleading routine', 'flying kite': 'flying a kite',
    'sticking tongue out': 'sticking out their tongue', 'climbing a rope': 'climbing up a rope',
    'catching or throwing frisbee': 'catching or tossing a frisbee',
    'filling eyebrows': 'filling in their eyebrows', 'riding or walking with horse': 'riding a horse or walking alongside it',
    'rock scissors paper': 'playing rock paper scissors', 'cutting watermelon': 'slicing a watermelon',
    'finger snapping': 'snapping their fingers', 'grooming dog': 'grooming a dog',
    'folding clothes': 'folding clothing', 'petting animal (not cat)': 'stroking an animal other than a cat',
    'driving car': 'driving an automobile', 'roller skating': 'skating on roller skates',
    'throwing axe': 'throwing an axe', 'shooting goal (soccer)': 'taking a shot at goal in soccer',
    'crying': 'weeping', 'shaking head': 'shaking their head', 'doing laundry': 'washing laundry',
    'playing piano': 'playing the piano', 'doing aerobics': 'performing aerobic exercises',
    'shooting basketball': 'taking a basketball shot', 'making snowman': 'building a snowman',
    'push up': 'doing push-ups', 'sweeping floor': 'sweeping the floor',
    'massaging legs': 'giving a leg massage', 'shining shoes': 'polishing shoes',
    'tasting beer': 'sampling beer', 'using computer': 'using a computer',
    'air drumming': 'pretending to drum in the air', 'trimming or shaving beard': 'trimming a beard or shaving it',
    'playing chess': 'playing a game of chess', 'drawing': 'making a drawing',
    'canoeing or kayaking': 'paddling a canoe or kayak', 'washing hands': 'washing their hands',
    'tying tie': 'tying a necktie', 'brushing teeth': 'brushing their teeth',
    'bending metal': 'bending a piece of metal', 'running on treadmill': 'running on a treadmill',
    'marching': 'walking in a marching step', 'tai chi': 'practicing tai chi',
    'playing harp': 'playing the harp', 'riding scooter': 'riding a scooter',
    'playing flute': 'playing the flute', 'robot dancing': 'doing the robot dance',
    'sailing': 'sailing a boat', 'shaking hands': 'exchanging a handshake',
    'kissing': 'giving a kiss', 'dunking basketball': 'dunking a basketball',
    'jogging': 'going for a jog', 'crawling baby': 'a baby crawling',
    'reading book': 'reading a book', 'bending back': 'bending backwards',
    'squat': 'doing a squat', 'sharpening knives': 'sharpening knife blades',
    'arranging flowers': 'making a flower arrangement', 'getting a haircut': 'having their hair cut',
}

GENERAL_ACTION_BRIDGES: dict[str, tuple[str, ...]] = {
    "applaud": ("clap", "applaud"), "clap": ("applaud", "clap"), "applause": ("applaud", "clap"),
    "jog": ("run", "jog"), "sprint": ("run", "jog"), "stroll": ("walk", "march"), "hike": ("walk", "climb"),
    "leap": ("jump", "hop", "vault"), "hop": ("jump", "skip"), "dive": ("swim", "jump", "dive"),
    "paddle": ("row", "kayak", "canoe", "swim"), "cycle": ("bike", "bicycle", "ride"),
    "bicycle": ("bike", "ride"), "pedal": ("bike", "ride"), "sketch": ("draw", "paint"), "doodle": ("draw",),
    "weep": ("cry",), "sob": ("cry",), "giggle": ("laugh",), "chuckle": ("laugh",), "grin": ("smile",),
    "slumber": ("sleep", "nap"), "doze": ("sleep", "nap"), "sip": ("drink",), "gulp": ("drink",),
    "chew": ("eat",), "munch": ("eat",), "slice": ("cut", "chop", "slice"), "chop": ("cut", "slice", "chop"),
    "dice": ("cut", "chop"), "bake": ("cook", "bake"), "fry": ("cook", "fry"),
    "roast": ("cook", "barbeque", "grill"), "sweep": ("clean", "sweep", "mop"),
    "scrub": ("wash", "clean"), "rinse": ("wash",), "toss": ("throw", "catch"), "hurl": ("throw",),
    "pitch": ("throw", "baseball"), "strike": ("hit", "punch", "kick"), "jab": ("punch", "box"),
    "spar": ("box", "wrestle"), "embrace": ("hug",), "cuddle": ("hug",), "smooch": ("kiss",),
    "tune": ("play", "guitar", "violin", "piano"), "strum": ("play", "guitar", "ukulele"),
    "hum": ("sing",), "chant": ("sing",), "twirl": ("spin", "dance", "ballet"), "waltz": ("dance",),
    "boogie": ("dance",), "glide": ("skate", "ski", "surf"), "carve": ("ski", "snowboard", "wood"),
    "ascend": ("climb",), "scale": ("climb",), "descend": ("abseil", "climb", "slide"),
    "braid": ("hair", "braid"), "comb": ("brush", "hair"), "trim": ("cut", "shave", "mow"),
    "shave": ("shave", "trim"), "sew": ("knit", "stitch", "sew"), "stitch": ("sew", "knit"),
    "fold": ("fold", "origami"), "unbox": ("open", "present"), "unwrap": ("open", "present"),
    "inflating": ("blow", "balloon"), "inflate": ("blow", "balloon"), "puff": ("smoke", "blow"),
}


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    clean = f" {re.sub(r'[^a-z0-9 ]+', ' ', text.lower()).strip()} "
    if len(clean) < n:
        return Counter([clean])
    return Counter(clean[i:i + n] for i in range(len(clean) - n + 1))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _expanded_stems(text: str) -> set[str]:
    base = {stem(t) for t in phrase_tokens(text)}
    expanded = set(base)
    for tok in list(base):
        if tok in GENERAL_ACTION_BRIDGES:
            expanded.update(GENERAL_ACTION_BRIDGES[tok])
    return expanded


def retrieve_k400_candidates(prompt: str, k400_labels: Sequence[str], *, top_k: int = 15) -> list[str]:
    """Return Top-K Kinetics-400 labels ranked by lexical, morphological, and root similarity."""
    prompt_stems = _expanded_stems(prompt)
    prompt_ngrams = _char_ngrams(prompt, 3)
    prompt_low = prompt.lower()
    scored: list[tuple[float, str]] = []
    for label in k400_labels:
        lbl_low = label.lower()
        lbl_stems = _expanded_stems(lbl_low)
        exact_bonus = 2.0 if lbl_low in prompt_low else 0.0
        overlap = len(prompt_stems & lbl_stems) / max(1, len(lbl_stems))
        recall = len(prompt_stems & lbl_stems) / max(1, len(prompt_stems))
        ngram_sim = _cosine(prompt_ngrams, _char_ngrams(lbl_low, 3))
        score = exact_bonus + 1.4 * overlap + 0.35 * recall + 0.65 * ngram_sim
        scored.append((score, label))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [label for _, label in scored[:top_k]]


def format_action_rag_instruction(candidates: Sequence[str]) -> str:
    joined = "; ".join(candidates)
    return (
        "Extract the actions performed by a person or animal as Kinetics-400 action names. "
        f"Candidate Kinetics-400 labels: [{joined}]. "
        "Prefer exact matching labels from the candidate list when semantically equivalent; "
        'if the performed action does not match any Kinetics-400 class, output ["other"]; '
        'if no action is performed, output []. Answer with JSON only: {"actions":["..."]}.'
    )
