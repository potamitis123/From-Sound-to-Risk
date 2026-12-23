"""Rules that turn model outputs into flags. Pure numpy; thresholds match the paper's code."""
from __future__ import annotations

import re
import unicodedata

import numpy as np

# ---------------------------------------------------------------- CLAP emotion

CLAP_TAXONOMY: dict[str, list[str]] = {
    "stress": ["stressed breathing", "incoherent wording", "tense voice", "shaky voice",
               "panicked breathing", "hyperventilation", "urgent whisper", "raised voice"],
    "pain": ["crying in pain", "groaning in pain", "pain scream", "moaning from pain"],
    "despair": ["desperate crying", "sobbing in despair", "pleading voice", "hopeless crying"],
    "cry": ["crying", "weeping", "sobbing", "whimpering"],
    "agony": ["agonizing scream", "screaming in agony", "moaning in agony"],
    "high_agitation": ["aggressive shouting", "angry yelling", "frantic shouting",
                       "panicked screaming", "arguing loudly", "raised voice", "fear"],
}
CLAP_NEUTRALS = ["calm talking", "neutral conversation", "polite conversation",
                 "background noise", "silence", "soft music", "traffic ambience"]
CLAP_TEMPLATE = "This audio expresses {}."
CLAP_BOOST = {"high_agitation": 1.15, "stress": 1.05}
# "raised voice" is in two buckets and therefore twice in the softmax, as in the paper's code.
CLAP_LABELS = [p for phrases in CLAP_TAXONOMY.values() for p in phrases] + CLAP_NEUTRALS

_REASONS = {
    "aggressive shouting": "shouting", "angry yelling": "shouting", "frantic shouting": "shouting",
    "moaning from pain": "moaning_pain", "crying in pain": "crying_pain",
    "groaning in pain": "groaning_pain", "sobbing in despair": "sobbing_despair",
}


def clap_flags(scores: dict[str, float], threshold: float) -> tuple[list[str], dict[str, float]]:
    """Return (["flag,reason", ...] strongest first, score per flag)."""
    grouped, reason = {}, {}
    for flag, phrases in CLAP_TAXONOMY.items():
        best = max(phrases, key=lambda p: scores.get(p, 0.0))
        grouped[flag] = scores.get(best, 0.0) * CLAP_BOOST.get(flag, 1.0)
        reason[flag] = _REASONS.get(best, best.replace(" ", "_"))
    fired = sorted((f for f, s in grouped.items() if s >= threshold), key=lambda f: -grouped[f])
    return [f"{f},{reason[f]}" for f in fired], grouped


# ---------------------------------------------------------------- diarization

Segment = tuple[float, float, str]


def turn_stats(segments: list[Segment], w0: float, w1: float) -> dict[str, float]:
    """Overlap, interruptions and speaker switches inside [w0, w1)."""
    events, seen = [], set()
    for s0, s1, spk in segments:
        a, b = max(s0, w0), min(s1, w1)
        if b > a:
            seen.add(spk)
            events += [(a, 1, spk), (b, -1, spk)]
    events.sort(key=lambda e: (e[0], e[1]))  # an end sorts before a coincident start

    active: set[str] = set()
    peak = interruptions = switches = 0
    overlap = 0.0
    last_single, prev_t = None, None
    for t, kind, spk in events:
        if prev_t is not None and t > prev_t:
            if len(active) >= 2:
                overlap += t - prev_t
            if len(active) == 1:
                only = next(iter(active))
                if last_single is not None and only != last_single:
                    switches += 1
                last_single = only
            else:
                last_single = None
        if kind < 0:
            active.discard(spk)
        else:
            if active and spk not in active:
                interruptions += 1
            active.add(spk)
        peak = max(peak, len(active))
        prev_t = t
    return {"overlap_pct": overlap / max(1e-9, w1 - w0), "distinct_speakers": len(seen),
            "peak_concurrent": peak, "interruptions": interruptions, "switches": switches}


def turn_flags(stats: dict[str, float]) -> list[str]:
    """The 'lenient' preset, which the paper's batch file used."""
    rules = [("HIGH_OVERLAP", stats["overlap_pct"] >= 0.10),
             ("MANY_SPEAKERS", stats["peak_concurrent"] >= 2),
             ("INTERRUPTION", stats["interruptions"] >= 1),
             ("RAPID_TURNS", stats["switches"] >= 1)]
    return [name for name, hit in rules if hit]


# ---------------------------------------------------------------- pitch

def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float32)))) if x.size else 0.0


def robust_z(x: np.ndarray, history: np.ndarray) -> np.ndarray:
    """z-scores of x against the median/MAD of earlier voiced frames only."""
    if history.size < 8:
        return np.zeros_like(x, dtype=float)
    med = np.median(history)
    scale = 1.4826 * np.median(np.abs(history - med)) or np.std(history) or 1.0
    return (x - med) / scale


def pitch_flags(f0: np.ndarray, history: np.ndarray, level: float) -> list[str]:
    """f0 is NaN where unvoiced. history holds voiced F0 of previous bins."""
    voiced = f0[np.isfinite(f0)]
    flags = []
    if history.size < 8:
        z = 0.0
    else:
        z = float(np.median(robust_z(voiced, history))) if voiced.size else 0.0
    if z > 1.0:
        flags.append("HIGH_PITCH")
    elif z < -1.0:
        flags.append("LOW_PITCH")
    if voiced.size and np.std(voiced) > 80.0:
        flags.append("WIDE_PITCH_SWINGS")
    if level > 0.05:
        flags.append("LOUD")
    if voiced.size and voiced.size / f0.size >= 0.20:
        median = np.median(voiced)
        if median <= 165.0:
            flags.append("M")
        elif median >= 180.0:
            flags.append("F")
    return flags


# ---------------------------------------------------------------- speech text

_FILLERS = [["i", "dont", "know"],
            ["i", "dont", "know", "what", "im", "talking", "about"]]
_FILLER_VOCAB = {"i", "dont", "know", "what", "im", "talking", "about", "but"}


def normalize_word(word: str) -> str:
    s = unicodedata.normalize("NFKC", word.strip().lower())
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z?!]+", "", s)


def drop_fillers(words: list[dict]) -> list[dict]:
    """Remove Whisper's 'I don't know ...' noise hallucination and zero-length words."""
    norm = [normalize_word(w["word"]) for w in words]
    drop: set[int] = set()
    if norm and sum(n in _FILLER_VOCAB for n in norm) / len(norm) >= 0.7:
        drop.update(range(len(norm)))
    for pattern in _FILLERS:
        n = len(pattern)
        for i in range(len(norm) - n + 1):
            if norm[i:i + n] == pattern:
                drop.update(range(i, i + n))
    kept = []
    for i, w in enumerate(words):
        if not w["word"].strip():
            continue
        exclaimed = "!" in w["word"] or "?" in w["word"]
        if exclaimed or (i not in drop and w["end"] - w["start"] > 1e-6):
            kept.append(w)
    return kept
