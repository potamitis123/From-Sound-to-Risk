"""Speaking rate from syllable nuclei (de Jong & Wempe), made causal.

The batch version took its loudness threshold from the whole file. Here it
comes from the last 30 s of intensity heard so far.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..config import BIN_SEC, SAMPLE_RATE
from .base import BinAnalyzer

SILENCE_DB, MIN_DIP_DB = -25.0, 2.0
RAPID, SLOW, PAUSE_HEAVY = 4.0, 2.0, 0.5


def syllable_nuclei(times: np.ndarray, db: np.ndarray, voiced, threshold: float) -> list[float]:
    """Intensity peaks above threshold, separated by a dip, in voiced speech."""
    if db.size < 3:
        return []
    peaks = np.where((db[1:-1] > db[:-2]) & (db[1:-1] >= db[2:]))[0] + 1
    peaks = peaks[db[peaks] > threshold]
    nuclei = [p for p, q in zip(peaks, peaks[1:]) if db[p] - db[p:q + 1].min() > MIN_DIP_DB]
    return [float(times[p]) for p in nuclei if voiced(float(times[p]))]


class SpeakingRate(BinAnalyzer):
    name_ = "rate"
    context_samples = SAMPLE_RATE // 2

    def load(self):
        import parselmouth
        self.praat = parselmouth
        self.recent: deque = deque(maxlen=15)  # intensity tracks of the last 30 s

    def reset(self):
        super().reset()
        self.recent.clear()

    def process(self, k, context, pcm):
        if len(context) + len(pcm) < SAMPLE_RATE // 5:
            return {"flags": []}
        sound = self.praat.Sound(np.concatenate([context, pcm]).astype(np.float64), SAMPLE_RATE)
        intensity = sound.to_intensity(minimum_pitch=50.0, subtract_mean=True)
        times, db = intensity.xs() - len(context) / SAMPLE_RATE, intensity.values[0]
        inside = times >= 0
        if not np.any(np.isfinite(db[inside])):
            return {"flags": []}
        self.recent.append(db[inside])
        threshold = float(np.quantile(np.concatenate(self.recent), 0.99)) + SILENCE_DB
        pitch = sound.to_pitch_ac(time_step=0.01, pitch_floor=75.0, pitch_ceiling=450.0)
        offset = len(context) / SAMPLE_RATE
        nuclei = [t for t in syllable_nuclei(
            times, db, lambda t: (pitch.get_value_at_time(t + offset) or 0) > 0, threshold) if t >= 0]
        seconds = min(BIN_SEC, len(pcm) / SAMPLE_RATE)
        rate = len(nuclei) / seconds
        speaking = float(np.mean(db[inside] > threshold))
        flags = []
        if rate >= RAPID:
            flags.append("RAPID_RATE")
        if 0 < rate <= SLOW:
            flags.append("SLOW_RATE")
        if speaking < PAUSE_HEAVY:
            flags.append("HEAVY_PAUSING")
        return {"flags": flags, "syllables_per_sec": round(rate, 2), "phonation": round(speaking, 2)}
