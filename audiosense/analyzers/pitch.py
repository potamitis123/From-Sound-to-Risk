"""F0, loudness and gender flags with torchcrepe, normalized by past bins only."""
from __future__ import annotations

from collections import deque

import numpy as np

from ..config import BIN_SAMPLES, SAMPLE_RATE
from ..flags import pitch_flags, rms
from .base import BinAnalyzer

HOP = SAMPLE_RATE // 100
HISTORY_FRAMES = 3000  # 30 s of voiced frames
MIN_PERIODICITY = 0.2


class PitchTracker(BinAnalyzer):
    name_ = "pitch"
    keeps = ("history",)

    def load(self):
        import torch
        import torchcrepe
        self.torch, self.crepe = torch, torchcrepe
        self.process(0, None, np.zeros(BIN_SAMPLES, np.float32))
        self.history: deque[float] = deque(maxlen=HISTORY_FRAMES)

    history: deque = deque(maxlen=0)

    def reset(self):
        super().reset()
        self.history.clear()

    def process(self, k, context, pcm):
        torch = self.torch
        pcm = np.pad(pcm, (0, BIN_SAMPLES - len(pcm))).astype(np.float32)
        with torch.inference_mode():
            f0, periodicity = self.crepe.predict(
                torch.tensor(pcm, device=self.device)[None], SAMPLE_RATE, HOP, fmin=50.0, fmax=550.0, model="tiny",
                device=self.device, batch_size=2048, return_periodicity=True, decoder=self.crepe.decode.viterbi)
        f0 = f0[0].cpu().numpy().astype(float)
        f0[periodicity[0].cpu().numpy() < MIN_PERIODICITY] = np.nan
        level = rms(pcm)
        flags = pitch_flags(f0, np.array(self.history), level)
        voiced = f0[np.isfinite(f0)]
        self.history.extend(voiced.tolist())  # after the flags: no look-ahead
        return {"flags": flags, "rms": round(level, 4),
                "median_hz": round(float(np.median(voiced)), 1) if voiced.size else None,
                "f0": [round(v, 1) if np.isfinite(v) else None for v in f0[:200:4]]}
