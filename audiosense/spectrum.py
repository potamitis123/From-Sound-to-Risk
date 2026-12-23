"""Log-mel columns for the live spectrogram."""
from __future__ import annotations

import numpy as np

from .config import SAMPLE_RATE

N_FFT, HOP, BANDS = 1024, 800, 64  # one column per 50 ms
FLOOR_DB, RANGE_DB = -90.0, 80.0


def _mel_bank() -> np.ndarray:
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(50), mel(SAMPLE_RATE / 2), BANDS + 2) / 2595) - 1)
    freqs = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    bank = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return bank / np.maximum(bank.sum(axis=1, keepdims=True), 1e-9)


class Spectrogram:
    def __init__(self):
        self.bank, self.window = _mel_bank(), np.hanning(N_FFT)
        self.tail = np.zeros(N_FFT, np.float32)

    def push(self, pcm: np.ndarray) -> np.ndarray:
        """Returns uint8 columns of shape (n, BANDS), low frequencies first."""
        x = np.concatenate([self.tail, pcm])
        columns = []
        for end in range(N_FFT + HOP, len(x) + 1, HOP):
            power = np.abs(np.fft.rfft(x[end - N_FFT:end] * self.window) / (N_FFT / 4)) ** 2
            db = 10 * np.log10(self.bank @ power + 1e-10)
            columns.append(np.clip((db - FLOOR_DB) / RANGE_DB * 255, 0, 255).astype(np.uint8))
        self.tail = x[-N_FFT:]
        return np.array(columns, np.uint8).reshape(-1, BANDS)
