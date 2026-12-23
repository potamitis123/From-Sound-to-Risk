"""Online speaker turns with the pyannote models.

pyannote's diarization pipeline clusters the whole recording, which needs the
future. Here the segmentation model runs on the last 10 s only. Speakers are
consistent inside that window, which is all the turn flags need; voice
embeddings then link them to the speakers heard earlier in the session.
"""
from __future__ import annotations

import numpy as np

from ..config import BIN_SEC, SAMPLE_RATE
from ..flags import turn_flags, turn_stats
from .base import BinAnalyzer

WINDOW_SEC = 10.0
WINDOW = int(WINDOW_SEC * SAMPLE_RATE)
MIN_EMBED_SEC = 0.5  # clean speech needed to recognize a voice
MIN_NEW_SPEAKER_SEC = 1.0  # clean speech needed to register a new one
SAME_SPEAKER_DISTANCE = 0.70  # cosine distance, from the pyannote 3.1 pipeline
MAX_SPEAKERS = 12


class SpeakerMemory:
    """Running voice centroids of the session."""

    def __init__(self):
        self.centroids: list[np.ndarray] = []
        self.counts: list[int] = []

    def assign(self, voices: dict[int, tuple[np.ndarray, float]]) -> dict[int, str]:
        """Map local speaker -> session label. voices: {local: (embedding, clean seconds)}."""
        pairs = sorted((1 - float(v @ c / np.linalg.norm(c)), local, j)
                       for local, (v, _) in voices.items() for j, c in enumerate(self.centroids))
        result: dict[int, int] = {}
        for distance, local, j in pairs:
            if distance < SAME_SPEAKER_DISTANCE and local not in result and j not in result.values():
                result[local] = j
        for local, (v, seconds) in voices.items():
            if local in result:
                j = result[local]
                self.centroids[j] = self.centroids[j] + (v - self.centroids[j]) / min(20, self.counts[j] + 1)
                self.counts[j] += 1
            elif seconds >= MIN_NEW_SPEAKER_SEC and len(self.centroids) < MAX_SPEAKERS:
                self.centroids.append(v.copy())
                self.counts.append(1)
                result[local] = len(self.centroids) - 1
        return {local: f"S{j + 1}" for local, j in result.items()}


def active_runs(active: np.ndarray, frame_sec: float, offset: float) -> list[tuple[float, float]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], active.astype(int), [0]])))
    return [(offset + a * frame_sec, offset + b * frame_sec) for a, b in zip(edges[::2], edges[1::2])]


class SpeakerTurns(BinAnalyzer):
    name_ = "diarization"
    keeps = ("memory",)
    gated = True
    context_samples = WINDOW

    def load(self):
        import torch
        from pyannote.audio import Model
        from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
        from pyannote.audio.utils.powerset import Powerset
        self.torch = torch
        device = torch.device(self.device)
        self.segmentation = Model.from_pretrained("pyannote/segmentation-3.0").to(device).eval()
        self.powerset = Powerset(3, 2).to(device)
        self.embed = PretrainedSpeakerEmbedding("pyannote/wespeaker-voxceleb-resnet34-LM", device=device)
        self.memory = SpeakerMemory()
        self.process(0, np.zeros(0, np.float32), np.zeros(2 * SAMPLE_RATE, np.float32))

    def reset(self):
        super().reset()
        self.memory = SpeakerMemory()

    def process(self, k, context, pcm):
        torch = self.torch
        heard = np.concatenate([context, pcm])[-WINDOW:]
        x = torch.tensor(np.pad(heard, (WINDOW - len(heard), 0)), dtype=torch.float32, device=self.device)[None, None]
        with torch.inference_mode():
            active = self.powerset(self.segmentation(x))[0].cpu().numpy() > 0.5  # (frames, 3 local speakers)
        frame_sec = WINDOW_SEC / len(active)
        t1 = k * BIN_SEC + len(pcm) / SAMPLE_RATE
        window_t0 = t1 - WINDOW_SEC
        first = int(round((k * BIN_SEC - window_t0) / frame_sec))
        speaking = [i for i in range(active.shape[1]) if active[first:, i].any()]
        names = self._recognize(x, active, speaking, frame_sec)

        segments = [(a, b, names.get(i, f"?{i + 1}")) for i in speaking
                    for a, b in active_runs(active[first:, i], frame_sec, window_t0 + first * frame_sec)]
        stats = turn_stats(segments, k * BIN_SEC, t1)
        return {"flags": turn_flags(stats), "stats": {n: round(v, 3) for n, v in stats.items()},
                "segments": [[round(a, 2), round(b, 2), s] for a, b, s in sorted(segments)],
                "known_speakers": len(self.memory.centroids)}

    def _recognize(self, x, active, speaking, frame_sec) -> dict[int, str]:
        clean = active & (active.sum(axis=1, keepdims=True) == 1)  # ignore overlapped speech
        voices = {}
        for i in speaking:
            seconds = clean[:, i].sum() * frame_sec
            if seconds >= MIN_EMBED_SEC:
                mask = self.torch.tensor(clean[:, i], dtype=self.torch.float32)[None]
                v = self.embed(x, masks=mask)[0]
                if np.all(np.isfinite(v)):
                    voices[i] = (v / np.linalg.norm(v), seconds)
        return self.memory.assign(voices)
