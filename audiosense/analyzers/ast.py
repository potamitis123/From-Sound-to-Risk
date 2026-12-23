"""Streaming sound-event tagging with SAT (https://github.com/RicherMans/SAT)."""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import BIN_SAMPLES, PACKAGE, SAMPLE_RATE
from .base import BinAnalyzer


def import_sat(sat_dir: str):
    """SAT is a checkout, not a package: put it on sys.path only while importing."""
    if not (Path(sat_dir) / "models" / "audiotransformer.py").exists():
        raise FileNotFoundError(f"No SAT checkout at {sat_dir}. Clone it there or pass --sat-dir.")
    sys.path.insert(0, sat_dir)
    try:
        import models
    finally:
        sys.path.remove(sat_dir)
    return models


def refuse_download(url, dst, *args, **kwargs):
    raise FileNotFoundError(f"Model weights are not on this computer. Download {url} to {dst}")


class SoundTagger(BinAnalyzer):
    """One result per bin, and provisional results every half second while a bin is still filling up.

    SAT reads 2 s chunks and carries a cache of the chunks before. Provisional
    results come from the same model on chunks that end 0.5, 1 and 1.5 s into a
    bin; each of these offsets is a stream of its own with its own cache.
    """
    name_ = "ast"
    keeps = ("recent",)  # its cache of past chunks starts from silence again

    def load(self):
        import torch
        self.torch = torch
        self.recent = np.zeros(0, np.float32)
        self.labels = (PACKAGE / "data" / "audioset_labels.txt").read_text(encoding="utf-8").splitlines()
        build = getattr(import_sat(self.settings.sat_dir), self.settings.ast_model)
        torch.hub.download_url_to_file = refuse_download  # SAT would fetch missing weights by itself
        self.model = build(pretrained=True).to(self.device).eval()
        self.on_gap()
        self.process(0, None, np.zeros(2 * SAMPLE_RATE, np.float32))
        self.on_gap()

    def reset(self):
        super().reset()
        self.recent = np.zeros(0, np.float32)
        self.on_gap()

    def on_gap(self):
        # The transformer carries a cache of past chunks; start it from silence.
        n = int(self.model.cache_length / 100 * SAMPLE_RATE)
        with self.torch.inference_mode():
            _, silence = self.model(self.torch.zeros(1, n, device=self.device), return_cache=True)
        self.caches = defaultdict(lambda: silence)  # by offset into the bin

    def on_audio(self, pcm):
        super().on_audio(pcm)
        self.recent = np.concatenate([self.recent, pcm])[-BIN_SAMPLES:]
        offset = self.received % BIN_SAMPLES
        if offset and offset % int(self.settings.ast_step_sec * SAMPLE_RATE) == 0:
            self.guard(self._provisional, offset)
        elif not offset:
            self.on_drained()  # the bin is complete; do not wait for the rest of a backlog

    def _provisional(self, offset):
        start = time.perf_counter()
        chunk = np.concatenate([np.zeros(BIN_SAMPLES - len(self.recent), np.float32), self.recent])
        self.emit("partial", data=self.tag(chunk, offset), audio_until=self.received / SAMPLE_RATE,
                  proc_ms=(time.perf_counter() - start) * 1000)

    def process(self, k, context, pcm):
        return self.tag(pcm, 0)

    def tag(self, pcm, offset):
        torch = self.torch
        with torch.inference_mode():
            x = torch.tensor(pcm, device=self.device)[None]
            probs, self.caches[offset] = self.model(x, cache=self.caches[offset], return_cache=True)
            values, indices = probs[0].topk(8)
        tags = [[self.labels[i], round(v, 4)] for i, v in zip(indices.tolist(), values.tolist())]
        return {"top3": [t[0] for t in tags[:3]], "tags": tags}
