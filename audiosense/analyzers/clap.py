"""Zero-shot emotion cues with CLAP."""
from __future__ import annotations

import numpy as np

from ..config import SAMPLE_RATE
from ..flags import CLAP_LABELS, CLAP_NEUTRALS, CLAP_TEMPLATE, clap_flags, rms
from .base import BinAnalyzer

CLAP_RATE = 48_000


class EmotionTagger(BinAnalyzer):
    name_ = "clap"
    gated = True
    context_samples = SAMPLE_RATE // 10  # left context for a clean resampling edge

    def load(self):
        import soxr
        import torch
        from transformers import ClapModel, ClapProcessor
        self.torch, self.soxr = torch, soxr
        name = self.settings.clap_model
        processor = ClapProcessor.from_pretrained(name, local_files_only=True)
        model = ClapModel.from_pretrained(name, local_files_only=True).eval()
        self.features = processor.feature_extractor
        with torch.inference_mode():
            # The prompts never change, so their embeddings are computed once.
            text = processor.tokenizer([CLAP_TEMPLATE.format(p) for p in CLAP_LABELS],
                                       return_tensors="pt", padding=True)
            emb = model.get_text_features(**text)
            self.text = (emb / emb.norm(dim=-1, keepdim=True)).to(self.device)
            self.scale = model.logit_scale_a.exp().to(self.device)
        del model.text_model, model.text_projection
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = model.to(self.device, self.dtype)
        self.process(0, np.zeros(0, np.float32), np.random.default_rng(0).normal(0, 0.1, 2 * SAMPLE_RATE))

    def scores(self, wav48: np.ndarray) -> dict[str, float]:
        torch = self.torch
        x = self.features([wav48], sampling_rate=CLAP_RATE, return_tensors="pt")
        with torch.inference_mode():
            emb = self.model.get_audio_features(
                input_features=x["input_features"].to(self.device, self.dtype),
                is_longer=x["is_longer"].to(self.device)).float()
            emb = emb / emb.norm(dim=-1, keepdim=True)
            probs = (self.scale * emb @ self.text.T)[0].softmax(0).tolist()
        return dict(zip(CLAP_LABELS, probs))

    def process(self, k, context, pcm):
        if 20 * np.log10(max(1e-9, rms(pcm))) < self.settings.clap_energy_gate_db:
            return {"flags": [], "scores": {}, "neutral": 0.0, "note": "low energy"}
        up = self.soxr.resample(np.concatenate([context, pcm]).astype(np.float32), SAMPLE_RATE, CLAP_RATE, "HQ")
        scores = self.scores(up[len(context) * CLAP_RATE // SAMPLE_RATE:])
        flags, grouped = clap_flags(scores, self.settings.clap_threshold)
        return {"flags": flags, "scores": {f: round(s, 3) for f, s in grouped.items()},
                "neutral": round(max(scores[n] for n in CLAP_NEUTRALS), 3)}
