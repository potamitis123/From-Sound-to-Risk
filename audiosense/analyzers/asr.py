"""Incremental speech recognition with faster-whisper.

Whisper is not a streaming model. It becomes one by re-decoding a short buffer
of recent audio every second: a word is final once two consecutive decodes
agree on it (local agreement); the rest is shown as tentative.

With language "auto", each decode also says which languages it may be. These votes
are added up until one language is clear. Until then every word stays tentative;
then the audio so far is decoded once more in that language.
"""
from __future__ import annotations

import os
import sys
import time
import traceback

import numpy as np

from ..config import BLOCK_SAMPLES, SAMPLE_RATE
from ..flags import drop_fillers, normalize_word
from .base import Analyzer

TRIM_SEC = 6.0  # shorten the buffer to the last final word beyond this length
MAX_SEC = 12.0  # beyond this, tentative words are made final to keep decoding fast
KEEP_SILENCE_SEC = 1.0
RESTART_SEC = 0.3  # a new word may start this much before the end of the last final one
WINDOW_SEC = 15  # encoder window; Whisper's 30 s would be mostly padding
MERGE_SEC = 15.0  # only this far behind (a live microphone) are several steps decoded at once

KEEP_SEC = 60.0  # with "auto": decide after this much audio, counted from the first word, even if it is not clear
REDO_OPEN_SEC = 2.0  # the last words of a repeat stay tentative


class LanguageVotes:
    """Probabilities of all decodes that gave words, each weighted by its seconds of speech.

    Consecutive decodes share most of their audio, so these are not independent seconds.
    """
    NEEDED, SHARE, LEAD = 12.0, 0.5, 2.0  # weight, share of the best language, its lead over the next

    def __init__(self, sums: dict[str, float] | None = None, weight: float = 0.0):
        self.sums, self.weight = sums or {}, weight

    def plus(self, probs: dict[str, float], weight: float) -> "LanguageVotes":
        return LanguageVotes({c: self.sums.get(c, 0.0) + weight * probs.get(c, 0.0) for c in {*self.sums, *probs}}, self.weight + weight)

    @property
    def best(self) -> str | None:
        return max(self.sums, key=self.sums.get, default=None)

    @property
    def clear(self) -> bool:
        first, second = (sorted(self.sums.values(), reverse=True) + [0.0, 0.0])[:2]
        return self.weight >= self.NEEDED and first >= self.SHARE * self.weight and first >= self.LEAD * second


def add_cuda_dlls() -> None:
    """ctranslate2 finds cuBLAS/cuDNN from pip packages only if they are on the DLL path."""
    for lib in ("cublas", "cudnn"):
        path = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", lib, "bin")
        if os.path.isdir(path):
            os.add_dll_directory(path)
            os.environ["PATH"] = path + os.pathsep + os.environ["PATH"]


class LocalAgreement:
    """Turns successive hypotheses for overlapping audio into final and tentative words."""

    def __init__(self):
        self.final_until = 0.0
        self.last_final: list[str] = []
        self.tentative: list[dict] = []

    def update(self, words: list[dict]) -> list[dict]:
        """words: the new hypothesis with absolute times. Returns newly final words."""
        words = [w for w in words if w["end"] > self.final_until + 0.05 and w["start"] > self.final_until - RESTART_SEC]
        words = self._drop_repeated(words)
        n = 0
        for old, new in zip(self.tentative, words):
            if (normalize_word(old["word"]) or old["word"]) != (normalize_word(new["word"]) or new["word"]):
                break
            n += 1
        return self._finalize(words, n)

    def _drop_repeated(self, words):
        """Decoding can restart on a word that is already final."""
        for n in range(min(5, len(words), len(self.last_final)), 0, -1):
            if [normalize_word(w["word"]) for w in words[:n]] == self.last_final[-n:] \
                    and words[0]["start"] < self.final_until + 0.05:
                return words[n:]
        return words

    def _finalize(self, words, n):
        final, self.tentative = words[:n], words[n:]
        if final:
            self.final_until = final[-1]["end"]
            self.last_final = (self.last_final + [normalize_word(w["word"]) for w in final])[-5:]
        return final

    def flush(self, before: float = float("inf")) -> list[dict]:
        """Accept tentative words that end before the given time."""
        n = 0
        while n < len(self.tentative) and self.tentative[n]["end"] <= before:
            n += 1
        return self._finalize(self.tentative, n)


class SpeechRecognizer(Analyzer):
    name_ = "asr"
    keeps = ("buffer", "start_sample", "decoded_until", "settled", "agreement", "language", "sure", "votes", "used", "deciding",
             "early", "kept", "kept_start")

    def load(self):
        add_cuda_dlls()
        from faster_whisper import WhisperModel
        compute = self.settings.asr_compute if self.device == "cuda" else "int8"
        self.model = WhisperModel(self.settings.asr_model, device=self.device, compute_type=compute,
                                  cpu_threads=4, local_files_only=True)
        list(self.model.transcribe(np.random.default_rng(0).normal(0, 0.05, SAMPLE_RATE).astype(np.float32),
                                   language="en", beam_size=1)[0])
        self.reset()

    def reset(self):
        super().reset()
        self.language = None if self.settings.asr_language == "auto" else self.settings.asr_language
        self.sure = self.language is not None
        self.votes, self.used = LanguageVotes(), set()  # languages in which words were decoded
        self.deciding = not self.sure  # every word is tentative and all audio since the first one is kept
        self.early: list[dict] = []  # words that would be final if the language were
        self.kept, self.kept_start = np.zeros(0, np.float32), 0
        self.agreement = LocalAgreement()
        self.buffer, self.start_sample, self.decoded_until = np.zeros(0, np.float32), 0, 0
        self.settled = 0.0  # no later decode can change the words before this time

    def on_audio(self, pcm):
        self.buffer = np.concatenate([self.buffer, pcm])
        if self.deciding:
            self.kept = np.concatenate([self.kept, pcm])
        # Steps sit on a fixed grid of audio time, so the text does not depend on how fast
        # the computer is, and one step always ends exactly with each bin.
        step = int(self.settings.asr_step_sec * SAMPLE_RATE)
        far_behind = self.waiting * BLOCK_SAMPLES > MERGE_SEC * SAMPLE_RATE
        if self.received // step > self.decoded_until // step and not far_behind:
            self._decode()

    def on_end(self):
        if self.received > self.decoded_until:
            self._decode(last=True)
        else:
            start = time.perf_counter()
            final = self.agreement.flush()
            if self.deciding:
                final = self._decide(final, last=True)
            self.settled = self.received / SAMPLE_RATE
            self._report(final, (time.perf_counter() - start) * 1000)

    def _decode(self, last: bool = False):
        start = time.perf_counter()
        t0 = self.start_sample / SAMPLE_RATE
        words = []
        try:
            if len(self.buffer) > SAMPLE_RATE // 5:
                try:
                    words = self._transcribe(self.buffer, t0)
                except Exception as e:
                    if not self.rescue(e):
                        raise
                    words = self._transcribe(self.buffer, t0)
        except Exception as e:  # report it and go on; the bins must not wait for this step
            traceback.print_exc()
            self.status("error", f"{type(e).__name__}: {e}")
        self.decoded_until = self.received
        final = self.agreement.update(words)
        now = self.received / SAMPLE_RATE
        if last:
            final = final + self.agreement.flush()
        elif now - t0 > MAX_SEC:
            final = final + self.agreement.flush(before=now - KEEP_SILENCE_SEC)
        self._trim(now)
        if self.deciding:
            final = self._decide(final, last)
        if last:
            self.settled = now
        self._report(final, (time.perf_counter() - start) * 1000)

    def _decide(self, final: list[dict], last: bool) -> list[dict]:
        """Hold the words back until the language is clear, or until it has to do. Then return them in that language."""
        now = self.received / SAMPLE_RATE
        self.early += final
        if not self.early and not self.agreement.tentative:  # nothing to repeat yet
            self.kept, self.kept_start = self.kept[max(0, self.start_sample - self.kept_start):], max(self.kept_start, self.start_sample)
            if not last:
                return []
        if not (last or self.votes.clear or now - self.kept_start / SAMPLE_RATE > KEEP_SEC):
            return []
        self.language, self.sure, self.deciding = self.votes.best, self.votes.clear, False
        final = self.early
        if self.used - {self.language}:
            try:
                final = self._repeat(now, last)
            except Exception as e:  # keep the words there are
                traceback.print_exc()
                self.status("error", f"{type(e).__name__}: {e}")
        self.early, self.kept = [], np.zeros(0, np.float32)
        return final

    def _repeat(self, now: float, last: bool) -> list[dict]:
        t0 = self.kept_start / SAMPLE_RATE
        words = self._transcribe(self.kept, t0, self.language)
        self.agreement = LocalAgreement()
        self.agreement.tentative = words
        final = self.agreement.flush(float("inf") if last else now - REDO_OPEN_SEC)
        rest = self.agreement.tentative
        start = max(t0, self.agreement.final_until, (rest[0]["start"] if rest else now) - KEEP_SILENCE_SEC)
        drop = int((start - t0) * SAMPLE_RATE)
        self.buffer, self.start_sample = self.kept[drop:], self.kept_start + drop
        return final

    def _transcribe(self, pcm: np.ndarray, t0: float, language: str | None = None) -> list[dict]:
        """Without a language: in the one in use, voting on it as long as it is not sure."""
        def decode(language):  # the text itself is only decoded when the segments are read
            return self.model.transcribe(
                pcm, language=language, beam_size=self.settings.asr_beam, temperature=0.0,
                word_timestamps=True, chunk_length=WINDOW_SEC, vad_filter=True, condition_on_previous_text=False,
                no_speech_threshold=0.92, log_prob_threshold=-0.8)
        votes = None
        try:
            if language or self.sure:
                segments, info = decode(language or self.language)
            else:
                segments, info = decode(None)
                votes = self.votes.plus(dict(info.all_language_probs), info.duration_after_vad)
                language = votes.best if self.deciding else self.language or votes.best
                if language != info.language:
                    segments, _ = decode(language)
            segments = list(segments)
        except ValueError:  # language detection on audio without speech
            return []
        words = []
        for s in segments:
            words += drop_fillers([{"word": w.word, "start": round(t0 + w.start, 2), "end": round(t0 + w.end, 2),
                                    "p": round(w.probability, 2)} for w in s.words or []])
        if votes and words:  # Whisper names a language for any noise; without words it is no evidence
            self.votes = votes
            self.used.add(language)
            if not self.deciding and votes.clear:  # it had to start with an unclear one; from here on it is known
                self.language, self.sure = votes.best, True
        return words

    def _trim(self, now: float):
        t0 = self.start_sample / SAMPLE_RATE
        if self.agreement.tentative:
            cut = self.agreement.final_until if now - t0 > TRIM_SEC else t0
        else:  # nothing pending: drop what is final or silent
            cut = max(self.agreement.final_until, now - KEEP_SILENCE_SEC) if now - t0 > 4.0 else t0
        drop = int(max(0.0, min(cut, now) - t0) * SAMPLE_RATE)
        self.buffer, self.start_sample = self.buffer[drop:], self.start_sample + drop

    def _report(self, final: list[dict], proc_ms: float):
        until = (self.kept_start,) if self.deciding else (self.start_sample, (self.agreement.final_until - RESTART_SEC) * SAMPLE_RATE)
        self.settled = max(self.settled, *(u / SAMPLE_RATE for u in until))
        self.emit("asr", final=final, tentative=self.early + self.agreement.tentative, language=self.language or self.votes.best,
                  language_sure=self.sure, settled=self.settled,
                  audio_until=self.received / SAMPLE_RATE, proc_ms=proc_ms)
