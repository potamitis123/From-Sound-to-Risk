"""Aligns analyzer results into 2 s bins and writes one timeline line per bin.

No I/O and no wall clock of its own: the hub passes the time in, so the same
code is used live and in tests.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import BIN_SEC

SPEECH = re.compile(r"\b(?:speech|monologue|conversation)\b", re.IGNORECASE)

OK, GATED, ERROR, OFF = "ok", "gated", "error", "off"
# Order in which flags are appended to speech, as in the paper's timelines.
FLAG_SOURCES = ["clap", "diarization", "rate", "pitch"]


@dataclass
class Bin:
    index: int
    status: dict[str, str] = field(default_factory=dict)
    data: dict[str, dict] = field(default_factory=dict)
    audio_until: float = 0.0
    closed: bool = False

    @property
    def t0(self) -> float:
        return self.index * BIN_SEC

    @property
    def t1(self) -> float:
        return self.t0 + BIN_SEC


class Fusion:
    def __init__(self, sources: list[str], rate_in_timeline: bool = False):
        self.sources = sources
        self.flag_sources = [s for s in FLAG_SOURCES if s != "rate" or rate_in_timeline]
        self.bins: dict[int, Bin] = {}
        self.committed: list[dict] = []
        self.by_bin: dict[int, list[int]] = {}  # which of them touch a bin, so that a long session does not get slower
        self.tentative: list[dict] = []
        self.asr_until = 0.0
        self.settled = 0.0  # no later correction can change the words before this time
        self.audio_end = float("inf")  # set once the stream is over
        self.down: set[str] = set()
        self.next_to_close = 0

    def bin(self, k: int) -> Bin:
        return self.bins.setdefault(k, Bin(k))

    # -- input
    def add(self, source: str, k: int, status: str, data: dict, audio_until: float) -> None:
        b = self.bin(k)
        b.status[source] = status
        b.data[source] = data
        b.audio_until = max(b.audio_until, audio_until)

    def add_asr(self, committed: list[dict], tentative: list[dict], until: float, failed: list[int] = ()) -> set[int]:
        """until: the text up to here is complete, apart from later corrections. New committed words plus the current hypothesis. Returns the bins whose words changed."""
        for k in failed:
            self.bin(k).status["asr"] = ERROR
        old = self.tentative
        for i, w in enumerate(committed, len(self.committed)):
            for k in range(int(w["start"] // BIN_SEC), int(max(w["start"], w["end"]) // BIN_SEC) + 1):
                self.by_bin.setdefault(k, []).append(i)
        self.committed += committed
        self.tentative = tentative
        self.asr_until = max(self.asr_until, until)
        changed = {(w["word"], round(w["start"], 1)) for w in committed + tentative} ^ \
                  {(w["word"], round(w["start"], 1)) for w in old}
        return {int(start // BIN_SEC) for _, start in changed}

    # -- closing bins
    def _missing(self, b: Bin) -> list[str]:
        waiting = [s for s in self.sources if s != "asr" and s not in b.status and s not in self.down]
        if "asr" in self.sources and "asr" not in self.down and self.asr_until < min(b.t1, self.audio_end) - 1e-6:
            waiting.append("asr")
        return waiting

    def close_ready(self, heard: float, last_bin: int | None = None) -> list[Bin]:
        """Close bins in order, each once every analyzer has answered or is down.

        heard is the audio sent so far, in seconds; last_bin is set once the stream is over.
        """
        closed = []
        while last_bin is None or self.next_to_close <= last_bin:
            b = self.bin(self.next_to_close)
            if (last_bin is None and heard < b.t1 - 1e-6) or self._missing(b):
                break
            for s in self.sources:
                if s in self.down and s not in b.status:
                    b.status[s] = OFF
                elif s == "asr":
                    b.status.setdefault("asr", OK)
            b.audio_until = max(b.audio_until, b.t1, self.asr_until)
            b.closed = True
            closed.append(b)
            self.next_to_close += 1
        return closed

    def words_settled(self, k: int) -> bool:
        return "asr" not in self.sources or "asr" in self.down or \
            self.settled >= min((k + 1) * BIN_SEC, self.audio_end) - 1e-6

    # -- output
    def final_words(self, first: int, last: int) -> list[dict]:
        """In the order in which they became final."""
        found = {i for k in range(first, last + 1) for i in self.by_bin.get(k, ())}
        return [w for i in sorted(found) if (w := self.committed[i])["end"] > first * BIN_SEC and w["start"] < (last + 1) * BIN_SEC]

    def speech_text(self, k: int) -> str:
        t0, t1 = k * BIN_SEC, (k + 1) * BIN_SEC
        out: list[str] = []
        for w in self.final_words(k, k) + self.tentative:
            text = w["word"].strip()
            if min(t1, w["end"]) > max(t0, w["start"]) and text and (not out or out[-1] != text):
                out.append(text)
        return " ".join(out)

    def running_text(self, first: int, last: int) -> str:
        """The speech of several bins, without the repeats at their borders."""
        t0, t1 = first * BIN_SEC, (last + 1) * BIN_SEC
        return " ".join(w["word"].strip() for w in self.final_words(first, last) + self.tentative if w["end"] > t0 and w["start"] < t1)

    def flags(self, k: int) -> str:
        data = self.bin(k).data
        names = [f for s in self.flag_sources for f in data.get(s, {}).get("flags", [])]
        return "".join(f"[{f}]" for f in dict.fromkeys(names))

    def cells(self, k: int) -> list[str]:
        """The three AST labels, with speech labels replaced by the words and flags."""
        b = self.bin(k)
        text, flags = self.speech_text(k), self.flags(k)
        labels = b.data.get("ast", {}).get("top3")
        if not labels:
            # Without tags the words are the only evidence left; say so in the line.
            labels = ["(sound tags unavailable)"] + (["Speech"] if text else [])
        cells: list[str] = []
        for label in labels:
            said = text or (f"{label} (words unavailable)" if self._words_missing(k) else label)
            cell = " ".join(x for x in (said, flags) if x) if SPEECH.search(label) else label
            cells.append("" if cell in cells else cell)
        return cells

    def line(self, k: int) -> str:
        t0, t1 = k * BIN_SEC, (k + 1) * BIN_SEC
        return f"{t0:.0f}-{t1:.0f}s: " + " | ".join(c for c in self.cells(k) if c)

    def _words_missing(self, k: int) -> bool:
        return self.bin(k).status.get("asr") in (ERROR, OFF)

    def gap(self, k: int) -> str:
        """Missing evidence without which a "no hazard" cannot be trusted."""
        labels = self.bin(k).data.get("ast", {}).get("top3")
        if not labels:
            return "Sound tags missing"
        if self._words_missing(k) and any(SPEECH.search(label) for label in labels):
            return "Speech was heard but its words are missing"
        return ""
