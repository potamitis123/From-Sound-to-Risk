"""Common streaming behaviour of all analyzers.

An analyzer runs in its own thread. It is fed 100 ms blocks and can only see
audio that has already arrived, so its results are causal by construction.
"""
from __future__ import annotations

import gc
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass

import numpy as np

from ..config import BIN_SAMPLES, MIN_TAIL_SEC, SAMPLE_RATE, Settings
from ..gpu import is_gpu_error

EOS = object()  # the stream is over
STOP = object()  # end the thread


@dataclass
class New:
    """The next stream begins. The loaded model stays, everything heard before is forgotten."""
    stream: int
    settings: Settings


class Analyzer(threading.Thread):
    name_ = ""
    runs_on = ""  # if neither CPU nor GPU
    keeps: tuple[str, ...] = ()  # what must survive when the model moves to the CPU in the middle of a stream

    def __init__(self, settings: Settings, emit):
        super().__init__(name=self.name_, daemon=True)
        self.settings = settings
        self.device = settings.devices.get(self.name_, "cpu")
        self.gpu_failed = False
        self._emit = emit
        self.inbox: queue.Queue = queue.Queue()
        self.load_finished = threading.Event()
        self.received = 0  # samples received so far
        self.stream = 0  # number of the present stream; sent along with every result
        self.wanted = 0  # a higher number than stream: stop working on the present one
        self.waiting = 0  # blocks that have arrived but are not processed yet

    # -- to implement
    def load(self) -> None:
        """Load the model and warm it up."""

    def reset(self) -> None:
        """Forget the last stream. Whatever a subclass remembers between blocks must be reset here."""
        self.received = 0

    def on_audio(self, pcm: np.ndarray) -> None:
        raise NotImplementedError

    def on_drained(self) -> None:
        """Called when all audio received so far has been taken from the inbox."""

    def on_end(self) -> None:
        """The stream is over."""

    # -- helpers
    def emit(self, kind: str, **fields) -> None:
        self._emit(kind=kind, source=self.name_, stream=self.stream, **fields)

    def status(self, state: str, detail: str = "") -> None:
        self.emit("status", state=state, detail=detail,
                  device=self.runs_on or ("CPU (failed on the GPU)" if self.gpu_failed else "GPU" if self.device == "cuda" else "CPU"))

    def _use_cpu(self) -> None:
        """Load the model again, now on the CPU."""
        self.device, self.gpu_failed, self.model = "cpu", True, None
        gc.collect()
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()
        self.load()

    def rescue(self, error: Exception) -> bool:
        """True if the GPU failed and the model now runs on the CPU, so that the last step can be tried again."""
        if self.device != "cuda" or not is_gpu_error(error):
            return False
        traceback.print_exception(error)
        kept = {name: getattr(self, name) for name in ("received", *self.keeps)}
        self._use_cpu()
        for name, value in kept.items():
            setattr(self, name, value)
        self.status("ready", f"moved to the CPU: {type(error).__name__}: {error}")
        return True

    def run(self) -> None:
        try:
            start = time.perf_counter()
            self.status("loading")
            why = ""
            try:
                self.load()
            except Exception as e:
                if self.device != "cuda" or isinstance(e, FileNotFoundError):
                    raise
                traceback.print_exc()
                why = f", because the GPU failed: {type(e).__name__}: {e}"
            if why:
                self._use_cpu()
            self.status("ready", f"loaded in {time.perf_counter() - start:.1f} s on {self.device}{why}")
        except Exception as e:
            traceback.print_exc()
            self.status("failed", f"{type(e).__name__}: {e}")
            return
        finally:
            self.load_finished.set()
        active = True
        while True:
            items = [self.inbox.get()]
            while True:
                try:
                    items.append(self.inbox.get_nowait())
                except queue.Empty:
                    break
            for i, item in enumerate(items):
                self.waiting = len(items) - i - 1 + self.inbox.qsize()
                if item is STOP:
                    return
                if isinstance(item, New):
                    self.settings, self.stream = item.settings, item.stream
                    active = True
                    self.guard(self.reset)
                elif not active or self.stream < self.wanted:
                    pass  # left over from a stream that was stopped
                elif item is EOS:
                    active = False
                    self.guard(self.on_end)
                    self.status("done")
                else:
                    self.received += len(item)
                    self.guard(self.on_audio, item)
            if active and self.stream >= self.wanted:
                self.guard(self.on_drained)

    def guard(self, fn, *args) -> bool:
        """Report an analyzer error without killing the stream."""
        try:
            fn(*args)
            return True
        except Exception as e:
            traceback.print_exc()
            self.status("error", f"{type(e).__name__}: {e}")
            return False


class BinAnalyzer(Analyzer):
    """Produces one result per 2 s bin, as soon as the bin's audio is complete.

    A slow analyzer lags; it never skips a bin.
    """

    context_samples = 0  # audio before the bin that process() also wants
    gated = False  # honours Settings.gate_on_speech

    def __init__(self, settings: Settings, emit):
        super().__init__(settings, emit)
        self.buffer = np.zeros(0, np.float32)
        self.buffer_start = 0
        self.next_bin = 0
        self.speech_bins: dict[tuple[int, int], bool] = {}  # by stream and bin
        self.gate_news = threading.Condition()

    def reset(self):
        super().reset()
        self.buffer, self.buffer_start, self.next_bin = np.zeros(0, np.float32), 0, 0

    def process(self, k: int, context: np.ndarray, pcm: np.ndarray) -> dict:
        """context is the audio just before the bin, pcm the bin itself."""
        raise NotImplementedError

    def on_gap(self) -> None:
        """A bin was not analyzed; reset any state that assumes continuity."""

    def on_audio(self, pcm):
        self.buffer = np.concatenate([self.buffer, pcm])

    def set_speech(self, stream: int, k: int, speech: bool) -> None:
        with self.gate_news:
            self.speech_bins[stream, k] = speech
            self.gate_news.notify()

    def _closed_gate(self, k: int) -> bool:
        if not (self.gated and self.settings.gate_on_speech):
            return False
        with self.gate_news:
            self.gate_news.wait_for(lambda: (self.stream, k) in self.speech_bins or self.wanted > self.stream, timeout=60.0)
            return not self.speech_bins.pop((self.stream, k), True)  # no answer in time: analyze anyway

    def on_drained(self):
        while (self.next_bin + 1) * BIN_SAMPLES <= self.received:
            self._run_bin((self.next_bin + 1) * BIN_SAMPLES)

    def on_end(self):
        self.on_drained()
        tail = self.received - self.next_bin * BIN_SAMPLES
        if tail / SAMPLE_RATE >= MIN_TAIL_SEC:
            self._run_bin(self.received)

    def _no_result(self, reason: str, status: str) -> None:
        self.emit("result", bin=self.next_bin, status=status, detail=reason, data={},
                  audio_until=self.received / SAMPLE_RATE, proc_ms=0.0)
        self._advance()
        self.on_gap()

    def _advance(self) -> None:
        self.next_bin += 1
        keep_from = max(self.buffer_start, self.next_bin * BIN_SAMPLES - self.context_samples)
        self.buffer = self.buffer[keep_from - self.buffer_start:]
        self.buffer_start = keep_from

    def _run_bin(self, end: int) -> None:
        k = self.next_bin
        if self._closed_gate(k):
            return self._no_result("no speech", "gated")
        a = k * BIN_SAMPLES - self.buffer_start
        context, pcm = self.buffer[max(0, a - self.context_samples):a], self.buffer[a:end - self.buffer_start]
        start = time.perf_counter()
        try:
            try:
                data = self.process(k, context, pcm)
            except Exception as e:
                if not self.rescue(e):
                    raise
                data = self.process(k, context, pcm)
        except Exception as e:
            traceback.print_exc()
            return self._no_result(f"{type(e).__name__}: {e}", "error")
        self.emit("result", bin=k, status="ok", data=data, audio_until=end / SAMPLE_RATE,
                  proc_ms=(time.perf_counter() - start) * 1000)
        self._advance()
