"""Live transcription by OpenAI (gpt-live-transcribe) in place of the local Whisper.

Audio is sent as it arrives and partial text comes back while it is still
being spoken. The app must close a stretch of audio ("turn") itself to get its
final text; it does so every TURN_SEC, never waiting for a pause. A turn whose
text does not arrive is reported as failed, not as silence.

The service gives no word times. Words are spread over the louder part of their
turn, so their times are approximate.
"""
from __future__ import annotations

import base64
import json
import threading
import time

import numpy as np

from ..config import BIN_SEC, OPENAI_ASR_MODEL, SAMPLE_RATE
from ..flags import drop_fillers
from ..openai_api import api_key, base_url, redact
from .base import Analyzer

RATE = 24000
TURN_SEC = 4.0  # two bins: shorter turns cut more words in half
ANSWER_TIMEOUT_SEC = 30.0
GIVE_UP_AFTER = 3  # connection attempts in a row
MIN_TURN_SEC = 0.2  # the service refuses shorter turns
FRAME = SAMPLE_RATE // 20
EVENT = "conversation.item.input_audio_transcription."


def place_words(text: str, pcm: np.ndarray, t0: float) -> list[dict]:
    """Spreads the words over the louder frames, each in proportion to its length."""
    words = text.split()
    n = len(pcm) // FRAME
    if not words or not n:
        return []
    level = np.sqrt((pcm[: n * FRAME].reshape(n, FRAME) ** 2).mean(axis=1))
    loud = np.flatnonzero(level >= 0.25 * level.max())
    edges = np.append(loud, loud[-1] + 1) * FRAME / SAMPLE_RATE
    share = np.cumsum([0] + [len(w) + 1 for w in words]) / sum(len(w) + 1 for w in words)
    times = np.interp(share * (len(edges) - 1), np.arange(len(edges)), edges) + t0
    return drop_fillers([{"word": w, "start": round(float(a), 2), "end": round(float(b), 2), "approx": True}
                         for w, a, b in zip(words, times, times[1:])])


class Turn:
    def __init__(self, start: int):
        self.start, self.pcm = start, np.zeros(0, np.float32)
        self.partial, self.text, self.error = "", None, ""
        self.item, self.committed_at = None, None

    @property
    def end(self) -> int:
        return self.start + len(self.pcm)


class OpenAITranscriber(Analyzer):
    name_ = "asr"
    runs_on = "OpenAI"

    def load(self):
        self.lock = threading.RLock()
        self.news = threading.Condition(self.lock)
        self.turns: list[Turn] = [Turn(0)]  # not reported yet, oldest first; the last one is being filled
        self.ws, self.failures, self.done_until = None, 0, 0
        self._connect()

    def reset(self):
        with self.lock:
            unused = self.ws if not self.received else None  # the connection made while loading
            old = None if unused else self.ws
            super().reset()
            self.ws, self.turns, self.failures, self.done_until = unused, [Turn(0)], 0, 0
        if old is not None:
            old.close()
        if self.ws is None:
            self._connect()

    # ------------------------------------------------------------ connection
    def _connect(self):
        import soxr
        from websockets.sync.client import connect
        if not api_key():
            raise RuntimeError("OPENAI_API_KEY is not set")
        url = base_url().replace("http", "ws", 1) + "/realtime?intent=transcription"
        ws = connect(url, additional_headers={"Authorization": f"Bearer {api_key()}"}, open_timeout=10,
                     close_timeout=2, max_size=None)
        transcription = {"model": OPENAI_ASR_MODEL, "delay": "medium"}
        if self.settings.asr_language != "auto":
            transcription["languages"] = [self.settings.asr_language]
        try:
            ws.send(json.dumps({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": RATE}, "transcription": transcription,
                "turn_detection": None}}}}))
            while (event := json.loads(ws.recv(timeout=10)))["type"] != "session.updated":
                if event["type"] == "error":
                    raise RuntimeError(event["error"].get("message", "refused"))
        except BaseException:
            ws.close()
            raise
        self.resampler = soxr.ResampleStream(SAMPLE_RATE, RATE, 1, dtype="float32")
        self.ws = ws
        threading.Thread(target=self._receive, args=(ws,), daemon=True).start()

    def _lost(self, ws, reason: str):
        """Everything without its final text is lost; a new connection starts with the next turn."""
        with self.lock:
            if ws is not self.ws:
                return
            self.ws = None
            for turn in self.turns:
                if turn.text is None:
                    turn.error = turn.error or reason
            self.status("error", reason)
            self._report()
        ws.close()

    def _receive(self, ws):
        try:
            while ws is self.ws:
                try:
                    message = ws.recv(timeout=1)
                except TimeoutError:
                    with self.lock:
                        late = [t for t in self.turns if t.committed_at and t.text is None and not t.error
                                and time.monotonic() - t.committed_at > ANSWER_TIMEOUT_SEC]
                    if late:
                        return self._lost(ws, "OpenAI did not answer in time")
                    continue
                with self.lock:
                    if ws is self.ws:  # not one of a stream before
                        self._on_event(json.loads(message))
        except Exception as e:
            self._lost(ws, redact(f"{type(e).__name__}: {e}"))

    def _turn(self, item: str) -> Turn | None:
        """The turn an item belongs to. Items are created in the order of the turns."""
        for t in self.turns:
            if t.item == item:
                return t
        for t in self.turns:
            if t.item is None and not t.error:
                t.item = item
                return t
        return None

    def _on_event(self, event: dict):
        kind = event["type"]
        if kind == "error":
            raise RuntimeError(event["error"].get("message", "unknown error"))
        if kind == "input_audio_buffer.committed":
            self._turn(event["item_id"])
        elif kind.startswith(EVENT):
            turn = self._turn(event["item_id"])
            if turn is None:
                return
            if kind == EVENT + "delta":
                turn.partial += event["delta"]
            elif kind == EVENT + "completed":
                turn.text = event["transcript"]
            elif kind == EVENT + "failed":
                turn.error = redact((event.get("error") or {}).get("message") or "transcription failed")
                self.status("error", turn.error)
            self._report()

    # ------------------------------------------------------------ audio
    def on_audio(self, pcm):
        with self.lock:
            turn, self_ws = self.turns[-1], self.ws
            if not len(turn.pcm) and self_ws is None:
                self_ws = self._reconnect(turn)
            turn.pcm = np.concatenate([turn.pcm, pcm])
        self._send(self_ws, turn, pcm)
        if len(turn.pcm) >= TURN_SEC * SAMPLE_RATE:
            self._commit()

    def _reconnect(self, turn: Turn):
        if self.failures < GIVE_UP_AFTER:
            try:
                self._connect()
                self.failures = 0
                self.status("ready", "connected again")
            except Exception as e:
                self.failures += 1
                turn.error = redact(f"{type(e).__name__}: {e}")
                self.status("error", turn.error)
        else:
            turn.error = "gave up connecting to OpenAI"
        return self.ws

    def _send(self, ws, turn: Turn, pcm, last=False):
        if ws is None or turn.error:
            return
        audio = np.clip(self.resampler.resample_chunk(pcm, last=last), -1, 1)
        if len(audio):
            self._transmit(ws, {"type": "input_audio_buffer.append",
                                "audio": base64.b64encode((audio * 32767).astype("<i2").tobytes()).decode()})

    def _transmit(self, ws, event: dict):
        try:
            ws.send(json.dumps(event))
        except Exception as e:
            self._lost(ws, redact(f"{type(e).__name__}: {e}"))

    def _commit(self):
        with self.lock:
            turn, ws = self.turns[-1], self.ws
            turn.committed_at = time.monotonic()
            self.turns.append(Turn(turn.end))
        if ws is not None and not turn.error:
            self._transmit(ws, {"type": "input_audio_buffer.commit"})
        with self.lock:
            if turn.error:
                self._report()

    def on_end(self):
        turn = self.turns[-1]
        if len(turn.pcm) >= MIN_TURN_SEC * SAMPLE_RATE:
            self._send(self.ws, turn, np.zeros(0, np.float32), last=True)
            self._commit()
        with self.news:
            self.news.wait_for(lambda: len(self.turns) == 1 or self.turns[0].start >= turn.end,
                               timeout=ANSWER_TIMEOUT_SEC + 5)
            self.done_until = self.received
            self._report()
        if self.ws is not None:
            ws, self.ws = self.ws, None
            ws.close()

    # ------------------------------------------------------------ results
    def _report(self):
        """Called with the lock held. Final texts go out in the order of the audio."""
        final, failed = [], []
        while self.turns and self.turns[0].committed_at and (self.turns[0].text is not None or self.turns[0].error):
            turn = self.turns.pop(0)
            if turn.text is not None:
                final += place_words(turn.text, turn.pcm, turn.start / SAMPLE_RATE)
            else:
                last = max(turn.start, turn.end - 1)
                failed += range(int(turn.start / SAMPLE_RATE // BIN_SEC), int(last / SAMPLE_RATE // BIN_SEC) + 1)
            self.done_until = max(self.done_until, turn.end)
        tentative = [w for t in self.turns if not t.error for w in place_words(t.partial, t.pcm, t.start / SAMPLE_RATE)]
        language = None if self.settings.asr_language == "auto" else self.settings.asr_language
        self.emit("asr", final=final, tentative=tentative, language=language, failed_bins=failed,
                  done_until=self.done_until / SAMPLE_RATE, settled=self.done_until / SAMPLE_RATE,
                  audio_until=self.received / SAMPLE_RATE, proc_ms=0.0)
        self.news.notify_all()
