"""One monitoring session: the shared audio clock, fusion, verdicts and the state the dashboard shows."""
from __future__ import annotations

import bisect
import dataclasses
import json
import shutil
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .choices import apply_choices, check, llm_id, list_choices, set_llm
from .config import BIN_SEC, MIN_TAIL_SEC, SAMPLE_RATE, Settings
from .fusion import Fusion
from .results import write_results
from .spectrum import Spectrogram
from .verdict import LLM, YES, Verdict, live_alarm, plain, session_state

SPEECH_LABELS = ("speech", "monologue", "conversation")
RAW_HISTORY_SEC = 60


class AudioClock:
    """Maps audio time to the wall time at which that audio became available."""

    def __init__(self):
        self.ends: list[float] = [0.0]
        self.walls: list[float] = [time.perf_counter()]

    def advance(self, samples: int) -> None:
        self.ends.append(samples / SAMPLE_RATE)
        self.walls.append(time.perf_counter())

    def shift(self, seconds: float) -> None:
        self.walls = [w + seconds for w in self.walls]

    @property
    def now(self) -> float:
        return self.ends[-1]

    def wall_at(self, t: float) -> float | None:
        i = bisect.bisect_left(self.ends, t - 1e-6)
        return self.walls[i] if i < len(self.ends) else None


class Delays:
    """Quantiles of all values so far, kept in order so that a long session does not get slower."""

    def __init__(self):
        self.ordered: list[float] = []
        self.last = 0.0

    def add(self, v: float) -> None:
        bisect.insort(self.ordered, v)
        self.last = v

    def quantile(self, q: float) -> float:
        i, part = divmod(q * (len(self.ordered) - 1), 1)
        a, b = self.ordered[int(i)], self.ordered[min(int(i) + 1, len(self.ordered) - 1)]
        return a + (b - a) * part

    def summary(self) -> dict | None:
        return {"p50": round(self.quantile(0.5), 3), "p95": round(self.quantile(0.95), 3),
                "max": round(self.ordered[-1], 3), "last": round(self.last, 3)} if self.ordered else None


class Session:
    """Thread safe. publish(message) receives dicts for the dashboard and bytes for audio."""

    def __init__(self, settings: Settings, name: str, run_dir: Path, bus, publish, llm: LLM | None = None):
        self.settings, self.name, self.run_dir, self.bus = settings, name, run_dir, bus
        self._publish, self.llm = publish, llm
        self.lock = threading.RLock()
        self.clock = AudioClock()
        self.spectrogram = Spectrogram()
        self.fusion = Fusion(settings.enabled_sources(), settings.rate_in_timeline)
        self.sources = {s: {"state": "waiting", "detail": ""} for s in settings.enabled_sources()}
        self.phase = "setup"
        self.choices = list_choices(settings)
        self.next_judged = 0  # first bin the current verdict model has not been asked about
        self.samples = 0
        self.last_bin: int | None = None
        self.rows: dict[int, dict] = {}
        self.verdicts: dict[int, dict] = {}
        self.changes: list[tuple[float, int, dict]] = []  # (audio time from which it counts, bin, verdict)
        self.judged_lines: dict[int, str] = {}  # what was judged, for bins whose words can still change
        self.answers = 0
        self.raw_audio: deque[bytes] = deque(maxlen=RAW_HISTORY_SEC * 10)
        self.latency = defaultdict(lambda: {"lag": Delays(), "proc": Delays()})
        self.violations = 0
        self.notice = ""
        self.media = ""  # URL of the replayed file, for the player
        self.history: list[str | bytes] = []
        self.finished_bins = threading.Condition(self.lock)
        self.ended_sources: set[str] = set()
        self.to_judge: deque[int] = deque()  # bins that wait for their first verdict
        self.all_closed, self.judged = threading.Event(), threading.Event()
        self.log = None  # opened with the first event, so that a video that is never started leaves no files
        self.stream = 0
        self.language, self.language_sure = None, None  # as heard; sure is None where nothing had to be detected
        self.stopped_early = False
        self.held_since: float | None = None  # paused by the viewer: no audio goes in and no verdict is asked for
        self.holds = 0
        self.runs: list[dict] = []  # finished runs of this video, oldest first
        self.placement = ""  # why which models run on the GPU, in words

    # ------------------------------------------------------------ dashboard
    def snapshot(self) -> dict:
        with self.lock:
            return {"type": "snapshot", "name": self.name, "context": self.settings.context, "phase": self.phase,
                    "llm": llm_id(self.settings), "asr_engine": self.settings.asr_engine,
                    "asked_language": self.settings.asr_language, "gpu": self.settings.gpu, "placement": self.placement, "verdict_bins": self.settings.verdict_bins, "choices": self.choices,
                    "notice": self.notice, "runs": self.runs, "bin_sec": BIN_SEC, "media": self.media, "clock": self.clock.now,
                    "sources": self.sources, "rows": [self.rows[k] for k in sorted(self.rows)],
                    "results": [{"source": s, "bin": k, "status": st, "data": b.data.get(s, {})}
                                for k, b in sorted(self.fusion.bins.items()) for s, st in b.status.items()],
                    "words": self.fusion.committed, "tentative": self.fusion.tentative,
                    "asr_until": self.fusion.asr_until,
                    "session": self.session(), "latency": self.latency_summary(), "violations": self.violations}

    def publish(self, message) -> None:
        """Serialized here, because rows change later. "at" is the audio time a message describes."""
        if isinstance(message, dict):
            message = json.dumps(message)
        if self.media:
            self.history.append(message)
        self._publish(message)

    def start_history(self) -> None:
        """For a replayed file every viewer gets all messages from the start, paced by the player."""
        self.history.append(json.dumps(self.snapshot()))

    def record(self, **event) -> None:
        if self.log is None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.log = (self.run_dir / "events.jsonl").open("w", encoding="utf-8")
        self.log.write(json.dumps({"wall": round(time.time(), 3), "clock": round(self.clock.now, 2), **event}) + "\n")
        self.log.flush()

    def set_phase(self, phase: str) -> None:
        with self.lock:
            self.phase = phase
            self.record(type="phase", phase=phase)
            self.publish({"type": "phase", "phase": phase, "session": self.session(),
                          "stopped": self.stopped_early, "runs": self.runs})

    def hold(self, on: bool) -> None:
        """Pause or go on. A request that is already out still gets its answer."""
        with self.finished_bins:
            if self.held_since is not None and not on:
                self.clock.shift(time.perf_counter() - self.held_since)  # the pause is not a delay of the analysis
            if (self.held_since is not None) != on:
                self.held_since = time.perf_counter() if on else None
                self.holds += 1
                self.record(type="hold", on=on)
                self.publish({"type": "hold", "on": on})
            self.finished_bins.notify_all()

    def summary(self) -> dict:
        """One line of the list of runs."""
        s, state = self.settings, self.session()
        return {"context": s.context, "language": s.asr_language, "language_heard": self.language, "language_certain": self.language_sure, "asr_engine": s.asr_engine,
                "llm": llm_id(s), "verdict_bins": s.verdict_bins, "models": state["models"], "stopped": self.stopped_early, "seconds": round(self.samples / SAMPLE_RATE, 1),
                "state": state["state"], "counts": state["counts"], "bins": state["bins"], "ratio": state["ratio"],
                "alarms": state["alarm"]["alarms"], "folder": self.run_dir.name}

    # ------------------------------------------------------------ choices made in the dashboard
    def configure(self, wanted: dict) -> None:
        """Before the start. Raises ValueError if something is not on offer."""
        with self.lock:
            if self.phase != "setup":
                raise ValueError("the run has already started")
            apply_choices(self.settings, self.choices, wanted)

    def begin(self, llm: LLM | None) -> None:
        with self.lock:
            self.llm, self.phase = llm, "loading"
            self.publish(self.snapshot())

    def switch_llm(self, id_: str) -> None:
        """Another verdict model from the next bin on."""
        with self.lock:
            if self.phase not in ("loading", "live", "draining") or not self.llm:
                raise ValueError("all bins are already judged" if self.phase == "finished" else "verdicts are off")
            if check(self.choices, "llm", id_) == "off":
                raise ValueError("verdicts cannot be turned off during a run")
            settings = dataclasses.replace(self.settings)
            set_llm(settings, id_)
            self.llm = LLM(settings)
            set_llm(self.settings, id_)
            event = {"type": "llm", "llm": id_, "from": self.next_judged * BIN_SEC}
            self.record(**event)
            self.publish(event)

    # ------------------------------------------------------------ audio in
    def push_audio(self, pcm: np.ndarray) -> None:
        with self.lock:
            start = self.samples
            self.samples += len(pcm)
            # The clock moves before the block is sent, so no result can outrun it.
            self.clock.advance(self.samples)
        self.bus.send_audio(start, pcm)
        columns = self.spectrogram.push(pcm)
        # Binary frame: start sample, number of spectrogram columns, columns, 16-bit PCM.
        frame = np.array([start, len(columns)], "<u4").tobytes() + columns.tobytes() + \
            (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
        self.raw_audio.append(frame)
        self.publish(frame)

    def go_live(self) -> None:
        self.clock = AudioClock()
        self.set_phase("live")

    def end_audio(self) -> None:
        with self.lock:
            self.fusion.audio_end = self.samples / SAMPLE_RATE
            self.last_bin = int((self.samples / SAMPLE_RATE + BIN_SEC - MIN_TAIL_SEC) / BIN_SEC) - 1
            # Let the unfinished last bin close: its audio ends now, not at the 2 s mark.
            self.clock.ends.append((self.last_bin + 1) * BIN_SEC)
            self.clock.walls.append(time.perf_counter())
        self.bus.send_control(type="end")

    # ------------------------------------------------------------ results in
    def handle(self, m: dict) -> None:
        with self.lock:
            source, kind = m["source"], m["kind"]
            if source not in self.sources or self.phase == "finished":
                return
            if kind == "status":
                self.on_status(source, m["state"], m["detail"], m.get("device", ""))
                return
            if m["audio_until"] > self.samples / SAMPLE_RATE + 1e-6:
                self.violations += 1
                self.record(type="causality_violation", source=source, audio_until=m["audio_until"])
                return
            if kind == "partial":
                event = {"type": "partial", "source": source, "data": m["data"], "audio_until": m["audio_until"],
                         **self._measure(source + "_partial", self.clock.wall_at(m["audio_until"]), m["proc_ms"])}
                self.record(**event)
                self.publish(event)
                return
            if kind == "asr":
                self._on_asr(m, m.get("done_until", m["audio_until"]))
            else:
                self._on_bin_result(source, m)
            self.tick()

    def on_status(self, source: str, state: str, detail: str, device: str = "") -> None:
        if state == "done":
            self.ended_sources.add(source)
        else:
            self.sources[source] = {"state": state, "detail": detail,
                                    "device": device or self.sources.get(source, {}).get("device", "")}
        if state == "failed":
            self.fusion.down.add(source)
        self.record(type="status", source=source, state=state, detail=detail)
        self.publish({"type": "source", "source": source, "ended": state == "done", **self.sources[source]})

    def source_lost(self, source: str, detail: str) -> None:
        with self.lock:
            if source in self.sources and source not in self.ended_sources:
                self.on_status(source, "failed", detail)

    def _measure(self, source: str, ready_at: float | None, proc_ms: float) -> dict:
        lag = max(0.0, time.perf_counter() - ready_at) if ready_at else 0.0
        self.latency[source]["lag"].add(lag)
        if proc_ms:
            self.latency[source]["proc"].add(proc_ms / 1000)
        return {"lag": round(lag, 3), "proc": round(proc_ms / 1000, 3)}

    def _on_bin_result(self, source: str, m: dict) -> None:
        k, status = m["bin"], m["status"]
        self.fusion.add(source, k, status, m["data"], m["audio_until"])
        timing = self._measure(source, self.clock.wall_at(m["audio_until"]), m["proc_ms"]) if status == "ok" else {}
        if source == "ast":
            speech = status != "ok" or any(w in t.lower() for t in m["data"]["top3"] for w in SPEECH_LABELS)
            self.bus.send_control(type="speech", stream=self.stream, bin=k, speech=speech)
        event = {"type": "result", "source": source, "bin": k, "status": status, "detail": m.get("detail", ""),
                 "data": m["data"], "audio_until": m["audio_until"], **timing}
        self.record(**event)
        self.publish(event)
        self._refresh(k)

    def _on_asr(self, m: dict, done_until: float) -> None:
        news = done_until > self.fusion.asr_until
        self.language = m["language"] or self.language
        if self.settings.asr_language == "auto":
            self.language_sure = m.get("language_sure")
        changed = self.fusion.add_asr(m["final"], m["tentative"], done_until, m.get("failed_bins", ()))
        self.fusion.settled = max(self.fusion.settled, m["settled"])
        self.finished_bins.notify_all()
        timing = self._measure("asr", self.clock.wall_at(done_until), m["proc_ms"]) if news else {}
        event = {"type": "asr", "final": m["final"], "tentative": m["tentative"], "language": m["language"],
                 "language_sure": self.language_sure,
                 "done_until": done_until, "settled": m["settled"], "at": done_until if news else m["audio_until"],
                 "audio_until": m["audio_until"], **timing}
        self.record(**event)
        self.publish(event)
        for k in sorted(changed):
            self._refresh(k)

    # ------------------------------------------------------------ bins and verdicts
    def _refresh(self, k: int) -> None:
        """A closed bin got late evidence: update its line. Its verdict follows once the words are settled."""
        row = self.rows.get(k)
        if row and row["cells"] != self.fusion.cells(k):
            row.update(cells=self.fusion.cells(k), amended=True)  # "sources" stays as it was when judged
            self.record(type="amended", bin=k, cells=row["cells"])
            self.publish({"type": "row", "at": self.fusion.asr_until, "row": row})

    def tick(self) -> None:
        with self.lock:
            if self.phase == "finished":
                return
            wall_at_end = lambda k: self.clock.wall_at((k + 1) * BIN_SEC)
            for b in self.fusion.close_ready(self.clock.now, self.last_bin):
                k = b.index
                self.rows[k] = {"bin": k, "t0": b.t0, "t1": b.t1, "cells": self.fusion.cells(k),
                                "sources": dict(b.status), "amended": False, "verdict": None}
                self._measure("fusion", wall_at_end(k), 0)
                self.record(type="bin", bin=k, cells=self.rows[k]["cells"], sources=b.status,
                            audio_until=round(b.audio_until, 2))
                self.publish({"type": "row", "at": b.t1, "row": self.rows[k], "latency": self.latency_summary()})
                if self.llm:
                    self.to_judge.append(k)
                self.finished_bins.notify_all()
            if self.last_bin is not None and self.fusion.next_to_close > self.last_bin and not self.all_closed.is_set():
                self.all_closed.set()
                self.finished_bins.notify_all()

    def _next_to_judge(self) -> tuple[int, bool] | None:
        """(bin, is it a repeat). First verdicts go first. Waits if there is nothing to do, None at the end."""
        with self.finished_bins:
            while True:
                if self.held_since is not None and self.phase != "finished":
                    self.finished_bins.wait(0.5)
                    continue
                if self.to_judge:
                    return self.to_judge.popleft(), False
                for k in list(self.judged_lines):  # in order
                    if not (self.all_closed.is_set() or self.fusion.words_settled(k)):
                        break
                    if self.judged_lines.pop(k) != plain(self.fusion.line(k)):
                        return k, True
                if self.all_closed.is_set():
                    return None
                self.finished_bins.wait(0.5)

    def judge_loop(self) -> None:
        """Runs in its own thread so that a slow LLM never holds up the analyzers.

        A bin whose words were corrected after its verdict is judged once more, when they can no longer change.
        """
        while item := self._next_to_judge():
            k, again = item
            with self.lock:
                first = max(0, k - self.settings.verdict_bins + 1)
                lines = [self.fusion.line(i) for i in range(first, k + 1)]
                words, gap, llm = self.fusion.running_text(first, k), self.fusion.gap(k), self.llm
                if not again:
                    self.next_judged = k + 1
                    self.judged_lines[k] = plain(lines[-1])
            (self._judged_again if again else self._judged)(k, llm.ask(lines, gap, words))
        self.judged.set()

    def _verdict(self, k: int, v: Verdict, name: str) -> dict:
        self.answers += 1
        return {"label": v.label, "text": v.text, "answer": v.answer, "unheard": v.unheard,
                "unheard_sounds": v.unheard_sounds, "model": v.model, "decided_at": round(self.samples / SAMPLE_RATE, 2),
                **self._measure(name, self.clock.wall_at((k + 1) * BIN_SEC), v.proc_ms)}

    def _judged(self, k: int, v: Verdict) -> None:
        with self.lock:
            if self.phase == "finished":  # given up waiting
                return
            verdict, due = self._verdict(k, v, "verdict"), self.rows[k]["t1"]
            self.verdicts[k] = self.rows[k]["verdict"] = verdict
            self.changes.append((due, k, verdict))
            self.record(type="verdict", bin=k, session=self.session()["state"], **verdict)
            self._publish_verdict(k, due)
            if self.media:  # a revision that the player shows later was sent without this verdict
                for at in sorted({t for t, *_ in self.changes if t > due}):
                    self.publish({"type": "session", "at": at, "session": self.session(at)})
            self.finished_bins.notify_all()

    def _judged_again(self, k: int, v: Verdict) -> None:
        """The new verdict counts from now on, not from the time of the bin."""
        with self.lock:
            if self.phase == "finished":
                return
            old, new = self.verdicts[k], self._verdict(k, v, "revision")
            at = max(new["decided_at"], self.rows[k]["t1"])
            if v.failed:
                new = {**old, "revision_failed": v.text, "revision_failed_at": at}
            else:
                new.update(first=old, revised_at=at)
                self.changes.append((at, k, new))
            self.verdicts[k] = self.rows[k]["verdict"] = new
            self.record(type="revision", bin=k, failed=v.failed, session=self.session()["state"], **new)
            self._publish_verdict(k, at)

    def _publish_verdict(self, k: int, at: float) -> None:
        self.publish({"type": "row", "at": at, "row": self.rows[k], "latency": self.latency_summary(),
                      "session": self.session(at if self.media else None)})

    def progress(self) -> tuple[int, ...]:
        return self.fusion.next_to_close, self.answers, self.holds

    def finished_until(self) -> float:
        """Audio time up to which every bin has all its results."""
        return (len(self.verdicts) if self.llm else self.fusion.next_to_close) * BIN_SEC

    def wait_for_analysis(self, stopped: threading.Event) -> float:
        """Hold a replayed file back while the analysis is too far behind or paused. Returns the seconds waited."""
        start = time.perf_counter()
        with self.finished_bins:
            while (self.held_since is not None or self.clock.now - self.finished_until() > self.settings.max_ahead_sec) and not stopped.is_set():
                self.finished_bins.wait(0.2)
        return time.perf_counter() - start

    def session(self, at: float | None = None) -> dict:
        """Session verdict and live alarm, as known at an audio time or now."""
        changes = sorted((c for c in self.changes if at is None or c[0] <= at), key=lambda c: c[0])
        verdicts = {k: v for _, k, v in changes}  # the last one counts
        order = sorted(verdicts)
        state = session_state([verdicts[k]["label"] for k in order], self.settings.positive_ratio)
        state["alarm"] = live_alarm([(t, k, v["label"]) for t, k, v in changes],
                                    self.settings.alarm_yes, self.settings.alarm_window_bins)
        state["models"] = list(dict.fromkeys(verdicts[k]["model"] for k in order))
        state["first_yes"] = next((k * BIN_SEC for k in order if verdicts[k]["label"] == YES), None)
        return state

    def latency_summary(self) -> dict:
        return {s: {"lag": d["lag"].summary(), "proc": d["proc"].summary(), "n": len(d["lag"].ordered)}
                for s, d in list(self.latency.items())}

    def cancel(self) -> None:
        """Stopped before anything was heard: leave no files."""
        with self.lock:
            self.stopped_early = True
            self.publish({"type": "phase", "phase": "finished", "session": self.session(), "stopped": True, "runs": self.runs})
        shutil.rmtree(self.run_dir, ignore_errors=True)

    def fail(self, reason: str) -> None:
        """Something went wrong outside the analyzers: end here and say so."""
        self.abandon()
        with self.lock:
            self.notice = reason
            self.publish({"type": "failed", "notice": reason, "session": self.session()})

    def abandon(self) -> None:
        """Stop at once, without results. No further verdict is asked for."""
        with self.lock:
            self.phase, self.held_since = "finished", None
            self.to_judge.clear()
            self.judged_lines.clear()
            self.all_closed.set()
            self.finished_bins.notify_all()
            if self.log:
                self.log.close()

    def finish(self) -> None:
        with self.lock:
            write_results(self)
            self.runs, self.held_since = self.runs + [self.summary()], None
            self.set_phase("finished")
            self.log.close()
