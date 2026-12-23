"""Causality, falling behind, and word finalization."""
import time

import numpy as np

from audiosense.analyzers.asr import LocalAgreement
from audiosense.analyzers.base import EOS, STOP, BinAnalyzer, New
from audiosense.audio import rechunk
from audiosense.config import BIN_SAMPLES, BLOCK_SAMPLES, SAMPLE_RATE, Settings
from audiosense.fusion import OFF, Fusion
from audiosense.session import Delays


class Probe(BinAnalyzer):
    """Records what it can see. The audio is a ramp, so sample value = sample position."""
    name_ = "ast"
    context_samples = 1000
    delay = 0.0

    def process(self, k, context, pcm):
        time.sleep(self.delay)
        return {"first": int(pcm[0]), "last": int(pcm[-1]), "context": len(context), "received": self.received}


def run(probe_cls=Probe, bins=4.5, block_delay=0.0, **settings):
    out = []
    probe = probe_cls(Settings(**settings), lambda **m: out.append(m))
    probe.start()
    ramp = np.arange(int(bins * BIN_SAMPLES), dtype=np.float32)
    for block in rechunk([ramp]):
        probe.inbox.put(block)
        time.sleep(block_delay)
    probe.inbox.put(EOS)
    probe.inbox.put(STOP)
    probe.join(20)
    return [m for m in out if m["kind"] == "result"]


def test_every_bin_once_and_only_past_audio():
    results = run()
    assert [r["bin"] for r in results] == [0, 1, 2, 3, 4]
    for r in results:
        k, d = r["bin"], r["data"]
        assert d["first"] == k * BIN_SAMPLES
        assert d["last"] == min((k + 1) * BIN_SAMPLES, int(4.5 * BIN_SAMPLES)) - 1
        assert d["context"] == min(1000, k * BIN_SAMPLES)
        assert r["audio_until"] * SAMPLE_RATE == d["last"] + 1  # says exactly how far it looked
        assert d["received"] > d["last"]


def test_results_come_while_the_stream_runs():
    out = []
    probe = Probe(Settings(), lambda **m: out.append(m))
    probe.start()
    for block in rechunk([np.zeros(BIN_SAMPLES, np.float32)]):
        probe.inbox.put(block)
    for _ in range(100):
        if any(m["kind"] == "result" for m in out):
            break
        time.sleep(0.02)
    assert any(m["kind"] == "result" and m["bin"] == 0 for m in out)  # no end of stream needed
    probe.inbox.put(EOS)


def test_slow_analyzer_lags_but_skips_nothing():
    class Slow(Probe):
        delay = 0.05
    results = run(Slow, bins=12, block_delay=0.0005)  # audio arrives faster than it is analyzed
    assert [r["bin"] for r in results] == list(range(12))
    assert all(r["status"] == "ok" for r in results)


def test_model_error_is_reported_not_fatal():
    class Broken(Probe):
        def process(self, k, context, pcm):
            if k == 1:
                raise RuntimeError("boom")
            return super().process(k, context, pcm)
    assert [r["status"] for r in run(Broken, bins=3)] == ["ok", "error", "ok"]


def words(*items):
    return [{"word": w, "start": a, "end": b} for w, a, b in items]


def test_words_become_final_when_two_decodes_agree():
    a = LocalAgreement()
    assert a.update(words(("give", 0, .3), ("me", .3, .5), ("then", .5, .9))) == []
    final = a.update(words(("Give", 0, .3), ("me", .3, .5), ("the", .5, .7), ("money", .7, 1.2)))
    assert [w["word"] for w in final] == ["Give", "me"]
    assert [w["word"] for w in a.tentative] == ["the", "money"]
    # The buffer was cut, so the next decode repeats a final word; it must not come back.
    final = a.update(words(("me", .35, .5), ("the", .5, .7), ("money", .7, 1.2)))
    assert [w["word"] for w in final] == ["the", "money"]
    assert a.flush() == []


def test_fusion_waits_for_every_analyzer():
    f = Fusion(["ast", "asr", "clap"])
    f.add("ast", 0, "ok", {"top3": ["Speech", "Dog", "Silence"]}, 2.0)
    f.add_asr([], words(("help", .5, .9)), 2.0)
    assert f.close_ready(heard=60.0) == []  # however late CLAP is
    f.add("clap", 0, "ok", {"flags": ["cry,weeping"]}, 2.0)
    assert f.close_ready(heard=1.9) == []  # the bin's audio is not complete
    assert [b.index for b in f.close_ready(heard=2.0)] == [0]
    assert f.line(0) == "0-2s: help [cry,weeping] | Dog | Silence"
    f.down |= {"clap", "asr"}
    f.add("ast", 1, "ok", {"top3": ["Dog", "Silence", "Bark"]}, 4.0)
    assert f.close_ready(heard=4.0)[0].status["clap"] == OFF  # a dead source is not waited for


def test_blocks_are_whole():
    sizes = [len(b) for b in rechunk([np.zeros(1000), np.zeros(3000), np.zeros(10)])]
    assert sizes == [BLOCK_SAMPLES, BLOCK_SAMPLES, 810]


def test_the_next_stream_starts_from_nothing():
    out = []
    probe = Probe(Settings(), lambda **m: out.append(m))
    ramp = lambda bins: rechunk([np.arange(int(bins * BIN_SAMPLES), dtype=np.float32)])
    for stream, bins, end in ((1, 2.5, True), (2, 6, False), (3, 2.5, True)):  # the second one is stopped half way
        probe.inbox.put(New(stream, Settings()))
        for block in ramp(bins):
            probe.inbox.put(block)
        if end:
            probe.inbox.put(EOS)
    probe.inbox.put(STOP)
    probe.start()
    probe.join(20)
    runs = {n: [(m["bin"], m["data"]["first"], m["data"]["context"], m["audio_until"]) for m in out
                if m["kind"] == "result" and m["stream"] == n] for n in (1, 3)}
    assert runs[1] == runs[3] and len(runs[1]) == 2 + (0.5 * 2 >= 1)
    assert [m["stream"] for m in out if m.get("state") == "done"] == [1, 3]


def test_a_stopped_stream_is_dropped_without_working_through_its_backlog():
    out = []
    probe = Probe(Settings(), lambda **m: out.append(m))
    for block in rechunk([np.zeros(10 * BIN_SAMPLES, np.float32)]):
        probe.inbox.put(block)
    probe.wanted = 2
    probe.inbox.put(New(2, Settings()))
    probe.inbox.put(STOP)
    probe.start()
    probe.join(20)
    assert not [m for m in out if m["kind"] == "result"]


def test_shortcuts_for_long_sessions_give_the_same_as_looking_at_everything():
    rng = np.random.default_rng(0)
    f, everything = Fusion(["asr"]), []
    for t in range(60):
        new = [{"word": f" w{t}.{i}", "start": round(s, 2), "end": round(s + d, 2)}
               for i, (s, d) in enumerate(zip(t + rng.uniform(-.3, 1, 3), rng.choice([0, .2, 1, 5], 3)))]
        new[0].update(start=float(t), end=float(t + 2))  # exactly on the borders
        f.add_asr(new, [], t)
        everything += new
    for a in range(33):
        for b in (a, a + 4):
            assert f.final_words(a, b) == [w for w in everything if w["end"] > a * 2 and w["start"] < (b + 1) * 2]
    d, values = Delays(), []
    for v in rng.exponential(size=200).tolist():
        d.add(v)
        values.append(v)
        assert d.summary() == {"p50": round(float(np.median(values)), 3), "p95": round(float(np.quantile(values, .95)), 3),
                               "max": round(max(values), 3), "last": round(v, 3)}
