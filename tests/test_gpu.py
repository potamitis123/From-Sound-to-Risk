"""Which models run on the GPU, and what happens when it fails. The GPU itself is played by a stand-in."""
import numpy as np
import pytest

from audiosense import gpu
from audiosense.__main__ import parse_args
from audiosense.analyzers.asr import SpeechRecognizer
from audiosense.analyzers.base import EOS, STOP, BinAnalyzer
from audiosense.app import Workers
from audiosense.audio import rechunk
from audiosense.choices import list_choices
from audiosense.config import WORKERS, Settings

LOCAL = {"llm_backend": "ollama", "llm_model": "x"}
ALL = set(gpu.ORDER)


def test_as_many_as_fit_whisper_first():
    s = Settings()
    assert set(gpu.plan(s, 6000, 0)) == ALL
    assert gpu.plan(s, 2350, 0) == ["asr"] and "asr" not in gpu.plan(s, 2300, 0)
    for free in range(0, 6100, 100):
        for llm in (0, 2600):
            for asr in ("whisper", "openai"):
                s = Settings(asr_engine=asr)
                chosen = gpu.plan(s, free, llm)
                rest = [x for x in chosen if x != "asr"]
                assert gpu.need_mb(chosen) <= free and (not rest or gpu.need_mb(chosen) + llm + gpu.HEADROOM_MB <= free)
                assert asr == "whisper" or "asr" not in chosen
    assert gpu.need_mb(["asr"]) == gpu.MODEL_MB["asr"] and gpu.need_mb([]) == 0  # Whisper's number includes its process
    assert gpu.need_mb(["pitch", "ast"]) == gpu.MODEL_MB["pitch"] + gpu.MODEL_MB["ast"] + gpu.PROCESS_MB


@pytest.mark.parametrize("choice, wanted", [("off", set()), ("asr", {"asr"}), ("clap,rate", {"clap"})])
def test_the_choice(choice, wanted):
    assert set(gpu.plan(Settings(gpu=choice), 6000, 0)) == wanted


def test_option(monkeypatch, capsys):
    def parse(*args):
        monkeypatch.setattr("sys.argv", ["run.py", "--llm", "none", *args])
        return parse_args()[1].gpu
    assert (parse(), parse("--gpu"), parse("--gpu", "asr"), parse("--gpu", "asr", "clap")) == ("auto", "off", "asr", "asr,clap")
    with pytest.raises(SystemExit):
        parse("--gpu", "auto", "asr")
    assert [o["id"] for o in list_choices(Settings(gpu="asr,clap"))["gpu"]] == ["asr,clap", "auto", "asr", "off"]


class Process:
    def poll(self):
        return None


@pytest.fixture
def workers(monkeypatch):
    w = Workers(None)
    w.memory = {"free": 5800, "llm": (0, 0)}
    monkeypatch.setattr(gpu, "free_mb", lambda: w.memory["free"])
    monkeypatch.setattr(gpu, "llm_mb", lambda s: w.memory["llm"] if s.llm_backend == "ollama" else (0, 0))

    def load(s):  # what the processes would do
        for env, sources in WORKERS.items():
            w.processes[env], w.launched[env] = Process(), {x: s.devices[x] for x in sources}
            w.states.update({x: {"state": "ready", "detail": "", "device": "GPU" if s.devices[x] == "cuda" else "CPU"} for x in sources})
        w.engine = s.asr_engine
    w.pretend = load
    return w


def on(s):
    return {x for x, d in s.devices.items() if d == "cuda"}


def test_models_stay_until_the_choices_change(workers):
    s = Settings()
    assert workers.place(s) == "" and on(s) == ALL and not workers.ready(s)
    workers.pretend(s)
    workers.memory["free"] = 5800 - gpu.need_mb(gpu.ORDER)  # they are loaded now
    again = Settings()
    assert workers.place(again) == "" and on(again) == ALL and workers.ready(again)
    local = Settings(**LOCAL)  # room is made for a local verdict model, and Whisper stays
    workers.memory["llm"] = (2600, 0)
    assert workers.place(local) == "" and "asr" in on(local) and on(local) < ALL and not workers.ready(local)
    assert "Room is kept" in workers.placement and "Too little GPU memory is free for" in workers.placement
    workers.pretend(local)
    workers.memory.update(free=100, llm=(2600, 2500))
    assert workers.place(local) == "" and workers.ready(local)
    off = Settings(gpu="off")
    assert workers.place(off) == "" and on(off) == set()


def test_what_the_viewer_is_told(workers):
    workers.memory["free"] = None
    s = Settings()
    assert "No NVIDIA GPU" in workers.place(s) and on(s) == set()
    workers.placed, workers.memory["free"] = (), 1500
    assert "far slower than real time" in workers.place(s) and "asr" not in on(s)
    workers.placed = ()
    workers.memory.update(free=3000, llm=(6000, 0))
    assert "verdict model needs about 6000 MB" in workers.place(s := Settings(**LOCAL)) and on(s) == {"asr"}


class Counter(BinAnalyzer):
    """Counts the bins of a stream; fails on the GPU at a chosen moment."""
    name_, keeps = "clap", ("seen",)
    fail_at, error = None, RuntimeError("CUDA out of memory. Tried to allocate 20 MiB")

    def load(self):
        self.seen = []
        if self.device == "cuda" and self.fail_at == "load":
            raise self.error

    def process(self, k, context, pcm):
        if self.device == "cuda" and self.fail_at == k:
            raise self.error
        self.seen.append(k)
        return {"seen": list(self.seen)}


def run(fail_at, error=Counter.error):
    out = []
    a = Counter(Settings(devices=gpu.devices(["clap"])), lambda **m: out.append(m))
    a.fail_at, a.error = fail_at, error
    for block in rechunk([np.zeros(6 * 16000, np.float32)]):
        a.inbox.put(block)
    a.inbox.put(EOS), a.inbox.put(STOP)
    a.start(), a.join(20)
    return [m for m in out if m["kind"] == "result"], [m for m in out if m["kind"] == "status"]


def test_a_model_that_fails_on_the_gpu_goes_on_on_the_cpu():
    for fail_at in (None, "load", 1):
        results, status = run(fail_at)
        assert [m["status"] for m in results] == ["ok"] * 3 and results[-1]["data"]["seen"] == [0, 1, 2]  # nothing lost or forgotten
        assert status[-1]["device"] == ("GPU" if fail_at is None else "CPU (failed on the GPU)")
    assert "CUDA out of memory" in next(m for m in status if m["device"].startswith("CPU"))["detail"]
    results, status = run(1, ValueError("something else"))  # no reason to move
    assert [m["status"] for m in results] == ["ok", "error", "ok"] and status[-1]["device"] == "GPU"


def test_speech_goes_on_when_the_gpu_fails():
    from test_language import EN, FR, SEC, Speaker

    def words(fail_at):
        out = []

        class Model(Speaker):
            def transcribe(self, *args, **kw):
                if a.device == "cuda" and len(self.calls) == fail_at:
                    raise RuntimeError("CUDA failed with error out of memory")
                return super().transcribe(*args, **kw)
        a = SpeechRecognizer(Settings(devices=gpu.devices(["asr"])), lambda **m: out.append(m))
        a.load = lambda: (setattr(a, "model", Model([FR, EN])), a.reset())
        a.load()
        for block in rechunk([np.arange(20 * SEC, dtype=np.float32) / SEC]):
            a.received += len(block)
            a.on_audio(block)
        a.on_end()
        return [w["word"] for m in out if m["kind"] == "asr" for w in m["final"]], a.device
    whole, device = words(None)
    assert device == "cuda" and len(whole) == 20
    for fail_at in (0, 2, 5, 12):
        assert words(fail_at) == (whole, "cpu")
