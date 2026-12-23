"""The OpenAI options against a local stand-in. Nothing here reaches OpenAI."""
import socket
import threading
import time

import numpy as np
import pytest
import uvicorn
from fake_openai import create_app as fake_app
from fastapi.testclient import TestClient
from test_verdict import Bus

from audiosense.analyzers.base import EOS, STOP
from audiosense.analyzers.openai_asr import OpenAITranscriber, place_words
from audiosense.audio import rechunk
from audiosense.choices import list_choices, set_llm
from audiosense.config import OPENAI_LLMS, Settings
from audiosense.fusion import Fusion
from audiosense.openai_api import redact
from audiosense.app import App
from audiosense.server import create_app
from audiosense.session import Session
from audiosense.verdict import LLM, NO, UNKNOWN, YES

KEY = "sk-test-abcdefghijklmnop"


@pytest.fixture
def openai(monkeypatch):
    state = {}
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(fake_app(state), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setattr("audiosense.choices.OPENAI_LLMS", OPENAI_LLMS + ["gpt-other"])  # to switch to
    yield state
    server.should_exit = True


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def llm(id_):
    s = Settings()
    set_llm(s, id_)
    return LLM(s)


# ---------------------------------------------------------------- verdicts
def test_verdicts(openai):
    model = OPENAI_LLMS[0]
    v = llm(f"openai:{model}").ask(["0-2s: please do not shoot"])
    assert (v.label, v.model) == (YES, model)
    assert llm(f"openai:{model}").ask(["0-2s: Dog"]).label == NO


def test_refused_call_is_unknown_and_hides_the_key(openai):
    openai["refuse"] = True
    v = llm("openai:gpt-6-luna").ask(["0-2s: Dog"])
    assert v.label == UNKNOWN and "Incorrect API key" in v.text
    assert "sk-" not in v.text and KEY[-4:] not in v.text
    assert redact(f"bad {KEY}") == "bad [key]"


def test_model_from_the_command_line_is_marked_as_paid(openai):
    s = Settings()
    set_llm(s, "openai:gpt-custom")
    [o] = [o for o in list_choices(s)["llm"] if o["id"] == "openai:gpt-custom"]
    assert "Paid" in o["note"]


def test_options_need_a_key(no_key):
    choices = list_choices(Settings())
    paid = [o for f in ("llm", "asr_engine") for o in choices[f] if "openai" in o["id"]]
    assert len(paid) == 2 and all(o["disabled"] and "OPENAI_API_KEY" in o["label"] for o in paid)


def make(tmp_path):
    s = Settings(disabled=["asr", "clap", "diarization", "pitch", "rate"])
    app = App(s, tmp_path)
    app.session = Session(s, "secret_name.wav", tmp_path, Bus(), app.hub.publish)
    started = threading.Event()
    app._one_video = lambda *a: started.set()  # the test plays the analysis itself
    web = TestClient(create_app(app, 8765), base_url="http://127.0.0.1:8765", headers={"origin": "http://127.0.0.1:8765"})
    return started, app.session, web


START = {"llm": "openai:gpt-6-luna", "asr_engine": "whisper", "language": "el", "context": "street", "verdict_bins": 7, "gpu": "asr"}


def test_start_and_switch_from_the_dashboard(openai, tmp_path):
    started, s, web = make(tmp_path)
    assert web.post("/start", json=START, headers={"origin": "https://evil.example"}).status_code == 403
    assert web.post("/start", json={**START, "context": "../x"}).status_code == 409 and not started.is_set()
    assert web.post("/start", json=START).status_code == 200 and started.wait(5)
    assert (s.settings.asr_language, s.settings.context, s.settings.llm_model, s.settings.verdict_bins) == ("el", "street", "gpt-6-luna", 7)
    s.begin(LLM(s.settings))
    threading.Thread(target=s.judge_loop, daemon=True).start()
    s.go_live()

    def bin_(k):
        s.push_audio(np.zeros(32000, np.float32))
        s.handle({"kind": "result", "source": "ast", "bin": k, "status": "ok", "audio_until": 2.0 * k + 2,
                  "proc_ms": 1, "data": {"top3": ["Dog", "Cat", "Bird"]}})
        for _ in range(200):
            if k in s.verdicts:
                return s.verdicts[k]
            time.sleep(0.02)
    assert bin_(0)["model"] == "gpt-6-luna"
    assert web.post("/llm", json={"llm": "openai:gpt-other"}, headers={"origin": ""}).status_code == 403
    assert web.post("/llm", json={"llm": "openai:gpt-9"}).status_code == 409
    assert web.post("/llm", json={"llm": "openai:gpt-other"}).status_code == 200
    assert bin_(1)["model"] == "gpt-other"
    assert s.session()["models"] == ["gpt-6-luna", "gpt-other"]
    assert "secret_name" not in str(openai["chat"])  # the file name could give the answer away
    s.end_audio(), s.tick(), s.judged.wait(5), s.finish()
    assert "gpt-other" in (tmp_path / "summary.csv").read_text(encoding="utf-8-sig")
    assert not any(KEY.encode() in p.read_bytes() for p in tmp_path.iterdir())
    assert web.post("/llm", json={"llm": "openai:gpt-6-luna"}).status_code == 409


# ---------------------------------------------------------------- speech
def transcribe(seconds, before_end=None, **settings):
    out = []
    a = OpenAITranscriber(Settings(asr_engine="openai", **settings), lambda **m: out.append(m))
    a.start()
    assert a.load_finished.wait(15)
    tone = 0.3 * np.sin(np.arange(int(seconds * 16000)) / 20).astype(np.float32)
    for block in rechunk([tone]):
        a.inbox.put(block)
        time.sleep(0.005)
    if before_end:
        time.sleep(0.5)
        before_end([m for m in out if m["kind"] == "asr"])
    a.inbox.put(EOS)
    a.inbox.put(STOP)
    a.join(45)
    assert not a.is_alive()
    return [m for m in out if m["kind"] == "asr"], [m for m in out if m["kind"] == "status"]


def said(messages, field="final"):
    return " ".join(w["word"] for m in messages for w in m[field])


def test_words_arrive_while_the_audio_is_still_going_on(openai):
    def unfinished(asr):  # 3.5 s of audio: no turn is complete yet
        assert "please" in said(asr, "tentative") and not said(asr) and asr[-1]["done_until"] == 0
    asr, _ = transcribe(3.5, unfinished, asr_language="el")
    assert said(asr) == "please do not" and asr[-1]["done_until"] == 3.5
    sent = openai["sessions"][0]
    assert sent["transcription"] == {"model": "gpt-live-transcribe", "delay": "medium", "languages": ["el"]}
    assert sent["format"]["rate"] == 24000 and abs(sum(openai["turns"]) - 3.5 * 24000) < 5


def test_turns_are_closed_by_time_and_nothing_is_lost(openai):
    asr, _ = transcribe(9.0)
    assert len(openai["turns"]) == 3 and abs(sum(openai["turns"]) - 9 * 24000) < 5
    finals = [w for m in asr for w in m["final"]]
    assert len(finals) >= 7 and [w["start"] for w in finals] == sorted(w["start"] for w in finals)
    assert all(w["end"] <= m["audio_until"] + 0.01 for m in asr for w in m["final"] + m["tentative"])


@pytest.mark.parametrize("fault", ["fail_turn", "drop_after"])
def test_lost_text_is_a_failure_not_silence(openai, fault):
    openai[fault] = 1
    asr, status = transcribe(16.0)  # long enough to go on after a reconnect
    assert sorted({k for m in asr for k in m["failed_bins"]} & {0, 1}) == [0, 1]
    assert any(s["state"] == "error" for s in status)
    assert said(asr) and asr[-1]["done_until"] == 16.0  # and it goes on afterwards


def test_refused_connection_fails_the_engine(openai):
    openai["refuse"] = True
    a, out = None, []
    a = OpenAITranscriber(Settings(), lambda **m: out.append(m))
    a.start()
    a.join(20)
    assert out[-1]["state"] == "failed" and KEY not in str(out)


def test_no_is_not_trusted_when_words_are_missing():
    f = Fusion(["ast", "asr"])
    f.add("ast", 0, "ok", {"top3": ["Speech", "Dog", "Cat"]}, 2.0)
    f.add("ast", 1, "ok", {"top3": ["Rain", "Dog", "Cat"]}, 4.0)
    f.add_asr([], [], 4.0, failed=[0, 1])
    assert f.line(0) == "0-2s: Speech (words unavailable) | Dog | Cat"
    assert "words are missing" in f.gap(0) and f.gap(1) == ""


def test_words_are_placed_where_it_is_loud():
    pcm = np.zeros(64000, np.float32)
    pcm[32000:48000] = 0.5
    words = place_words("give me the money", pcm, 10.0)
    assert words[0]["start"] == 12.0 and words[-1]["end"] == 13.0 and all(w["approx"] for w in words)
