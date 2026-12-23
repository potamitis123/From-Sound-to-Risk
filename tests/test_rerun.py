"""Pause, stop, and the same video again with other settings."""
import json
import time

import numpy as np
import pytest

from audiosense.audio import FileReplay
from audiosense.verdict import LLM, NO, YES
from test_app import CHOICES, clips, make, until  # noqa: F401


@pytest.fixture
def opened(clips, tmp_path, monkeypatch):  # noqa: F811
    app, web = make(tmp_path, monkeypatch)
    asked, answer = [], LLM.ask
    monkeypatch.setattr(LLM, "ask", lambda self, lines, *a, **k: (asked.append(lines), answer(self, lines, *a, **k))[1])
    app.open(FileReplay(clips / "good.mp4"), "good.mp4", clips / "good.mp4")
    yield app, web, asked
    app.close()


def over(app):
    until(lambda: app.session.phase == "finished" and app.job is None)


def test_the_same_video_again(opened, tmp_path):
    app, web, asked = opened
    assert app.session.media and web.get(app.session.media, headers={"range": "bytes=0-9"}).status_code == 206  # can be looked at and moved through
    for path in ("/stop", "/hold"):
        assert web.post(path, json={}).status_code == 409 and web.post(path, json={}, headers={"origin": "https://evil.example"}).status_code == 403
    assert not asked and not (tmp_path / "runs").exists()
    first = app.session
    assert web.post("/start", json=CHOICES).status_code == 200
    assert web.post("/start", json=CHOICES).status_code == 409  # one at a time
    over(app)
    asked_first = len([x for x in asked if x != ["0-2s: Silence"]])
    assert web.post("/start", json={**CHOICES, "context": "nonsense"}).status_code == 409 and app.session is first  # its results stay
    assert web.post("/start", json={**CHOICES, "context": "street", "language": "el", "verdict_bins": "1"}).status_code == 200
    second = app.session
    assert second is not first and second.media == first.media and second.name == first.name
    over(app)
    assert len(second.verdicts) == len(first.verdicts) == asked_first == 3
    assert max(len(x) for x in asked[-3:]) == 1  # bins
    a, b = second.runs
    assert (a["context"], a["language"], a["verdict_bins"], b["context"], b["language"], b["verdict_bins"]) == ("shop", "en", 3, "street", "el", 1)
    assert a["counts"][YES] == 1 and not a["stopped"] and first.runs == [a]
    assert {x["folder"] for x in (a, b)} == {d.name for d in (tmp_path / "runs").iterdir()}
    assert json.loads(second.history[0])["runs"] == [a] and json.loads(second.history[-1])["runs"] == [a, b]
    assert web.post("/home", json={}).status_code == 200


def test_a_pause_sends_nothing(opened):
    app, web, asked = opened
    web.post("/start", json=CHOICES)
    s = app.session
    until(lambda: s.verdicts)
    assert web.post("/hold", json={"on": True}).status_code == 200
    time.sleep(0.3)
    before = len(asked), s.samples
    time.sleep(2.5)  # longer than a bin
    assert (len(asked), s.samples) == before and s.phase == "live"
    held = time.perf_counter()
    assert web.post("/hold", json={"on": False}).status_code == 200
    over(app)
    assert time.perf_counter() - held > (5 - before[1] / 16000) * 0.8  # goes on at the pace of the video and does not catch up
    assert len(s.verdicts) == 3 and max(v["lag"] for v in s.verdicts.values()) < 1  # the pause is not a delay
    assert [json.loads(m)["on"] for m in s.history if isinstance(m, str) and '"type": "hold"' in m] == [True, False]


def test_stop_keeps_what_there_is(opened):
    app, web, asked = opened
    web.post("/start", json=CHOICES)
    s = app.session
    until(lambda: s.verdicts)
    web.post("/hold", json={"on": True})
    assert web.post("/stop", json={}).status_code == 200  # also from a pause
    over(app)
    assert app.session is s and 1 <= len(s.verdicts) <= 2 and s.runs[0]["stopped"] and s.runs[0]["seconds"] < 4
    assert (s.run_dir / "session.json").exists()
    assert web.post("/start", json=CHOICES).status_code == 200
    over(app)
    assert len(app.session.verdicts) == 3 and [r["stopped"] for r in app.session.runs] == [True, False]


def test_stop_while_the_models_load(opened, monkeypatch, tmp_path):
    app, web, asked = opened

    def load(settings, session, stopped):
        session.on_status("ast", "loading", "")
        stopped.wait(10)
    monkeypatch.setattr(app.workers, "load", load)
    web.post("/start", json=CHOICES)
    time.sleep(0.2)
    assert web.post("/stop", json={}).status_code == 200
    over(app)
    last = json.loads(app.session.history[-1])
    assert last["phase"] == "finished" and last["stopped"] and last["runs"] == [] and not asked
    assert not list((tmp_path / "runs").iterdir())
    monkeypatch.setattr(app.workers, "load", lambda *a: None)
    assert web.post("/start", json=CHOICES).status_code == 200
    over(app)
    assert len(app.session.verdicts) == 3
