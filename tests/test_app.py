"""Dropped videos, the folder batch and its JSON files. The analysis itself is played by a stand-in."""
import json
import shutil
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from audiosense import app as app_module, report
from audiosense.app import App
from audiosense.batch import make_plan
from audiosense.config import Settings, system_prompt
from audiosense.media import check_video
from audiosense.server import create_app
from audiosense.verdict import LLM, NO, YES, Verdict

OWN = {"origin": "http://127.0.0.1:8765"}
CHOICES = {"llm": "ollama:x", "asr_engine": "whisper", "language": "en", "context": "shop", "verdict_bins": "3", "gpu": "auto"}


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    d = tmp_path_factory.mktemp("clips")
    picture, sound = ["-f", "lavfi", "-i", "color=s=64x64:d=5"], ["-f", "lavfi", "-i", "sine=d=5"]
    for name, inputs in {"good.mp4": picture + sound, "silent.mp4": picture, "sound.mp4": sound}.items():
        subprocess.run(["ffmpeg", "-v", "error", *inputs, "-c:v", "mpeg4", str(d / name)], check=True)
    (d / "text.mp4").write_text("this is not a video")
    return d


def make(tmp_path, monkeypatch, labels=(NO, YES)):
    """An App whose workers are always ready and answer every bin at once."""
    app = App(Settings(disabled=["clap", "diarization", "rate"], llm_backend="ollama", llm_model="x"), tmp_path / "runs", say=lambda t: None)
    monkeypatch.setattr("audiosense.gpu.llm_mb", lambda s: (0, 0))
    monkeypatch.setattr("audiosense.gpu.free_mb", lambda: 6000)
    monkeypatch.setattr(app.workers, "ready", lambda s: True)
    monkeypatch.setattr(app.workers, "load", lambda *a: None)
    monkeypatch.setattr(LLM, "ask", lambda self, lines, gap="", words="": Verdict(
        labels[int(lines[-1].split("-")[0]) // 2 % len(labels)], "YES - because", 1.0, model="x"))
    send_audio = app.bus.send_audio

    def audio(start, pcm):
        s, end = app.session, start + len(pcm)
        send_audio(start, pcm)
        if end % 32000 == 0:
            result(s, end // 32000 - 1, end)

    def result(s, k, end):
        common = {"kind": "result", "status": "ok", "bin": k, "audio_until": end / 16000, "proc_ms": 1, "stream": s.stream}
        s.handle({**common, "source": "ast", "data": {"top3": ["Dog", "Cat", "Bird"], "tags": [["Dog", .9], ["Cat", .2]]}})
        s.handle({**common, "source": "pitch", "data": {"flags": [], "rms": .1, "median_hz": 200.0, "f0": [200.0]}})
        s.handle({"kind": "asr", "source": "asr", "final": [{"word": " help", "start": 2 * k + .5, "end": 2 * k + .9}], "tentative": [],
                  "language": "en", "audio_until": end / 16000, "settled": end / 16000, "proc_ms": 1, "failed_bins": []})

    def control(**m):
        if m["type"] == "end" and app.session.samples % 32000:
            result(app.session, app.session.samples // 32000, app.session.samples)
    monkeypatch.setattr(app.bus, "send_audio", audio)
    monkeypatch.setattr(app.bus, "send_control", control)
    web = TestClient(create_app(app, 8765), base_url="http://127.0.0.1:8765", headers=OWN)
    return app, web


def until(condition, seconds=20):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.02)


def test_what_counts_as_a_video(clips):
    assert 4.9 < check_video(clips / "good.mp4") < 5.2
    for name, why in {"silent.mp4": "no audio", "sound.mp4": "no video", "text.mp4": "not a video"}.items():
        with pytest.raises(ValueError, match=why):
            check_video(clips / name)


def test_dropped_videos(clips, tmp_path, monkeypatch):
    app, web = make(tmp_path, monkeypatch)
    app.show_home()
    def drop(name, **headers):
        return web.post("/upload", content=(clips / name).read_bytes(), headers={"x-file-name": "my%20" + name, **headers})
    assert drop("good.mp4", origin="https://evil.example").status_code == 403 and app.uploads is None
    assert drop("good.mp4", host="evil.example").status_code == 400
    for name, why in {"silent.mp4": "no audio", "sound.mp4": "no video", "text.mp4": "not a video"}.items():
        r = drop(name)
        assert r.status_code == 409 and why in r.json()["detail"]
    assert not list(app.uploads.iterdir()) and app.session is None
    assert drop("good.mp4").status_code == 200
    first = app.session
    assert first.name == "my good.mp4" and first.phase == "setup" and not (tmp_path / "runs").exists()  # nothing began
    assert web.get(first.media).content == (clips / "good.mp4").read_bytes()
    assert drop("good.mp4").status_code == 200  # another one instead
    second = app.session
    assert second is not first and web.get(first.media).status_code == 404 and len(list(app.uploads.iterdir())) == 1
    assert web.post("/start", json={**CHOICES, "language": "el"}).status_code == 200
    assert drop("good.mp4").status_code == 409  # still running
    until(lambda: second.phase == "finished" and app.job is None)
    assert [v["label"] for v in second.verdicts.values()] == [NO, YES, NO] and (second.run_dir / "summary.csv").exists()
    assert drop("good.mp4").status_code == 200
    third = app.session
    assert third.settings.asr_language == "el" and not third.verdicts and not third.fusion.committed  # choices stay, the rest is new
    assert web.post("/home", json={}).status_code == 200
    assert app.session is None and not list(app.uploads.iterdir())
    folder = app.uploads
    app.close()
    assert not folder.exists() and (clips / "good.mp4").exists()


def test_the_socket_follows_from_page_to_page(clips, tmp_path, monkeypatch):
    app, web = make(tmp_path, monkeypatch)
    app.show_home()
    with web.websocket_connect("ws://127.0.0.1:8765/ws", headers=OWN) as ws:
        assert ws.receive_json()["type"] == "home"
        app.open_upload(shutil.copy(clips / "good.mp4", app.upload_target("a.mp4")), "a.mp4")
        m = ws.receive_json()
        assert (m["type"], m["name"], m["phase"]) == ("snapshot", "a.mp4", "setup")
        app.go_home()
        assert ws.receive_json()["type"] == "home"
    app.close()


def folder_with(clips, folder, **files):
    folder.mkdir()
    for name, clip in files.items():
        shutil.copy(clips / clip, folder / name.replace("_", "."))
    return folder


ALL = ["a.mkv", "b.mp4", "D.MP4", "e.mp4"]


def test_batch_from_the_dashboard(clips, tmp_path, monkeypatch):
    app, web = make(tmp_path, monkeypatch)
    d = folder_with(clips, tmp_path / "in", a_mp4="good.mp4", a_mkv="good.mp4", b_mp4="silent.mp4", c_mp4="good.mp4", D_MP4="good.mp4", e_mp4="good.mp4")
    (d / "c.json").write_text('{"mine": 1}')
    report.write(d / "e.json", report.failure("e.mp4", "old"))
    (d / "sub").mkdir()
    shutil.copy(clips / "good.mp4", d / "sub" / "x.mp4")
    before = {p.name for p in d.iterdir()}
    assert web.post("/folder/check", json={"folder": str(d)}, headers={"origin": "https://evil.example"}).status_code == 403
    for bad in ("", "relative", str(d / "nothing"), str(d / "sub" / "x.mp4")):
        assert web.post("/folder/check", json={"folder": bad}).status_code == 409
    plan = web.post("/folder/check", json={"folder": f'"{d}"'}).json()
    assert {p.name for p in d.iterdir()} == before  # looking changes nothing
    assert [(i["file"], i["status"]) for i in plan["items"]] == [
        ("a.mkv", "ready"), ("a.mp4", "skip"), ("b.mp4", "bad"), ("c.mp4", "skip"), ("D.MP4", "ready"), ("e.mp4", "ready")]
    assert plan["files"] == 3 and plan["bins"] == 9
    assert web.post("/batch", json={**CHOICES, "plan": 1, "files": ALL}).status_code == 409  # not the folder that was shown
    for files in (None, [], "a.mkv", [1], ["../x.mp4"], ["a.mp4"], ["c.mp4"]):  # the last two are not on offer
        assert web.post("/batch", json={**CHOICES, "plan": plan["plan"], "files": files}).status_code == 409
    for bins in (None, "", "0", "21", "2.5", True, "x"):
        assert web.post("/batch", json={**CHOICES, "verdict_bins": bins, "plan": plan["plan"], "files": ALL}).status_code == 409
    assert web.post("/batch", json={**CHOICES, "context": "?", "plan": plan["plan"], "files": ALL}).status_code == 409
    assert web.post("/batch", json={**CHOICES, "plan": plan["plan"], "files": ALL}).status_code == 200
    until(lambda: app.job is None)
    assert {p.name for p in d.iterdir()} == before | {"a.json", "b.json", "D.json"}  # and no temporary files
    assert json.loads((d / "c.json").read_text()) == {"mine": 1}
    assert "no audio" in json.loads((d / "b.json").read_text())["error"]
    j = json.loads((d / "a.json").read_text(encoding="utf-8"))
    assert (j["format"], j["format_version"], j["status"], j["file"]) == ("audiosense-video-report", 1, "ok", "a.mkv")
    v = j["final_verdict"]
    assert v["state"] == "HAZARD" and v["counts"]["YES"] == 1 and v["counts"]["NO"] == 2 and v["alarm_periods"] == []
    assert j["settings"]["policy"] == "shop" and j["settings"]["bins_per_verdict"] == 3 and j["settings"]["verdicts"] == ["x"] and j["transcript"] == "help help help"
    b = j["bins"][1]
    assert (b["start"], b["end"], b["text"], b["loudness_rms"], b["verdict"]["label"]) == (2.0, 4.0, "help", .1, YES)
    assert b["words"][0]["start"] == 2.5 and b["sound_events"][0] == {"label": "Dog", "score": .9}
    assert json.loads((d / "e.json").read_text())["status"] == "ok"  # its own earlier file is replaced
    assert j["settings"]["language_heard"] == "en"
    page = app.hub.page.data
    assert not page["running"] and [i["status"] for i in page["items"]] == ["done", "skip", "error", "skip", "done", "done"]
    assert web.post("/home", json={}).status_code == 200 and app.hub.page.data["type"] == "home"
    app.close()


def test_recordings_and_the_choice_of_files(clips, tmp_path, monkeypatch):
    app, web = make(tmp_path, monkeypatch)
    d = tmp_path / "in"
    (d / "video").mkdir(parents=True)
    shutil.copy(clips / "good.mp4", d / "video" / "x.mp4")
    empty = web.post("/folder/check", json={"folder": str(d)}).json()  # the folder that was searched, and where to look instead
    assert (empty["folder"], empty["items"]) == (str(d), [])
    assert empty["subfolders"] == [{"path": str(d / "video"), "label": "video (1 video)"}]
    assert web.post("/batch", json={**CHOICES, "plan": empty["plan"], "files": []}).status_code == 409
    note = make_plan(d).note
    assert str(d) in note and "video (1 video)" in note
    assert web.get("/policy/shop").text == system_prompt("shop") and web.get("/policy/x").status_code == 404
    ff = lambda *a: subprocess.run(["ffmpeg", "-v", "error", *map(str, a)], check=True)
    for ending in ("wav", "mp3", "m4a", "flac", "ogg", "opus", "aac", "wma"):
        ff("-f", "lavfi", "-i", "sine=d=5", *(["-c:a", "libopus"] if ending == "opus" else []), d / f"{ending}.{ending}")
    ff("-f", "lavfi", "-i", "color=s=64x64", "-frames:v", "1", tmp_path / "c.png")
    ff("-i", d / "mp3.mp3", "-i", tmp_path / "c.png", "-map", "0", "-map", "1", "-c:a", "copy", "-disposition:v", "attached_pic", d / "cover.mp3")
    shutil.copy(d / "aac.aac", d / "wrong.wav")  # the ending lies
    shutil.copy(clips / "sound.mp4", d / "only sound.mp4")
    shutil.copy(clips / "good.mp4", d / "z.mp4")
    shutil.copy(d / "m4a.m4a", d / "z.m4a")
    (d / "broken.wav").write_text("no")
    plan = web.post("/folder/check", json={"folder": str(d)}).json()
    state = {i["file"]: i["status"] for i in plan["items"]}
    assert state.pop("z.m4a") == "skip" and state.pop("broken.wav") == "bad" and set(state.values()) == {"ready"}
    assert state["z.mp4"] == "ready" and plan["subfolders"] == [{"path": str(d / "video"), "label": "video (1 video)"}]
    assert all(4.5 < i["duration"] < 5.6 for i in plan["items"] if i["status"] == "ready")
    chosen = [f for f in state if f != "flac.flac"]
    assert web.post("/batch", json={**CHOICES, "plan": plan["plan"], "files": chosen}).status_code == 200
    until(lambda: app.job is None)
    items = {i["file"]: i for i in app.hub.page.data["items"]}
    assert {f for f, i in items.items() if i["status"] == "done"} == set(chosen)
    assert items["flac.flac"]["detail"] == items["broken.wav"]["detail"] == "not chosen"
    assert not (d / "flac.json").exists() and not (d / "broken.json").exists()
    for f in chosen:
        j = json.loads((d / f).with_suffix(".json").read_text(encoding="utf-8"))
        assert j["file"] == f and j["status"] == "ok" and j["final_verdict"]["counts"]["YES"] == 1 and 4.5 < j["duration_sec"] < 5.6
    app.close()


def test_stopping_a_batch_leaves_no_half_file(clips, tmp_path, monkeypatch):
    app, web = make(tmp_path, monkeypatch)
    d = folder_with(clips, tmp_path / "in", a_mp4="good.mp4", b_mp4="good.mp4", c_mp4="good.mp4")
    ask = LLM.ask

    def stop_in_b(self, *args):
        if app.session.name == "b.mp4":
            app.stop_batch()
        return ask(self, *args)
    monkeypatch.setattr(LLM, "ask", stop_in_b)
    app.check_folder(str(d))
    app.start_batch()
    until(lambda: app.job is None)
    assert sorted(p.name for p in d.iterdir()) == ["a.json", "a.mp4", "b.mp4", "c.mp4"]
    assert [i["status"] for i in app.hub.page.data["items"]] == ["done", "stopped", "stopped"]
    app.close()


def test_a_failing_video_does_not_end_the_batch(clips, tmp_path, monkeypatch):
    app, web = make(tmp_path, monkeypatch)
    d = folder_with(clips, tmp_path / "in", a_mp4="good.mp4", b_mp4="good.mp4")
    analyze = app.analyze
    monkeypatch.setattr(app, "analyze", lambda s, *a, **k: 1 / 0 if s.name == "a.mp4" else analyze(s, *a, **k))
    app.folder_batch(make_plan(d))
    assert "language heard: English" in app.hub.page.data["items"][1]["detail"]  # the settings say auto
    a, b = (json.loads((d / f"{n}.json").read_text(encoding="utf-8")) for n in "ab")
    assert a["status"] == "error" and "ZeroDivisionError" in a["error"] and a["final_verdict"] is None and b["status"] == "ok"
    app.close()


def test_never_over_a_foreign_file(tmp_path):
    p = tmp_path / "a.json"
    for content in ("[1]", "not json", '{"format": "other"}'):
        p.write_text(content)
        with pytest.raises(FileExistsError):
            report.write(p, report.failure("a.mp4", "x"))
        assert p.read_text() == content and len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize("name", ["Βίντεο/περιστατικά", "Vidéos", "videos", ""])
def test_the_folder_dialog_passes_every_name_on(name, tmp_path, monkeypatch):
    call = 'tkinter.filedialog.askdirectory(parent=root, title="Folder with videos or recordings", mustexist=True)'
    assert call in app_module.PICK_FOLDER
    chosen = f"D:/{name}" if name else ""  # empty: cancelled
    monkeypatch.setattr(app_module, "PICK_FOLDER", app_module.PICK_FOLDER.replace(call, ascii(chosen)))
    app = App(Settings(), tmp_path, say=lambda t: None)
    try:
        assert app.pick_folder() == chosen.replace("/", "\\")
    finally:
        app.close()
