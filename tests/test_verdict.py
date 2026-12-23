"""No failure may ever look like "no hazard"."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from audiosense.config import BLOCK_SAMPLES, PACKAGE, Settings, contexts, policy_summary, system_prompt
from audiosense.results import srt_time
from audiosense.session import Session
from audiosense.verdict import (ALARM, CANNOT_JUDGE, LLM, NO, NO_ALARM, UNKNOWN, UNSURE, YES, live_alarm, parse, session_state,
                               unheard_quotes, unheard_sounds, user_message)


def client(answer):
    def create(**_):
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def ask(answer, **kw):
    return LLM(Settings(), client(answer)).ask(["0-2s: Dog"], **kw)


def test_failures_are_unknown():
    assert ask(ConnectionError("refused")).label == UNKNOWN
    assert "refused" in ask(ConnectionError("refused")).text
    assert ask("").label == ask(None).label == UNKNOWN
    assert ask("I cannot tell").label == UNSURE
    assert ask("NO - calm").label == NO


def test_no_is_not_trusted_without_sound_tags():
    assert ask("NO - calm", gap="Sound tags missing").label == UNKNOWN
    assert ask("YES - gunshot", gap="Sound tags missing").label == YES


@pytest.mark.parametrize("text,label", [("YES - x", YES), ("**NO** - x", NO), ("no.", NO), ("Not sure", UNSURE), ("", UNKNOWN)])
def test_parse(text, label):
    assert parse(text) == label


def test_session_state():
    assert session_state([], 0.1)["state"] == "UNKNOWN"
    assert session_state([UNKNOWN] * 9, 0.1)["state"] == "UNKNOWN"
    assert session_state([NO] * 7 + [UNKNOWN] * 3, 0.1)["state"] == "UNKNOWN"  # too much was missed
    assert session_state([NO] * 9 + [UNKNOWN], 0.1)["state"] == "NO_HAZARD"
    assert session_state([NO] * 9 + [YES], 0.1)["state"] == "HAZARD"
    assert session_state([NO] * 7 + [UNSURE] * 3, 0.1)["state"] == "UNKNOWN"  # unsure is not an all-clear
    assert session_state([NO] * 9 + [YES], 0.15)["state"] == "NO_HAZARD"


def test_invented_quotes_are_found():
    lines = ["0-2s: Please don't shoot [LOUD] | Dog"]
    assert unheard_quotes("YES - ASR: “don’t move”; impact", lines) == ["don’t move"]
    assert unheard_quotes('YES - ASR: "don\'t shoot"', lines) == []
    assert unheard_quotes("YES - ASR: 'I have a gun' heard", lines) == ["I have a gun"]
    assert unheard_quotes("YES - it's loud and doesn't stop", lines) == []


def test_every_context_has_a_policy():
    assert {"shop", "military", "street"} <= set(contexts())
    assert all(len(system_prompt(c)) > 500 for c in contexts())
    assert "Timeline (rolling window):\n- 0-2s: Dog\n" in user_message(["0-2s: Dog"])


@pytest.mark.parametrize("context", contexts())
def test_every_policy_has_a_reviewed_summary(context):
    """If this fails after a change of the prompt: read the summary again, correct it, then store the new hash."""
    path = PACKAGE / "prompts" / f"{context}.summary.json"
    assert path.exists(), f"write {path.name}"
    assert json.loads(path.read_text(encoding="utf-8"))["reviewed_prompt"] == hashlib.sha256(system_prompt(context).encode()).hexdigest()
    p = policy_summary(context)
    assert p["short"] and 4 <= len(p["points"]) <= 7 and all(title and text for title, text in p["points"])
    assert {"Meant for", "Hazard", "Not a hazard", "Counts most"} <= {title for title, _ in p["points"]}
    assert not any("[" in text for _, text in p["points"])  # no tags
    assert not any(text in system_prompt(context) for _, text in p["points"])  # nothing of it goes to the model


def test_srt_time():
    assert srt_time(3661.9996) == "01:01:02,000"


class Bus:
    def send_audio(self, *a): pass
    def send_control(self, **m): pass


def session(tmp_path, answer):
    s = Settings(disabled=["asr", "clap", "diarization", "pitch", "rate"])
    return Session(s, "x.wav", tmp_path, Bus(), lambda m: None, LLM(s, client(answer)))


def test_dead_llm_gives_unknown_session_and_files(tmp_path):
    s = session(tmp_path, TimeoutError("slow"))
    s.go_live()
    for _ in range(40):  # 4 s of audio
        s.push_audio(np.zeros(BLOCK_SAMPLES, np.float32))
    for k in range(2):
        s.handle({"kind": "result", "source": "ast", "bin": k, "status": "ok", "audio_until": 2.0 * k + 2,
                  "proc_ms": 1, "data": {"top3": ["Dog", "Cat", "Bird"]}})
    s.end_audio()
    s.tick()
    s.judge_loop()
    s.finish()
    assert json.loads((tmp_path / "session.json").read_text())["session"]["state"] == "UNKNOWN"
    assert "UNKNOWN - LLM call failed" in (tmp_path / "captions.srt").read_text()
    rows = (tmp_path / "summary.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(rows) == 3 and ",0.0,,," not in rows[1]


def test_result_about_unheard_audio_is_rejected(tmp_path):
    s = session(tmp_path, "NO - calm")
    s.go_live()
    s.push_audio(np.zeros(BLOCK_SAMPLES, np.float32))
    s.handle({"kind": "result", "source": "ast", "bin": 0, "status": "ok", "audio_until": 2.0, "proc_ms": 1,
              "data": {"top3": ["Dog", "Cat", "Bird"]}})
    assert s.violations == 1 and "ast" not in s.fusion.bin(0).status


def test_other_sites_cannot_listen(tmp_path):
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from audiosense.server import Hub, create_app
    hub = Hub()
    hub.show(session(tmp_path, "NO - calm"))
    web = TestClient(create_app(SimpleNamespace(hub=hub), 8765), base_url="http://127.0.0.1:8765")
    with web.websocket_connect("ws://127.0.0.1:8765/ws", headers={"origin": "http://127.0.0.1:8765"}) as ws:
        assert ws.receive_json()["type"] == "snapshot"
    for headers in ({"origin": "https://evil.example"}, {}):
        with pytest.raises(WebSocketDisconnect), web.websocket_connect("ws://127.0.0.1:8765/ws", headers=headers) as ws:
            ws.receive_json()
    assert web.get("/", headers={"host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("seconds,bins", [(0.5, 0), (1.0, 1), (2.0, 1), (2.9, 1), (3.0, 2), (4.0, 2), (62.06, 31)])
def test_short_remainder_is_not_a_bin(tmp_path, seconds, bins):
    s = session(tmp_path, "NO - calm")
    s.samples = int(seconds * 16000)
    s.end_audio()
    assert s.last_bin == bins - 1


HEARD = ["0-2s: Speech [LOUD] | Radio", "2-4s: Please Don\u2019t [LOUD][M] | Radio", "4-6s: don\u2019t shoot, me! [high_agitation,raised_voice] | Slap, smack"]
WORDS = "Please Don\u2019t shoot, me!"


@pytest.mark.parametrize("said", ["YES", "NO"])
def test_invented_quote_makes_the_bin_unsure(said):
    v = LLM(Settings(), client(f'{said} - ASR: "I have a gun"; loud')).ask(HEARD, "", WORDS)
    assert (v.label, v.answer, v.unheard) == (UNSURE, said, ["I have a gun"])


@pytest.mark.parametrize("quote", ["DON'T SHOOT ME", "don\u2018t shoot", "please don't shoot me.", "Please ... shoot", "high agitation"])
def test_real_quote_keeps_the_label(quote):  # case, punctuation, apostrophes, and words split between two bins
    v = LLM(Settings(), client(f"YES - ASR: \u201c{quote}\u201d")).ask(HEARD, "", WORDS)
    assert (v.label, v.unheard) == (YES, [])


def test_part_of_a_word_is_not_a_quote():
    assert unheard_quotes('YES - "gun"', ["0-2s: we have begun"]) == ["gun"]


def test_missing_evidence_comes_before_the_quote_rule():
    v = LLM(Settings(), client('NO - "all good"')).ask(HEARD, "Sound tags missing", WORDS)
    assert (v.label, v.answer, v.unheard) == (UNKNOWN, NO, ["all good"])


def test_invented_sounds_only_warn():
    v = LLM(Settings(), client("YES - AST: Gunshot; impact cluster + glass, without explosion")).ask(HEARD, "", WORDS)
    assert (v.label, v.unheard_sounds) == (YES, ["gunshot", "glass"])  # the slap supports the impact
    assert unheard_sounds("YES - screaming", ["0-2s: Yell | Dog"]) == []


def alarm(labels):
    """One verdict per 2 s bin, at the end of the bin."""
    return alarm_at([(2 * k + 2, k, label) for k, label in enumerate(labels)])


def alarm_at(changes):
    a = live_alarm(changes, needed=2, window=5)
    return a["state"], [(x["start"], x["end"]) for x in a["alarms"]]


def test_live_alarm():
    assert alarm([]) == (CANNOT_JUDGE, [])
    assert alarm([NO, NO, YES]) == (NO_ALARM, [])  # one alone
    assert alarm([YES, NO, NO, NO, YES]) == (ALARM, [(10, None)])
    assert alarm([YES, NO, NO, NO, NO, YES]) == (NO_ALARM, [])  # too far apart
    assert alarm([YES, YES, NO, NO, NO, NO]) == (NO_ALARM, [(4, 12)])  # cleared
    assert alarm([YES, YES] + [NO] * 5 + [YES, YES]) == (ALARM, [(4, 12), (18, None)])
    assert alarm([YES, UNSURE, UNSURE, UNSURE, UNKNOWN]) == (CANNOT_JUDGE, [])  # they do not count as YES
    assert alarm([NO, UNKNOWN, UNKNOWN, UNKNOWN, NO])[0] == CANNOT_JUDGE


def test_alarm_after_thirty_quiet_minutes():
    labels = [NO] * 900 + [YES, YES]
    assert alarm(labels) == (ALARM, [(1804, None)])
    assert session_state(labels, 0.1)["state"] == "NO_HAZARD"  # the paper's rule alone would stay silent


def test_revised_verdict_never_moves_an_alarm_back():
    first = [(2, 0, YES), (4, 1, NO), (6, 2, NO)]
    assert alarm_at(first) == (NO_ALARM, [])
    assert alarm_at(first + [(6.5, 1, YES)]) == (ALARM, [(6.5, None)])  # not from 4
    assert alarm_at(first + [(6.5, 1, YES), (7, 0, NO)]) == (NO_ALARM, [(6.5, 7)])
    assert alarm_at([(2 * k + 2, k, NO if k else YES) for k in range(7)] + [(15, 1, YES)]) == (NO_ALARM, [])  # long past
