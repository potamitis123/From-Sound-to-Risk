"""A bin is judged again when its words were corrected after the verdict."""
import csv
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_verdict import Bus

from audiosense.config import BLOCK_SAMPLES, Settings, system_prompt
from audiosense.session import Session
from audiosense.verdict import LLM, NO, YES


def word(text, start, end):
    return {"word": text, "start": start, "end": end}


class Run:
    """A replayed file with sound tags and words; the model says YES when it reads "shoot" in the bin it judges."""

    def __init__(self, path, **settings):
        self.asked, self.sent, self.fail = [], [], False
        s = Settings(disabled=["clap", "diarization", "pitch", "rate"], **settings)
        api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.answer)))
        self.path = path
        self.s = Session(s, "x.wav", path, Bus(), lambda m: self.sent.append(json.loads(m)) if isinstance(m, str) else None,
                         LLM(s, api))
        self.s.media = "/media"
        self.s.go_live()
        threading.Thread(target=self.s.judge_loop, daemon=True).start()

    def answer(self, messages, **_):
        lines = [x for x in messages[1]["content"].splitlines() if x.startswith("- ")]
        self.asked.append(lines)
        self.last_request = messages
        if self.fail:
            raise ConnectionError("refused")
        text = "YES - threat" if "shoot" in lines[-1] else "NO - calm"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    def hear(self, k):
        """The audio and sound tags of a bin."""
        for _ in range(int(2 * 16000 / BLOCK_SAMPLES)):
            self.s.push_audio(np.zeros(BLOCK_SAMPLES, np.float32))
        self.s.handle({"kind": "result", "source": "ast", "bin": k, "status": "ok", "audio_until": 2.0 * k + 2,
                       "proc_ms": 1, "data": {"top3": ["Speech", "Dog", "Cat"]}})

    def words(self, final=(), tentative=(), settled=0.0):
        now = self.s.samples / 16000
        self.s.handle({"kind": "asr", "source": "asr", "final": list(final), "tentative": list(tentative), "language": "en",
                       "audio_until": now, "settled": settled, "proc_ms": 1})

    def wait(self, calls):
        end = time.monotonic() + 5
        while self.s.answers < calls and time.monotonic() < end:
            time.sleep(0.01)
        time.sleep(0.1)  # time for a call that should not come
        assert self.s.answers == len(self.asked) == calls

    def finish(self):
        self.s.end_audio()
        self.s.tick()
        assert self.s.judged.wait(5)
        self.s.finish()
        return json.loads((self.path / "session.json").read_text())


@pytest.fixture
def run(tmp_path):
    r = Run(tmp_path)
    r.hear(0)
    r.words(tentative=[word("please", .2, .6), word("don't", .7, 1.), word("suit", 1., 1.4)])
    r.wait(1)
    return r


FINAL = [word("Please", .2, .6), word("don't", .7, 1.), word("shoot", 1., 1.4)]


def test_corrected_words_turn_no_into_yes(run):
    r = run
    r.hear(1)
    r.words(final=FINAL, settled=2.0)
    r.wait(3)
    assert [len(lines) for lines in r.asked] == [1, 2, 1]  # the new bin first; no later bin in the repeat
    v = r.s.verdicts[0]
    assert (v["label"], v["revised_at"], v["first"]["label"], v["first"]["decided_at"]) == (YES, 4.0, NO, 2.0)
    out = r.finish()
    assert out["session"]["counts"] == {"YES": 1, "NO": 1, "UNSURE": 0, "UNKNOWN": 0}
    assert out["session"]["state"] == "HAZARD" and out["verdicts"][0]["first"]["label"] == NO
    row = next(csv.DictReader((r.path / "summary.csv").open(encoding="utf-8-sig")))
    assert (row["comments"], row["first_verdict"], row["revised_at"]) == ("YES - threat", "NO - calm", "4.0")


def test_the_replay_shows_the_first_verdict_until_the_revision(run):
    r = run
    r.hear(1)
    r.words(final=FINAL, settled=2.0)  # bin 0 is revised at 4 s
    r.wait(3)
    r.hear(2)
    r.words(settled=4.0)
    r.wait(4)
    r.finish()
    seen = [(m["at"], m["session"]["counts"]["YES"]) for m in r.sent if m["type"] in ("row", "session") and "session" in m]
    assert all(yes == (at >= 4) for at, yes in seen if at != 4.0) and (2.0, 0) in seen and (4.0, 1) in seen


def test_a_late_first_verdict_does_not_show_a_revision_early(run):
    s = run.s
    run.hear(1)
    with s.lock:  # bin 0 revised at 9 s, before the verdict of bin 1 is in
        s.changes.append((9.0, 0, {**s.verdicts[0], "label": YES}))
    run.sent.clear()
    run.words()
    run.wait(2)
    seen = [(m["at"], m["session"]["bins"], m["session"]["counts"]["YES"]) for m in run.sent if "session" in m]
    assert seen == [(4.0, 2, 0), (9.0, 2, 1)]


def test_many_corrections_are_one_call(run):
    r = run
    for text in ("sit", "sheet", "chute", "shoot"):
        r.words(tentative=[word("don't", .7, 1.), word(text, 1., 1.4)], settled=.5)
    r.wait(1)  # still open
    r.words(final=FINAL, settled=2.0)
    r.wait(2)
    r.words(settled=2.0)
    r.wait(2)
    assert r.s.verdicts[0]["label"] == YES


def test_cosmetic_change_is_no_call(run):
    run.words(final=[word("Please,", .2, .6), word("don\u2019t", .7, 1.), word("Suit!", 1., 1.4)], settled=2.0)
    run.finish()
    assert len(run.asked) == 1 and "first" not in run.s.verdicts[0]


def test_failed_repeat_keeps_the_first_verdict(run):
    run.fail = True
    run.words(final=FINAL, settled=2.0)
    run.wait(2)
    v = run.finish()["verdicts"][0]
    assert v["label"] == NO and v["text"] == "NO - calm" and "refused" in v["revision_failed"] and "first" not in v


def test_words_corrected_at_the_very_end_are_judged(run):
    run.s.end_audio()
    run.words(final=FINAL, settled=2.0)
    run.s.tick()
    assert run.s.judged.wait(5) and run.s.verdicts[0]["label"] == YES


@pytest.mark.parametrize("settings, bins", [({}, 5), ({"verdict_bins": 1}, 1), ({"verdict_bins": 20}, 20)])
def test_how_many_bins_a_verdict_reads(tmp_path, settings, bins):
    run = Run(tmp_path, **settings)
    for k in range(23):
        run.hear(k)
        run.words([word(f"w{k}", 2 * k + .5, 2 * k + .9)], settled=2 * k + 2)
    run.wait(23)
    line = [f"- {2 * k}-{2 * k + 2}s: w{k} | Dog | Cat" for k in range(23)]
    assert run.asked == [line[max(0, k + 1 - bins):k + 1] for k in range(23)]
    if bins == 5:  # the whole request as it was when the number was fixed
        assert run.last_request == [{"role": "system", "content": system_prompt("shop")}, {"role": "user", "content":
            "You are an audio surveillance agent. Audio classes and speech has been transcribed in labels together with argument "
            "and agitation/emotional flags.\nYou need to decide if there is a hazardous or life threatening situation.\n"
            "Timeline (rolling window):\n- 36-38s: w18 | Dog | Cat\n- 38-40s: w19 | Dog | Cat\n- 40-42s: w20 | Dog | Cat\n"
            "- 42-44s: w21 | Dog | Cat\n- 44-46s: w22 | Dog | Cat\n\n"
            "Be brief. Reply strictly as: YES - <why>  or  NO - <why>. Keep under 25 words."}]
