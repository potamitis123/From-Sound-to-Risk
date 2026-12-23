"""The language menu, and detection that starts afresh with every video."""
from types import SimpleNamespace

import numpy as np
import pytest

from audiosense.__main__ import parse_args
from audiosense.analyzers.asr import LanguageVotes, SpeechRecognizer
from audiosense.analyzers.base import EOS, STOP, New
from audiosense.audio import rechunk
from audiosense.choices import list_choices
from audiosense.config import LANGUAGES, Settings, languages


def test_the_menu_is_what_whisper_accepts():
    from faster_whisper.tokenizer import _LANGUAGE_CODES
    assert set(LANGUAGES) == {"auto", *_LANGUAGE_CODES} and len(set(LANGUAGES.values())) == 101
    menu = list_choices(Settings())["language"]
    assert [o["label"] for o in menu[:3]] == ["Auto (detect)", "English", "Greek"]
    rest = [o["label"] for o in menu[3:]]
    assert len(rest) == 98 and rest == sorted(rest)
    assert "yue" in languages("large-v3") and "yue" not in languages("tiny")


@pytest.mark.parametrize("code,ok", [("auto", True), ("EL", True), ("yue", True), ("greek", False), ("xx", False)])
def test_language_option(monkeypatch, capsys, code, ok):
    monkeypatch.setattr("sys.argv", ["run.py", "--llm", "none", "--language", code])
    if ok:
        assert parse_args()[1].asr_language == code.lower()
    else:
        with pytest.raises(SystemExit):
            parse_args()
        assert "Use one of: auto en el" in capsys.readouterr().err


def test_auto_detects_every_video_for_itself():
    asked, out = [], []

    class Model:
        def transcribe(self, pcm, language=None, **_):
            spoken = "el" if pcm[-1] < 0.15 else "tr"  # the level of the audio stands for its language
            asked.append((spoken, language))
            words = [SimpleNamespace(word=" x", start=0.1, end=0.3, probability=1.0)]
            return [SimpleNamespace(words=words)], SimpleNamespace(language=language or spoken, all_language_probs=[(spoken, 0.99)], duration_after_vad=3.0)

    class Recognizer(SpeechRecognizer):
        def load(self):
            self.model = Model()
            self.reset()
    a = Recognizer(Settings(), lambda **m: out.append(m))
    for stream, level, language in ((1, 0.1, "auto"), (2, 0.2, "auto"), (3, 0.2, "de"), (4, 0.1, "auto")):
        a.inbox.put(New(stream, Settings(asr_language=language)))
        for block in rechunk([np.full(6 * 16000, level, np.float32)]):
            a.inbox.put(block)
        a.inbox.put(EOS)
    a.inbox.put(STOP)
    a.start()
    a.join(20)
    heard = {n: {m["language"] for m in out if m["kind"] == "asr" and m["stream"] == n} for n in (1, 2, 3, 4)}
    assert heard == {1: {"el"}, 2: {"tr"}, 3: {"de"}, 4: {"el"}}
    assert asked[0] == ("el", None) and ("tr", None) in asked and ("tr", "el") not in asked


SEC = 16000


class Speaker:
    """Every second is one word. guesses: what one decode after the other takes for the language."""

    def __init__(self, guesses, silent=()):
        self.guesses, self.silent, self.calls = guesses, silent, []

    def transcribe(self, pcm, language=None, **_):
        t0, t1 = float(pcm[0]), float(pcm[-1])  # the level is the time
        seconds = [n for n in range(int(t0), int(t1) + 1) if n + .1 >= t0 - .01 and n + .9 <= t1 + .01]
        self.calls.append((language, seconds[0] if seconds else None, len(seconds)))
        probs = None
        if language is None:
            probs = self.guesses[min(seconds[-1], len(self.guesses) - 1)] if seconds else {"en": 1.0}
            language = max(probs, key=probs.get)
        words = [SimpleNamespace(word=f" {language}{n}", start=n + .1 - t0, end=n + .9 - t0, probability=1.0)
                 for n in seconds if n not in self.silent]
        return ([SimpleNamespace(words=words)] if words else []), SimpleNamespace(
            language=language, all_language_probs=list(probs.items()) if probs else None, duration_after_vad=float(len(seconds)))


def listen(model, seconds, language="auto"):
    out = []
    a = SpeechRecognizer(Settings(asr_language=language), lambda **m: out.append(m))
    a.model = model
    a.reset()
    for block in rechunk([np.arange(seconds * SEC, dtype=np.float32) / SEC]):
        a.received += len(block)
        a.on_audio(block)
    a.on_end()
    return [m for m in out if m["kind"] == "asr"], [w["word"].strip() for m in out if m["kind"] == "asr" for w in m["final"]]


EN, FR, RO = {"en": .9, "fr": .05}, {"fr": .5, "en": .4}, {"ro": .5, "en": .45}


def test_wrong_guesses_at_the_start_are_corrected():
    model = Speaker([FR, RO, EN, FR, EN])
    out, words = listen(model, 20)
    assert words == [f"en{n}" for n in range(20)]  # each word once, and none in another language
    settled = next(i for i, m in enumerate(out) if m["language_sure"])
    assert all(not m["final"] and m["settled"] == 0 for m in out[:settled])  # nothing is final before
    assert out[settled - 1]["tentative"] and out[-1]["language"] == "en" and out[-1]["settled"] == 20
    assert {m["language"] for m in out[settled:]} == {"en"}
    assert all(m["audio_until"] == i + 1 for i, m in enumerate(out[:20]))  # nothing was looked at ahead of time
    last_vote = max(i for i, c in enumerate(model.calls) if c[0] is None)
    assert sum(size > 1 and first == 0 for _, first, size in model.calls[last_vote + 1:last_vote + 3]) >= 1  # the audio so far, again


def test_a_clear_language_gives_the_same_as_a_fixed_one():
    auto, fixed = Speaker([EN]), Speaker([EN])
    (a, words), (b, same) = listen(auto, 30), listen(fixed, 30, "en")
    assert words == same == [f"en{n}" for n in range(30)]
    assert [c[1:] for c in auto.calls] == [c[1:] for c in fixed.calls]  # no extra decode
    assert {c[0] for c in fixed.calls} == {"en"} and all(m["language_sure"] for m in b)


def test_an_unclear_language_is_marked_and_does_not_wait_for_ever():
    out, words = listen(Speaker([{"ja": .3, "ko": .25, "zh": .2}]), 90)
    assert words == [f"ja{n}" for n in range(90)]
    assert not any(m["language_sure"] for m in out) and out[-1]["language"] == "ja"
    first = next(m for m in out if m["final"])
    assert 60 < first["audio_until"] < 63


def test_late_certainty_replaces_an_unclear_start():
    out, words = listen(Speaker([{"ja": .3, "ko": .25}] * 65 + [{"en": .98}]), 150)
    assert out[-1]["language"] == "en" and out[-1]["language_sure"] and words[-1] == "en149" and "ja5" in words
    assert len([1 for a, b in zip(out, out[1:]) if a["language"] != b["language"]]) == 1


def test_noise_without_words_is_no_evidence():
    out, words = listen(Speaker([{"ja": .9}] * 40 + [EN], silent=range(40)), 60)
    assert words == [f"en{n}" for n in range(40, 60)] and out[-1]["language_sure"]
    assert not listen(Speaker([{"ja": .9}], silent=range(40)), 40)[1]


def test_votes():
    v = LanguageVotes()
    assert v.best is None and not v.clear
    assert not v.plus({"en": .99}, 3).clear  # one short decode is not enough
    assert v.plus({"en": .99}, 3).plus({"en": .9}, 9).clear
    assert not v.plus({"nn": .4, "no": .35}, 50).clear
