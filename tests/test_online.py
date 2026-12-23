"""Real models on a sentence that is cut off: results must be there without its end, a pause or the end of the stream."""
import subprocess
import sys
import time

import numpy as np
import pytest

from audiosense.analyzers.asr import SpeechRecognizer
from audiosense.analyzers.ast import SoundTagger
from audiosense.audio import _read_soundfile, rechunk
from audiosense.config import Settings

SENTENCE = "Good afternoon everybody and please listen because the train to the northern harbour will leave from"


@pytest.fixture(scope="module")
def cut_sentence(tmp_path_factory):
    if sys.platform != "win32":
        pytest.skip("uses the Windows speech voice")
    wav = tmp_path_factory.mktemp("tts") / "s.wav"
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.SetOutputToWaveFile('{wav}'); $s.Speak('{SENTENCE}'); $s.Dispose()"], check=True)
    pcm = np.concatenate(list(_read_soundfile(wav)))
    return pcm[: int(3.6 * 16000)]  # the voice is still speaking here


def feed(cls, pcm, enough, **settings):
    """Feeds the audio and then nothing: no end-of-stream signal. Returns what came out."""
    out = []
    s = Settings(**settings)
    s.devices = dict.fromkeys(s.devices, "cpu")
    analyzer = cls(s, lambda **m: out.append(m))
    analyzer.start()
    for block in rechunk([pcm]):
        analyzer.inbox.put(block)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and not enough(out):
        time.sleep(0.05)
    return out


def test_words_come_before_the_sentence_ends(cut_sentence):
    out = [m for m in feed(SpeechRecognizer, cut_sentence, lambda o: sum(m["kind"] == "asr" for m in o) >= 3,
                           asr_model="tiny", asr_language="en") if m["kind"] == "asr"]
    assert [m["audio_until"] for m in out] == [1.0, 2.0, 3.0]  # a decode for every second of audio
    said = lambda m: " ".join(w["word"].strip().lower() for w in m["tentative"])
    assert "good" in said(out[0]) or "good" in said(out[1])  # provisional words within two seconds
    assert any(m["final"] for m in out)  # and confirmed ones, still inside the sentence
    assert all(w["end"] <= m["audio_until"] + 0.1 for m in out for w in m["tentative"] + m["final"])


def test_sound_tags_come_every_half_second(cut_sentence):
    out = [m for m in feed(SoundTagger, cut_sentence, lambda o: sum(m["kind"] in ("partial", "result") for m in o) >= 7)
           if m["kind"] in ("partial", "result")]
    assert [m["audio_until"] for m in out] == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    assert [m["kind"] for m in out] == ["partial"] * 3 + ["result"] + ["partial"] * 3
    assert any("Speech" in t for t in out[1]["data"]["top3"])  # speech recognized long before the sentence ends
