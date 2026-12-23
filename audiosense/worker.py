"""Worker process: runs the analyzers of one conda environment."""
from __future__ import annotations

import argparse
import importlib
import signal
import sys
import time

from .analyzers.base import EOS, New
from .bus import WorkerBus
from .config import WORKERS, Settings

ANALYZERS = {
    "ast": ("ast", "SoundTagger"), "asr": ("asr", "SpeechRecognizer"), "pitch": ("pitch", "PitchTracker"),
    "rate": ("rate", "SpeakingRate"), "clap": ("clap", "EmotionTagger"),
    "diarization": ("diarization", "SpeakerTurns"),
}
HUB_TIMEOUT_SEC = 30.0


def main():
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the hub, which still wants the last results
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=list(WORKERS), required=True)
    ap.add_argument("--pub-port", type=int, required=True)
    ap.add_argument("--pull-port", type=int, required=True)
    ap.add_argument("--settings", required=True)
    args = ap.parse_args()

    settings = Settings.load(args.settings)
    bus = WorkerBus(args.pub_port, args.pull_port)
    analyzers = []
    for source in WORKERS[args.env]:
        if source in settings.disabled:
            continue
        module, cls = ANALYZERS[source]
        if source == "asr" and settings.asr_engine == "openai":
            module, cls = "openai_asr", "OpenAITranscriber"
        analyzer = getattr(importlib.import_module(f".analyzers.{module}", __package__), cls)(settings, bus.send)
        analyzers.append(analyzer)

    # One at a time: heavy imports are not thread safe and loading peaks in RAM.
    pending = list(analyzers)
    last_message = time.monotonic()
    while True:
        if pending and all(a.load_finished.is_set() for a in analyzers if a not in pending):
            pending.pop(0).start()
        message = bus.receive(200)
        if message is None:
            if time.monotonic() - last_message > HUB_TIMEOUT_SEC:
                sys.exit("Hub is gone.")
            continue
        last_message = time.monotonic()
        if message[0] == "audio":
            for a in analyzers:
                if a.is_alive() or a in pending:  # one that failed to load would only pile it up
                    a.inbox.put(message[2])
        else:
            control = message[1]
            if control["type"] == "stop" and control.get("env") in (None, args.env):
                return
            if control["type"] == "new":
                for a in analyzers:
                    a.wanted = control["stream"]
                    a.inbox.put(New(control["stream"], Settings(**control["settings"])))
            if control["type"] == "end":
                for a in analyzers:
                    a.inbox.put(EOS)
            elif control["type"] == "speech":
                for a in analyzers:
                    if hasattr(a, "set_speech"):
                        a.set_speech(control["stream"], control["bin"], control["speech"])


if __name__ == "__main__":
    main()
