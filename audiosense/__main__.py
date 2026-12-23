"""Command line of the hub process."""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .app import App
from .audio import FileReplay, Microphone
from .batch import cost_note, make_plan
from .choices import llm_id
from .config import ASR_ENGINES, BIN_SEC, LOCAL_LLM, MAX_VERDICT_BINS, OPENAI_LLMS, ROOT, SOURCES, Settings, check_verdict_bins, contexts, languages, policy_summary
from .openai_api import api_key
from .server import create_app


def parse_args():
    d = Settings()
    ap = argparse.ArgumentParser(prog="audiosense", description="Live audio hazard monitor.")
    ap.add_argument("source", nargs="?", help="audio or video file to replay in real time, or 'mic'; "
                    "without it, choose a video or a folder in the dashboard")
    ap.add_argument("--batch", type=Path, metavar="FOLDER",
                    help="process every video and recording in the folder, without the dashboard, and write a .json next to each")
    ap.add_argument("--yes", action="store_true", help="with --batch: do not ask before starting, although verdicts may be paid")
    ap.add_argument("--context", choices=contexts(), default=d.context, help="where the audio is from (LLM policy)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="do not open the dashboard")
    ap.add_argument("--start", action="store_true", help="start at once with these options, without the start panel")
    ap.add_argument("--exit-when-done", action="store_true", help="start at once and quit after the file instead of staying up")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed; 1 is real time")
    ap.add_argument("--mic-device", help="input device name or number")
    ap.add_argument("--out", type=Path, default=ROOT / "runs", help="folder for results")
    ap.add_argument("--disable", nargs="*", choices=SOURCES, default=[], help="analyzers to leave out")
    ap.add_argument("--gpu", nargs="*", choices=["auto", *SOURCES], default=["auto"],
                    help="analyzers to run on the GPU. Default: auto, as many as fit. Without names: none")
    ap.add_argument("--gate-on-speech", action="store_true", help="run CLAP and diarization only on speech bins")
    ap.add_argument("--asr", choices=ASR_ENGINES, default=d.asr_engine,
                    help="openai is paid and sends the audio to OpenAI")
    ap.add_argument("--asr-model", default=d.asr_model)
    ap.add_argument("--asr-compute", default=d.asr_compute)
    ap.add_argument("--language", default=d.asr_language, type=str.lower, help="'auto' or a Whisper code such as el")
    ap.add_argument("--ast-model", default=d.ast_model)
    ap.add_argument("--sat-dir", default=d.sat_dir, help="checkout of github.com/RicherMans/SAT")
    ap.add_argument("--llm", choices=["openai", "ollama", "none"],
                    help="default: openai, which is paid and sends the transcript and sound labels to OpenAI; ollama is local")
    ap.add_argument("--llm-model", help=f"default: {OPENAI_LLMS[0]}, or {LOCAL_LLM} with --llm ollama")
    ap.add_argument("--verdict-bins", default=d.verdict_bins, metavar="N",
                    help=f"2 s bins that the verdict model reads, with the current one (1-{MAX_VERDICT_BINS}, default: {d.verdict_bins})")
    ap.add_argument("--alarm-yes", type=int, default=d.alarm_yes, help="live alarm: hazardous bins needed ...")
    ap.add_argument("--alarm-window", type=int, default=d.alarm_window_bins, help="... among this many latest bins")
    a = ap.parse_args()
    if a.batch and (a.source or a.start or a.exit_when_done):
        ap.error("--batch takes a folder and nothing else to play")
    if (a.start or a.exit_when_done) and not a.source:
        ap.error("--start and --exit-when-done need a file or mic")
    if not 1 <= a.alarm_yes <= a.alarm_window:
        ap.error("--alarm-yes must be between 1 and --alarm-window")
    try:
        a.verdict_bins = check_verdict_bins(a.verdict_bins)
    except ValueError as e:
        ap.error(f"--verdict-bins {a.verdict_bins}: {e}")
    if a.language not in languages(a.asr_model):
        ap.error(f"--language {a.language}: not a language of Whisper {a.asr_model}. Use one of: {' '.join(languages(a.asr_model))}")
    if a.asr == "openai" and not api_key():
        ap.error("--asr openai needs the OPENAI_API_KEY environment variable")
    asked, a.notice = a.llm, ""
    if not a.llm:  # a model that is not on OpenAI's list is taken for a local one, never sent to a paid service
        a.llm = d.llm_backend if (a.llm_model or OPENAI_LLMS[0]) in OPENAI_LLMS else "ollama"
    if a.llm == "openai" and not api_key():
        missing = (f"The verdict model {a.llm_model or OPENAI_LLMS[0]} needs the OPENAI_API_KEY environment variable, "
                   "which this program does not see.")
        if asked or a.llm_model or a.start or a.exit_when_done or a.batch:
            ap.error(f"{missing} Use --llm ollama for a local model.")
        a.llm = "ollama"  # only preselected: the viewer still has to press Start
        a.notice = f"{missing} The local model {LOCAL_LLM} is selected instead."
    if "auto" in a.gpu and len(a.gpu) > 1:
        ap.error("--gpu takes auto or names, not both")
    if a.speed <= 0:
        ap.error("--speed must be positive")
    if a.source and a.source != "mic" and not Path(a.source).is_file():
        ap.error(f"no such file: {a.source}")
    s = Settings(context=a.context, disabled=a.disable, gate_on_speech=a.gate_on_speech, asr_engine=a.asr, asr_model=a.asr_model,
                 asr_compute=a.asr_compute, asr_language=a.language, ast_model=a.ast_model,
                 sat_dir=str(Path(a.sat_dir).resolve()), llm_backend=a.llm, verdict_bins=a.verdict_bins, alarm_yes=a.alarm_yes, alarm_window_bins=a.alarm_window,
                 llm_model=a.llm_model or (OPENAI_LLMS[0] if a.llm == "openai" else LOCAL_LLM))
    s.gpu = ",".join(a.gpu) or "off"
    return a, s


def run_batch(app: App, folder: Path, yes: bool) -> int:
    """Without the dashboard. Returns the exit code."""
    try:
        plan = make_plan(folder.resolve())
    except ValueError as e:
        sys.exit(str(e))
    if not plan.items:
        sys.exit(plan.note)
    shown = plan.shown()
    for i in shown["items"]:
        note = {"bad": "error entry: ", "skip": "SKIPPED: "}.get(i["status"], "") + i["detail"]
        print(f"  {i['file']}  {i['duration']:.0f} s" + (f"  ({note})" if note else ""))
    if plan.note:
        print(plan.note)
    policy, bins = policy_summary(app.settings.context), app.settings.verdict_bins
    print(f"Policy: {policy['name']} ({policy['short']}). Bins per verdict: {bins} ({bins * BIN_SEC:g} s).")
    if bins < policy["looks_back_bins"]:
        print(f"NOTE: this policy looks further back; it needs --verdict-bins {policy['looks_back_bins']}.")
    print(f"{shown['files']} files, {shown['duration'] / 60:.1f} minutes. Verdicts: {llm_id(app.settings)}. "
          f"Cost: {cost_note(shown, app.settings)}.", flush=True)
    if not yes:
        try:
            if input("Start? [y/N] ").strip().lower() not in ("y", "yes"):
                return 1
        except (EOFError, KeyboardInterrupt):
            sys.exit("Not started. Use --yes to start without the question.")
    app.folder_batch(plan)
    return 0 if all(i.status in ("done", "skip") for i in plan.items) else 1


def main():
    args, settings = parse_args()
    if args.batch:
        app = App(settings, args.out)
        try:
            code = run_batch(app, args.batch, args.yes)
        finally:
            app.close()
        sys.exit(code)

    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            sys.exit(f"Port {args.port} is in use; choose another with --port.")
    app = App(settings, args.out, args.notice)
    server = uvicorn.Server(uvicorn.Config(create_app(app, args.port), host="127.0.0.1", port=args.port,
                                           log_level="warning", timeout_graceful_shutdown=3))
    if args.source == "mic":
        app.open(Microphone(args.mic_device), "microphone")
    elif args.source:
        app.open(FileReplay(Path(args.source), args.speed), Path(args.source).name, Path(args.source))
    else:
        app.show_home()
    if args.start or args.exit_when_done:
        app.start()
    if args.exit_when_done:
        def leave(job=app.job):
            job.join()
            server.should_exit = True
        threading.Thread(target=leave, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"Dashboard: {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
