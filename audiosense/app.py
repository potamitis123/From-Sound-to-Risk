"""Runs videos, one at a time: from the command line, dropped on the dashboard, or a whole folder.

The analyzer processes and their models stay loaded from one video to the next.
"""
from __future__ import annotations

import copy
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from . import gpu
from .audio import FileReplay
from .batch import DONE, ERROR, READY, BAD, RUNNING, SKIP, STOPPED, Item, Plan, cost_note, make_plan
from .bus import HubBus
from .choices import apply_choices, list_choices, llm_id
from .config import LANGUAGES, SAMPLE_RATE, WORKERS, Settings, policy_summary
from .envs import start_python
from .media import check_video
from .report import failure, report, write
from .server import Hub, Page
from .session import Session
from .verdict import LLM

LOAD_TIMEOUT_SEC = 240
STALL_SEC = 60  # after the end of the audio: give up if nothing is finished for this long
NAMES = {"asr": "speech", "pitch": "pitch", "ast": "sound events", "diarization": "speakers", "clap": "emotion", "rate": "speaking rate"}

PICK_FOLDER = """
import tkinter, tkinter.filedialog
root = tkinter.Tk(); root.withdraw(); root.attributes("-topmost", True)
print(tkinter.filedialog.askdirectory(parent=root, title="Folder with videos or recordings", mustexist=True))
"""


class Workers:
    """One worker process per environment. They are started in turn, and again if one has died."""

    def __init__(self, bus: HubBus):
        self.bus = bus
        self.processes: dict[str, subprocess.Popen] = {}
        self.engine = ""  # the speech engine that is loaded
        self.placed: tuple = ()  # what the placement was made for
        self.on_gpu: list[str] = []
        self.launched: dict[str, dict[str, str]] = {}  # by environment: the devices its process was started with
        self.placement = ""
        self.states: dict[str, dict] = {}  # by source, since its process started
        self.stopping = threading.Event()

    def note(self, m: dict) -> None:
        if m["kind"] == "status" and m["state"] in ("loading", "ready", "failed"):
            self.states[m["source"]] = {"state": m["state"], "detail": m["detail"], "device": m.get("device", "")}

    def _alive(self, env: str) -> bool:
        return env in self.processes and self.processes[env].poll() is None

    def place(self, settings: Settings) -> str:
        """Choose which models run on the GPU. Returns a warning, or "".

        It is chosen anew only when the choices change, so that models stay where they are between two videos.
        """
        llm, held = gpu.llm_mb(settings)
        wish = (settings.gpu, settings.asr_engine, tuple(settings.disabled), llm)
        free, warning = None, ""
        if wish != self.placed or llm > held or not self.ready(settings):
            free = gpu.free_mb()
            own = gpu.need_mb([s for e in self.launched if self._alive(e) for s, d in self.launched[e].items()
                               if d == "cuda" and "failed" not in self.states[s].get("device", "")])
            if wish != self.placed or not any(map(self._alive, self.launched)):
                self.placed = wish
                self.on_gpu = gpu.plan(settings, free + own + held, llm) if free is not None else []
                self.placement = self._describe(settings, free, llm)
            if free is None:
                warning = "" if settings.gpu == "off" else "No NVIDIA GPU found: every model runs on the CPU."
            elif not held and llm > free + held + own - gpu.need_mb(self.on_gpu):
                warning = (f"The local verdict model needs about {llm} MB of GPU memory and there is less. "
                           "It will be slow. Close other programs that use the GPU, or choose a smaller model.")
        if "asr" not in self.on_gpu and settings.asr_engine == "whisper" and "asr" not in settings.disabled and settings.gpu != "off":
            warning = " ".join(x for x in (warning, f"Whisper {settings.asr_model} runs on the CPU, which is far slower than real time"
                               + (". " if free is None else ": too little GPU memory is free. Close other programs that use the GPU.")) if x)
        settings.devices = gpu.devices(self.on_gpu)
        return warning.strip()

    @staticmethod
    def _names(sources) -> str:
        return ", ".join(NAMES[s] for s in sources)

    def _describe(self, settings: Settings, free: int | None, llm: int) -> str:
        if settings.gpu == "off":
            return "The GPU is not used, as chosen."
        if free is None:
            return "No NVIDIA GPU was found."
        text = f"On the GPU: {self._names(self.on_gpu) or 'none'}."
        if left := [s for s in gpu.candidates(settings) if s not in self.on_gpu]:
            text += f" Too little GPU memory is free for: {self._names(left)}."
        return text + (" Room is kept for the local verdict model." if llm else "")

    def ready(self, settings: Settings) -> bool:
        """Is everything loaded that these settings need?"""
        return ("asr" in settings.disabled or self.engine == settings.asr_engine) and all(
            self._alive(e) and all(self.states[s]["state"] in ("ready", "failed") and self.launched[e][s] == settings.devices[s] for s in g)
            for e, g in self._groups(settings).items())

    def _groups(self, settings: Settings) -> dict[str, list[str]]:
        groups = {e: [s for s in g if s not in settings.disabled] for e, g in WORKERS.items()}
        return {e: g for e, g in groups.items() if g}

    def load(self, settings: Settings, session: Session, stopped: threading.Event) -> None:
        """Start what is not running yet, and wait for it. If stopped, what is loading goes on for the next video."""
        groups = self._groups(settings)
        for env, sources in groups.items():  # first give back all memory that is needed elsewhere
            if self._alive(env) and ("asr" in sources and self.engine != settings.asr_engine
                                     or any(self.launched[env][s] != settings.devices[s] for s in sources)):
                self._end(env)
        for env, sources in groups.items():
            if self._alive(env):
                with session.lock:
                    for s in sources:
                        session.on_status(s, **self.states[s])
            else:
                self._launch(env, sources, settings, session)
            deadline = time.monotonic() + LOAD_TIMEOUT_SEC
            while waiting := [s for s in sources if self.states[s]["state"] in ("waiting", "loading")]:
                if stopped.wait(0.1) or self.stopping.is_set():
                    return
                self.check(session)
                if time.monotonic() > deadline:
                    for s in waiting:
                        self._lost(session, s, "loading timed out")

    def _end(self, env: str) -> None:
        """Ask first: a process that is killed while it uses the GPU may never give its memory back."""
        self.bus.send_control(type="stop", env=env)
        try:
            self.processes[env].wait(10)
        except subprocess.TimeoutExpired:
            self.processes[env].kill()
            self.processes[env].wait(10)

    def _launch(self, env: str, sources: list[str], settings: Settings, session: Session) -> None:
        for s in sources:
            self.states[s] = {"state": "waiting", "detail": ""}
        self.launched[env] = {s: settings.devices[s] for s in sources}
        if "asr" in sources:
            self.engine = settings.asr_engine
        session.run_dir.mkdir(parents=True, exist_ok=True)
        file = session.run_dir / "settings.json"
        settings.save(file)
        with (session.run_dir / f"worker-{env}.log").open("w", encoding="utf-8") as log:
            self.processes[env] = start_python(env, [
                "-m", "audiosense.worker", "--pub-port", str(self.bus.pub_port), "--pull-port", str(self.bus.pull_port),
                "--settings", str(file.resolve()), "--env", env], stdout=log, stderr=subprocess.STDOUT)

    def _lost(self, session: Session, source: str, detail: str) -> None:
        self.states[source] = {"state": "failed", "detail": detail}
        session.source_lost(source, detail)

    def check(self, session: Session) -> None:
        for env, p in list(self.processes.items()):
            if p.poll() is not None and not self.stopping.is_set():
                for s in WORKERS[env]:
                    if s in session.sources and self.states.get(s, {}).get("state") not in ("failed", None):
                        self._lost(session, s, f"worker stopped, see worker-{env}.log")

    def stop(self) -> None:
        self.stopping.set()
        self.bus.send_control(type="stop")
        for p in self.processes.values():
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()


class App:
    def __init__(self, settings: Settings, out: Path, notice: str = "", say=lambda text: print(text, flush=True)):
        self.settings, self.out, self.notice, self.say = settings, out, notice, say
        self.bus, self.hub = HubBus(), Hub()
        self.workers = Workers(self.bus)
        self.lock = threading.RLock()
        self.session: Session | None = None  # the video that is open, or being processed in a batch
        self.source = None
        self.streams = 0
        self.job: threading.Thread | None = None
        self.stop_asked = threading.Event()
        self.closing = threading.Event()
        self.home_next = False
        self.uploads: Path | None = None  # folder for dropped files, made by this program
        self.old_uploads: list[Path] = []
        self.plan: Plan | None = None
        self.picking = threading.Lock()
        threading.Thread(target=self._receive, daemon=True).start()

    # ------------------------------------------------------------ pages
    def _refuse_if_busy(self) -> None:
        if self.job and self.job.is_alive():
            raise ValueError("Something is still running. Stop it first.")

    def show_home(self) -> None:
        with self.lock:
            self._forget_video()
            settings = copy.deepcopy(self.settings)
            self.hub.show(Page({"type": "home", "notice": self.notice, **self._choices(settings)}))

    @staticmethod
    def _choices(settings: Settings) -> dict:
        return {"choices": list_choices(settings), "asr_engine": settings.asr_engine, "gpu": settings.gpu, "asked_language": settings.asr_language,
                "llm": llm_id(settings), "context": settings.context, "verdict_bins": settings.verdict_bins}

    def go_home(self) -> None:
        """Back to the first page; a running video is ended first and what was heard is saved."""
        with self.lock:
            if self.job and self.job.is_alive():
                if self.plan:
                    raise ValueError("Stop the batch first.")
                self.home_next = True
                self.stop()
                return
            self.plan = None
            self.show_home()

    def stop(self) -> None:
        self.stop_asked.set()
        if self.session:
            self.session.hold(False)
        if self.source:
            self.source.stop()

    def switch_llm(self, id_: str) -> None:
        session = self.session
        if session is None or self.plan:
            raise ValueError("no video is running")
        session.switch_llm(id_)

    def stop_batch(self) -> None:
        with self.lock:
            if self.plan and self.job:
                self.stop()
                self._show_batch(self.plan)

    # ------------------------------------------------------------ one video
    def _run_dir(self, name: str) -> Path:
        stem = re.sub(r"[^\w.-]+", "_", Path(name).stem)
        run_dir = self.out / f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}"
        while run_dir.exists():  # another run of this file started in the same second
            run_dir = run_dir.with_name(run_dir.name + "-2")
        return run_dir

    def open(self, source, name: str, media: Path | None = None) -> Session:
        """Show a video or the microphone, ready to start."""
        with self.lock:
            self._refuse_if_busy()
            self._forget_video(keep=media)
            self.plan = None
            session = self._new_session(name)
            session.notice = self.notice
            if media:
                self.hub.media = (self.hub.media[0] + 1, Path(media).resolve())
                session.media = f"/media/{self.hub.media[0]}"
            self._show_video(session, source)
            return session

    def _new_session(self, name: str) -> Session:
        return Session(copy.deepcopy(self.settings), name, self._run_dir(name), self.bus, self.hub.publish)

    def _show_video(self, session: Session, source) -> None:
        if session.media:
            session.start_history()
        self.session, self.source = session, source
        self.hub.show(session)

    def start(self, wanted: dict | None = None) -> None:
        """Press Analyze or Run again. wanted: the choices made beside the video."""
        job, session = self.job, self.session
        if job and session and session.phase == "finished":  # the page knows it a moment before the thread ends
            job.join(5)
        with self.lock:
            self._refuse_if_busy()
            session, source = self.session, self.source
            if session is None:
                raise ValueError("There is no video to analyze.")
            if session.phase != "setup":  # the same video once more, as a run of its own
                old = session
                session, source = self._new_session(old.name), source.again()
                session.media, session.runs = old.media, old.runs
            if wanted is not None:  # a wrong choice leaves everything as it is
                session.configure(wanted)
                apply_choices(self.settings, session.choices, wanted)  # the next video starts with the same choices
            if session is not self.session:
                self._show_video(session, source)
            self.stop_asked.clear()
            self.home_next, self.plan = False, None
            self.job = threading.Thread(target=self._one_video, args=(session, self.source))
            self.job.start()

    def stop_run(self) -> None:
        """End the run and keep what there is: the audio heard so far is still judged."""
        with self.lock:
            if self.plan or not (self.job and self.job.is_alive()):
                raise ValueError("Nothing is running.")
            self.stop()

    def hold(self, on) -> None:
        """Pause the analysis or let it go on."""
        with self.lock:
            if self.plan or not (self.job and self.job.is_alive()):
                raise ValueError("Nothing is running.")
            if not isinstance(self.source, FileReplay):
                raise ValueError("A microphone cannot be paused.")
            self.session.hold(on is True and not self.stop_asked.is_set())

    def _one_video(self, session: Session, source) -> None:
        try:
            if not self.analyze(session, source) and not session.samples:
                session.cancel()
        except Exception as e:
            traceback.print_exc()
            session.fail(f"{type(e).__name__}: {e}")
        with self.lock:
            self.job = None
            if self.home_next and not self.closing.is_set():
                self.show_home()

    def analyze(self, session: Session, source, live: bool = True) -> bool:
        """Load what is missing, stream, drain, write. Always writes what there is.

        live=False is the batch: no real-time pace, and nothing is written if it is stopped. Returns False then.
        """
        settings = session.settings
        session.notice = self.workers.place(settings)
        session.placement = self.workers.placement
        loaded = self.workers.ready(settings)
        if session.notice:
            self.say(f"WARNING: {session.notice}")
        llm = None if settings.llm_backend == "none" else LLM(settings)
        session.begin(llm)
        if llm:
            threading.Thread(target=session.judge_loop, daemon=True).start()
        if not loaded:
            if "openai" in (settings.llm_backend, settings.asr_engine):
                self.say("This run uses OpenAI, which is paid.")
            self.say(f"Speech: {settings.asr_engine}. Verdicts: {llm_id(settings)}. {session.placement} Loading models ...")
        self.workers.load(settings, session, self.stop_asked)
        session.run_dir.mkdir(parents=True, exist_ok=True)
        settings.save(session.run_dir / "settings.json")
        if settings.llm_backend == "ollama" and not self.stop_asked.is_set():
            # Loads it. OpenAI is not called before there is something to judge.
            warm = session.llm.ask(["0-2s: Silence"])
            if warm.label == "UNKNOWN":
                self.say(f"WARNING: {warm.text}")
        if self.stop_asked.is_set() or self.closing.is_set():
            session.abandon()
            return False
        with self.lock:
            self.streams += 1
            session.stream = self.streams
        self.bus.send_control(type="new", stream=session.stream, settings=asdict(settings))
        session.go_live()
        if live:
            self.say("Live.")
        trouble = None
        try:
            for block in source.blocks():
                session.push_audio(block)
                if isinstance(source, FileReplay):
                    source.delay(session.wait_for_analysis(source.stopped))
        except Exception as e:  # what was heard so far still gets its verdict
            traceback.print_exc()
            trouble = e
        session.stopped_early = self.stop_asked.is_set()
        if session.stopped_early and not live or trouble and not session.samples:
            session.abandon()
            if trouble and not session.stopped_early:
                raise trouble
            return False
        session.set_phase("draining")
        session.end_audio()
        done, before = session.judged if llm else session.all_closed, None
        while not done.wait(STALL_SEC) and (session.held_since is not None or session.progress() != before):
            before = session.progress()
            if not live and self.stop_asked.is_set():
                break
        if not live and self.stop_asked.is_set():
            session.abandon()
            return False
        session.finish()
        if live:
            state = session.session()
            self.say(f"Session verdict: {state['state']} ({state['counts']}). Results in {session.run_dir}")
            self.say(f"Live alarms: {[(a['start'], a['end']) for a in state['alarm']['alarms']] or 'none'}")
        if trouble:
            raise trouble
        return True

    # ------------------------------------------------------------ dropped files
    def upload_target(self, name: str) -> Path:
        """Where to put a file that is being dropped."""
        with self.lock:
            self._refuse_if_busy()
            if self.uploads is None:
                self.uploads = Path(tempfile.mkdtemp(prefix="audiosense-"))
            suffix = re.sub(r"[^\w.]", "", Path(name).suffix)[:10]
            return self.uploads / f"{time.time_ns()}{suffix}"

    def open_upload(self, path: Path, name: str) -> None:
        check_video(path)
        self.open(FileReplay(path), Path(name.replace("\\", "/")).name or "video", path)

    def _forget_video(self, keep: Path | None = None) -> None:
        """Close the open video and delete it if it was a dropped copy."""
        if self.session and self.uploads and self.hub.media[1] and self.hub.media[1].parent == self.uploads.resolve():
            self.old_uploads.append(self.hub.media[1])
        self.session = self.source = None
        self.hub.media = (self.hub.media[0], None)
        self.old_uploads = [p for p in self.old_uploads if p != keep and not _deleted(p)]

    # ------------------------------------------------------------ a folder
    def pick_folder(self) -> str:
        """The Windows folder dialog, in a process of its own because it insists on a main thread."""
        if not self.picking.acquire(blocking=False):
            raise ValueError("The folder dialog is already open.")
        try:
            out = subprocess.run([sys.executable, "-X", "utf8", "-c", PICK_FOLDER], capture_output=True, text=True, encoding="utf-8")
            if out.returncode:
                raise ValueError("The folder dialog did not open. Type the path instead.")
            return str(Path(out.stdout.strip())) if out.stdout.strip() else ""
        finally:
            self.picking.release()

    def check_folder(self, folder: str) -> dict:
        self._refuse_if_busy()
        plan = make_plan(folder)
        with self.lock:
            self._refuse_if_busy()
            self.plan = plan
        return {"plan": id(plan), **plan.shown()}

    def start_batch(self, wanted: dict | None = None, plan_id: int | None = None) -> None:
        with self.lock:
            self._refuse_if_busy()
            if not self.plan or plan_id not in (None, id(self.plan)):
                raise ValueError("Check the folder again first.")
            if any(i.status not in (READY, BAD, SKIP) for i in self.plan.items):
                raise ValueError("This batch has already run. Check the folder again first.")
            if wanted is not None:
                names = wanted.get("files")
                if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                    raise ValueError("Choose at least one file.")
                choices = list_choices(self.settings)
                apply_choices(copy.deepcopy(self.settings), choices, wanted)  # a wrong choice must change nothing
                self.plan.choose(names)
                apply_choices(self.settings, choices, wanted)
            self._forget_video()
            self.stop_asked.clear()
            self.page = Page({})
            self._show_batch(self.plan)
            self.hub.show(self.page)
            self.job = threading.Thread(target=self._batch, args=(self.plan, copy.deepcopy(self.settings)))
            self.job.start()

    def _show_batch(self, plan: Plan, running: bool = True) -> None:
        s = self.session
        now = {"phase": s.phase, "heard": s.samples / SAMPLE_RATE, "yes": s.session()["counts"]["YES"], "notice": s.notice} if s else None
        self.page.update({"type": "batch", "running": running, "stopping": running and self.stop_asked.is_set(), "now": now,
                          "policy": policy_summary(self.settings.context), "verdict_bins": self.settings.verdict_bins,
                          "settings": f"policy: {self.settings.context} · language: {self.settings.asr_language} · speech: "
                                      f"{self.settings.asr_engine} · verdicts: {llm_id(self.settings).partition(':')[2] or 'off'} · "
                                      f"bins per verdict: {self.settings.verdict_bins}", "placement": self.workers.placement,
                          **plan.shown()})

    def _batch(self, plan: Plan, settings: Settings) -> None:
        for n, item in enumerate(plan.items, 1):
            if self.stop_asked.is_set():
                if item.status == READY:
                    item.status = STOPPED
                continue
            if item.status == SKIP:
                self.say(f"[{n}/{len(plan.items)}] {item.path.name}: skipped, {item.detail}")
                continue
            self._batch_item(item, copy.deepcopy(settings), n, len(plan.items))
        with self.lock:
            self.session = self.source = None
            self._show_batch(plan, running=False)
            self.job = None
            self.plan = None

    def _batch_item(self, item: Item, settings: Settings, n: int, total: int) -> None:
        try:
            if item.status == BAD:
                content = failure(item.path.name, item.detail)
            else:
                item.status, item.detail = RUNNING, ""
                self.say(f"[{n}/{total}] {item.path.name} ({item.duration:.0f} s)")
                if settings.asr_engine == "whisper":  # OpenAI finishes the words of a bin only when it has heard some seconds more
                    settings.max_ahead_sec = 2.0  # as in real time, a bin is judged before much more is heard
                session = Session(settings, item.path.name, self._run_dir(item.path.name), self.bus, lambda m: None)
                source = FileReplay(item.path, float("inf"))
                with self.lock:
                    self.session, self.source = session, source
                    if self.stop_asked.is_set():
                        source.stop()
                try:
                    if not self.analyze(session, source, live=False):
                        item.status = STOPPED
                        return
                finally:
                    session.abandon()  # ends its threads if something went wrong; nothing to do otherwise
                content = report(session)
        except Exception as e:
            traceback.print_exc()
            content = failure(item.path.name, f"{type(e).__name__}: {e}", item.duration)
        try:
            write(item.output, content)
        except OSError as e:
            item.status, item.detail = ERROR, f"the JSON file could not be written: {e}"
        else:
            failed = content["status"] == "error"
            item.status = ERROR if failed else DONE
            heard = []
            if not failed and settings.asr_language == "auto":
                unsure = " (uncertain)" if session.language and session.language_sure is False else ""
                heard = [f"language heard: {LANGUAGES.get(session.language, session.language) or 'none'}{unsure}"]
            item.detail = content["error"] if failed else "; ".join(heard + content["problems"])
            item.verdict = content["final_verdict"]
        v = item.verdict
        self.say(f"[{n}/{total}] {item.path.name}: " + (f"{v['state']} ({v['counts']}) -> {item.output.name}" if v else item.status)
                 + (f" ({item.detail})" if item.detail else ""))

    def folder_batch(self, plan: Plan) -> None:
        """From the command line: run and wait."""
        self.plan = plan
        self.start_batch()
        try:
            while self.job and self.job.is_alive():
                self.job.join(0.5)
        except KeyboardInterrupt:
            self.say("Stopping ...")
            self.stop()
            if self.job:
                self.job.join(STALL_SEC)

    # ------------------------------------------------------------ messages from the analyzers
    def _receive(self) -> None:
        last_ping = 0.0
        while not self.closing.is_set():
            m, session = self.bus.receive(50), self.session
            try:
                if m:
                    if not m["stream"]:
                        self.workers.note(m)
                    if session and m["stream"] in (0, session.stream):  # not what a stopped video left behind
                        session.handle(m)
                if session and session.phase in ("live", "draining"):
                    session.tick()
                if time.monotonic() - last_ping > 1:
                    last_ping = time.monotonic()
                    self.bus.send_control(type="ping")
                    if session:
                        self.workers.check(session)
                    with self.lock:
                        if self.plan and self.job:
                            self._show_batch(self.plan)
            except Exception:  # must go on, or everything stands still
                traceback.print_exc()

    def close(self) -> None:
        """Ctrl+C: write what a running video has, then stop everything that this program started."""
        job = self.job
        self.stop()
        if job and job.is_alive():
            job.join(STALL_SEC)
        self.closing.set()
        self.workers.stop()
        if self.uploads:
            shutil.rmtree(self.uploads, ignore_errors=True)


def _deleted(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:  # a browser is still reading it: try again later
        return False
