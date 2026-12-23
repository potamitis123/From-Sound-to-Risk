"""All videos and recordings of a folder, one after the other, each with a JSON file of the same name next to it."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .config import BIN_SEC, OPENAI_ASR_PRICE, Settings
from .media import AUDIO_SUFFIXES, VIDEO_SUFFIXES, check_sound
from .report import is_ours

READY, BAD, SKIP, RUNNING, DONE, ERROR, STOPPED = "ready", "bad", "skip", "running", "done", "error", "stopped"


@dataclass
class Item:
    path: Path
    status: str = READY
    detail: str = ""
    duration: float = 0.0
    verdict: dict | None = None

    @property
    def output(self) -> Path:
        return self.path.with_suffix(".json")

    @property
    def bins(self) -> int:
        return math.ceil(self.duration / BIN_SEC)

    def shown(self) -> dict:
        return {"file": self.path.name, "output": self.output.name, "status": self.status, "detail": self.detail,
                "duration": self.duration, "bins": self.bins, "verdict": self.verdict}


@dataclass
class Plan:
    folder: Path
    items: list[Item] = field(default_factory=list)
    subfolders: list[tuple[str, str]] = field(default_factory=list)  # name and what is in it

    @property
    def note(self) -> str:
        """Subfolders are not searched; say what is in them, or it looks as if nothing were there."""
        none = "" if self.items else f"There are no videos or recordings directly in {self.folder}. "
        if not self.subfolders:
            return none and none + "Its subfolders have none either."
        more = f", and {len(self.subfolders) - 5} more" if len(self.subfolders) > 5 else ""
        return f"{none}Subfolders are not searched. They have: {', '.join(f'{n} ({c})' for n, c in self.subfolders[:5])}{more}."

    def shown(self) -> dict:
        todo = [i for i in self.items if i.status == READY]
        return {"folder": str(self.folder), "subfolders": [{"path": str(self.folder / n), "label": f"{n} ({c})"} for n, c in self.subfolders],
                "items": [i.shown() for i in self.items], "files": len(todo),
                "duration": sum(i.duration for i in todo), "bins": sum(i.bins for i in todo)}

    def choose(self, names: list[str]) -> None:
        """Leave out every file that is not named."""
        wanted, offered = set(names), {i.path.name for i in self.items if i.status != SKIP}
        if not wanted or not wanted <= offered:
            raise ValueError("Choose at least one file." if not wanted else "Look for files again first.")
        for i in self.items:
            if i.status != SKIP and i.path.name not in wanted:
                i.status, i.detail = SKIP, "not chosen"


def media_files(folder: Path) -> list[Path]:
    return sorted((p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES | AUDIO_SUFFIXES and p.is_file()),
                  key=lambda p: p.name.lower())


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


def count(files: list[Path]) -> str:
    """For example "4 videos, 1 recording"."""
    videos = sum(map(is_video, files))
    parts = [f"{n} {word}{'' if n == 1 else 's'}" for n, word in ((videos, "video"), (len(files) - videos, "recording")) if n]
    return ", ".join(parts)


def in_subfolders(folder: Path) -> list[tuple[str, str]]:
    """Direct subfolders that have files."""
    found = []
    for d in sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
        try:
            files = media_files(d)
        except OSError:  # not allowed to look
            continue
        if files:
            found.append((d.name, count(files)))
    return found


def make_plan(folder: str | Path) -> Plan:
    """Looks at the folder without changing anything."""
    text = str(folder).strip().strip('"')
    path = Path(text)
    if not text or not path.is_absolute() or not path.is_dir():
        raise ValueError(f"There is no folder {text}" if text else "Choose a folder first.")
    plan, taken = Plan(path, [Item(p) for p in media_files(path)], in_subfolders(path)), {}
    for item in sorted(plan.items, key=lambda i: not is_video(i.path)):  # of a video and its sound, take the video
        first = taken.setdefault(item.output.name.lower(), item)
        if first is not item:
            item.status, item.detail = SKIP, f"{first.path.name} has the same name and would get the same JSON file"
        elif item.output.exists() and not is_ours(item.output):
            item.status, item.detail = SKIP, f"{item.output.name} exists and was not written by this program"

    def look(item: Item) -> None:
        if item.status == READY:
            try:
                item.duration = check_sound(item.path)
                if item.output.exists():
                    item.detail = f"replaces the earlier {item.output.name}"
            except ValueError as e:
                item.status, item.detail = BAD, str(e)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(look, plan.items))
    return plan


def cost_note(shown: dict, settings: Settings) -> str:
    """What the run will send to OpenAI."""
    parts, again = [], "" if settings.asr_engine == "whisper" and settings.asr_language == "auto" else "half "
    if settings.llm_backend == "openai":
        parts.append(f"about {shown['bins']} paid requests to {settings.llm_model}, and up to {again}as many again "
                     "where words are corrected later")
    if settings.asr_engine == "openai":
        parts.append(f"{shown['duration'] / 60:.1f} minutes of audio to OpenAI at {OPENAI_ASR_PRICE}")
    return "; ".join(parts) or "nothing is sent to OpenAI"
