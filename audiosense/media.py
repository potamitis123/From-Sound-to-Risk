"""What a file contains, according to ffprobe."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm", ".wmv", ".flv", ".mpg", ".mpeg", ".mts", ".m2ts", ".3gp"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"}
# Local files only: a playlist dressed up as a video must not make ffmpeg fetch anything.
LOCAL_ONLY = ["-protocol_whitelist", "file,pipe"]


def check_video(path: Path) -> float:
    """Duration in seconds. Raises ValueError with a reason if it is not a video with sound."""
    video, audio, duration = probe(path)
    if not video and not audio:
        raise ValueError("not a video, or the file is damaged")
    if not audio:
        raise ValueError("the video has no audio track")
    if not video:
        raise ValueError("there is only sound in this file, no video track")
    return duration


def check_sound(path: Path) -> float:
    """The same for a video or a recording: only the sound matters."""
    video, audio, duration = probe(path)
    if not audio:
        raise ValueError("the video has no audio track" if video else "not a video or recording, or the file is damaged")
    return duration


def probe(path: Path) -> tuple[bool, bool, float]:
    """Is there a picture that moves, is there sound, and how many seconds. A cover picture does not count."""
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg and ffprobe are needed, and are not on the PATH")
    try:
        out = subprocess.run(["ffprobe", "-v", "error", *LOCAL_ONLY, "-show_entries",
                              "stream=codec_type,duration:stream_disposition=attached_pic:format=duration",
                              "-of", "json", str(Path(path).resolve())], capture_output=True, timeout=60,
                             stdin=subprocess.DEVNULL)
        info = json.loads(out.stdout or b"{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        info = {}
    streams = info.get("streams", [])
    has = lambda kind: any(s.get("codec_type") == kind and not s.get("disposition", {}).get("attached_pic") for s in streams)
    lengths = [d for d in [info.get("format", {}).get("duration"), *(s.get("duration") for s in streams)] if d not in (None, "N/A")]
    return has("video"), has("audio"), float(lengths[0]) if lengths else 0.0
