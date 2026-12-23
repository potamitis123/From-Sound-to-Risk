"""Audio sources. Each yields 100 ms blocks of 16 kHz mono, in real time."""
from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from .config import BLOCK_SAMPLES, SAMPLE_RATE
from .media import LOCAL_ONLY


def rechunk(chunks, size: int = BLOCK_SAMPLES) -> Iterator[np.ndarray]:
    rest = np.zeros(0, np.float32)
    for chunk in chunks:
        rest = np.concatenate([rest, chunk])
        while len(rest) >= size:
            yield rest[:size]
            rest = rest[size:]
    if len(rest):
        yield rest


def _resampled(chunks, rate: int) -> Iterator[np.ndarray]:
    if rate == SAMPLE_RATE:
        yield from chunks
        return
    import soxr
    stream = soxr.ResampleStream(rate, SAMPLE_RATE, 1, dtype="float32")
    for chunk in chunks:
        yield stream.resample_chunk(chunk)
    yield stream.resample_chunk(np.zeros(0, np.float32), last=True)


def _read_soundfile(path: Path) -> Iterator[np.ndarray]:
    import soundfile as sf
    try:
        f = sf.SoundFile(path)
    except sf.LibsndfileError:  # the ending does not say what is inside
        yield from _read_ffmpeg(path)
        return
    with f:
        chunks = (b.mean(axis=1) for b in f.blocks(f.samplerate // 10, dtype="float32", always_2d=True))
        yield from _resampled(chunks, f.samplerate)


def _read_ffmpeg(path: Path) -> Iterator[np.ndarray]:
    """Audio track of a video, or a recording that soundfile cannot read."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"Reading {path.suffix} files needs ffmpeg on the PATH.")
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", *LOCAL_ONLY, "-i", str(path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                             "-f", "f32le", "-"], stdout=subprocess.PIPE,
                            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))  # not stopped by Ctrl+C
    try:
        while data := proc.stdout.read(BLOCK_SAMPLES * 4):
            yield np.frombuffer(data, np.float32)
        if proc.wait():
            raise RuntimeError(f"ffmpeg could not read the audio of {path.name}")
    finally:
        proc.kill()


class FileReplay:
    """Plays a file as if it were being recorded now: a block is released only once its time has passed.

    speed: 1 is real time, inf does not wait at all."""

    def __init__(self, path: Path, speed: float = 1.0):
        self.path, self.speed = Path(path), speed
        self.name = self.path.name
        self.stopped = threading.Event()
        self.due = 0.0

    def blocks(self) -> Iterator[np.ndarray]:
        native = {".wav", ".flac", ".ogg", ".mp3"}
        reader = _read_soundfile if self.path.suffix.lower() in native else _read_ffmpeg
        self.due = time.perf_counter()
        for block in rechunk(reader(self.path)):
            self.due += len(block) / SAMPLE_RATE / self.speed
            if self.stopped.wait(max(0.0, self.due - time.perf_counter())):
                return
            yield block

    def again(self) -> "FileReplay":
        return FileReplay(self.path, self.speed)

    def delay(self, seconds: float) -> None:
        """The analysis held the replay up: go on at normal speed from here instead of catching up."""
        self.due += seconds

    def stop(self):
        self.stopped.set()


class Microphone:
    def __init__(self, device: str | int | None = None):
        self.device = int(device) if isinstance(device, str) and device.isdigit() else device
        self.name = "microphone"
        self.speed = 1.0
        self._queue: queue.Queue = queue.Queue()

    def again(self) -> "Microphone":
        return Microphone(self.device)

    def _captured(self) -> Iterator[np.ndarray]:
        while (chunk := self._queue.get()) is not None:
            yield chunk

    def blocks(self) -> Iterator[np.ndarray]:
        import sounddevice as sd
        rate = int(sd.query_devices(self.device, "input")["default_samplerate"])

        def callback(data, frames, when, status):
            self._queue.put(data[:, 0].copy())

        with sd.InputStream(samplerate=rate, device=self.device, channels=1, dtype="float32",
                            blocksize=rate // 10, callback=callback):
            yield from rechunk(_resampled(self._captured(), rate))

    def stop(self):
        self._queue.put(None)
