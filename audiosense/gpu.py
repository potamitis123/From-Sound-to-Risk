"""Decides which models run on the GPU.

Too little GPU memory does not fail on Windows: memory is swapped and every model
stalls for seconds. So the need is added up before anything is loaded.
"""
from __future__ import annotations

import json
import subprocess
import urllib.request

from .config import SOURCES, WORKERS, Settings

# Peak need in MB, measured on a 37 s video and rounded up. Whisper large-v3 includes its process.
MODEL_MB = {"asr": 2350, "pitch": 150, "ast": 450, "diarization": 250, "clap": 200}
PROCESS_MB = 200  # CUDA itself, once per worker process
HEADROOM_MB = 400  # for the screen and other programs
# Whisper gains most. The others save about the same time per bin; the first two share Whisper's process.
ORDER = ["asr", "pitch", "ast", "diarization", "clap"]


def free_mb() -> int | None:
    """None without an NVIDIA GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def _ollama(settings: Settings, what: str) -> dict:
    """What Ollama says about the verdict model. "ps" lists loaded models: it keeps one for some minutes after its last use."""
    try:
        with urllib.request.urlopen(f"{settings.llm_url.removesuffix('/v1')}/api/{what}", timeout=3) as r:
            return next((m for m in json.load(r)["models"] if m["name"] == settings.llm_model), {})
    except (OSError, ValueError, KeyError):
        return {}


def llm_mb(settings: Settings) -> tuple[int, int]:
    """(what a local verdict model needs, what it already holds). llama3.2, a 1.9 GB file, takes 2.6 GB."""
    if settings.llm_backend != "ollama":
        return 0, 0
    size = _ollama(settings, "tags").get("size", 2.0e9) / 2**20
    return round(size * 1.1 + 500), round(_ollama(settings, "ps").get("size_vram", 0) / 2**20)


def candidates(settings: Settings) -> list[str]:
    """The models that may use the GPU, the most important first. settings.gpu: auto, off or names."""
    names = ORDER if settings.gpu == "auto" else settings.gpu.split(",")
    local = [s for s in ORDER if s in names and s not in settings.disabled]
    return [s for s in local if s != "asr" or settings.asr_engine == "whisper"]


def need_mb(sources: list[str]) -> int:
    processes = sum(any(s in group for s in sources) for env, group in WORKERS.items())
    return sum(MODEL_MB[s] for s in sources) + PROCESS_MB * (processes - ("asr" in sources))


def plan(settings: Settings, available: int, llm: int) -> list[str]:
    """The models that fit, beside the verdict model."""
    chosen: list[str] = []
    for s in candidates(settings):
        # Whisper is far too slow on a CPU: it goes first, before the verdict model and the headroom.
        limit = available if s == "asr" else available - llm - HEADROOM_MB
        if need_mb(chosen + [s]) <= limit:
            chosen.append(s)
    return chosen


def devices(sources: list[str]) -> dict[str, str]:
    return {s: "cuda" if s in sources else "cpu" for s in SOURCES}


def is_gpu_error(e: BaseException) -> bool:
    text = f"{type(e).__name__} {e}".lower()
    return any(word in text for word in ("cuda", "cudnn", "cublas", "outofmemory", "out of memory"))
