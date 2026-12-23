"""Finds the existing conda environments and starts Python in them.

Standard library only: run.py imports this from whatever Python is at hand.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def find_env(name: str) -> Path:
    override = os.environ.get(f"AUDIOSENSE_ENV_{name.upper()}")
    if override:
        return Path(override)
    home = Path.home()
    roots = [Path(sys.prefix).parent, Path(sys.prefix) / "envs"]
    if os.environ.get("CONDA_EXE"):
        roots.append(Path(os.environ["CONDA_EXE"]).parent.parent / "envs")
    roots += [base / d / "envs" for base in (home, home / "AppData/Local", Path("C:/ProgramData"))
              for d in ("anaconda3", "miniconda3", "miniforge3")]
    for root in roots:
        if (root / name / "python.exe").exists():
            return root / name
    raise SystemExit(f"Conda environment '{name}' not found. Set AUDIOSENSE_ENV_{name.upper()} to its folder.")


def start_python(env_name: str, args: list[str], **popen) -> subprocess.Popen:
    """Start env's python with the PATH that 'conda activate' would give it."""
    env_dir = find_env(env_name)
    environ = dict(os.environ)
    dirs = [env_dir, env_dir / "Library/mingw-w64/bin", env_dir / "Library/usr/bin",
            env_dir / "Library/bin", env_dir / "Scripts"]
    environ["PATH"] = os.pathsep.join([*map(str, dirs), environ.get("PATH", "")])
    environ["CONDA_PREFIX"] = str(env_dir)
    environ.pop("PYTHONHOME", None)
    environ["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    environ["PYTHONIOENCODING"] = "utf-8"
    environ["PYTHONUNBUFFERED"] = "1"
    environ["PYTHONDONTWRITEBYTECODE"] = "1"  # SAT is imported from its own checkout; leave no files there
    environ["HF_HUB_OFFLINE"] = "1"  # use only weights that are already on disk
    environ["TRANSFORMERS_OFFLINE"] = "1"
    # Every analyzer thread gets its own OpenMP team. Keep teams small and asleep
    # when idle, or they spin on all cores and starve each other.
    environ["OMP_NUM_THREADS"] = environ["MKL_NUM_THREADS"] = "2"
    environ["OMP_WAIT_POLICY"] = "PASSIVE"
    environ["KMP_BLOCKTIME"] = "0"
    environ["PYANNOTE_METRICS_ENABLED"] = "0"
    return subprocess.Popen([str(env_dir / "python.exe"), *args], env=environ, **popen)
