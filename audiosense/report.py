"""The JSON file of a video or recording: what the dashboard shows, as data, and the final verdict."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import BIN_SEC, OPENAI_ASR_MODEL
from .fusion import ERROR, OFF
from .verdict import UNKNOWN

FORMAT, VERSION = "audiosense-video-report", 1


def is_ours(path: Path) -> bool:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["format"] == FORMAT
    except (OSError, ValueError, KeyError, TypeError):
        return False


def write(path: Path, content: dict) -> None:
    """All or nothing, and never over a file that this program did not write."""
    if path.exists() and not is_ours(path):
        raise FileExistsError(f"{path.name} exists and was not written by this program")
    part = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        part.write_text(json.dumps(content, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def head(name: str, status: str) -> dict:
    return {"format": FORMAT, "format_version": VERSION, "status": status, "file": name,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def failure(name: str, reason: str, duration: float | None = None) -> dict:
    return {**head(name, "error"), "error": reason, "duration_sec": duration, "final_verdict": None}


def problems(session) -> list[str]:
    """What is missing from the result, for a reader who sees only the verdict."""
    found = [f"{s} failed: {state['detail']}" for s, state in session.sources.items() if state["state"] == "failed"]
    for s in session.sources:
        n = sum(r["sources"].get(s) in (ERROR, OFF) for r in session.rows.values())
        if n:
            found.append(f"{s} has no result for {n} of {len(session.rows)} bins")
    unknown = sum(v["label"] == UNKNOWN for v in session.verdicts.values())
    if unknown:
        found.append(f"{unknown} of {len(session.verdicts)} bins have no verdict")
    if session.llm and len(session.verdicts) < len(session.rows):
        found.append(f"{len(session.rows) - len(session.verdicts)} bins were not judged")
    return found


def report(session) -> dict:
    s, fusion, state = session.settings, session.fusion, session.session()
    alarms = state.pop("alarm")
    trouble = problems(session)
    return {
        **head(session.name, "incomplete" if trouble else "ok"), "problems": trouble,
        "duration_sec": round(session.samples / 16000, 2),
        "final_verdict": {
            "state": state["state"], "hazardous_share": state["ratio"], "hazardous_from_share": state["threshold"],
            "bins": state["bins"], "counts": state["counts"], "first_hazardous_bin_sec": state["first_yes"],
            "alarm_periods": alarms["alarms"]} if session.llm else None,
        "settings": {
            "policy": s.context, "language": s.asr_language, "language_heard": session.language,
            "language_certain": session.language_sure,
            "speech": OPENAI_ASR_MODEL if s.asr_engine == "openai" else f"whisper {s.asr_model}",
            "verdicts": state["models"], "bins_per_verdict": s.verdict_bins, "sound_events": s.ast_model, "emotion": s.clap_model,
            "alarm": {"hazardous_bins": alarms["needed"], "of_latest_bins": alarms["window"]},
            "bin_sec": BIN_SEC, "analyzers_off": s.disabled,
            "ran_on": {name: "failed" if state["state"] == "failed" else state.get("device", "") for name, state in session.sources.items()}},
        "transcript": " ".join(w["word"].strip() for w in fusion.committed),
        "bins": [one_bin(session, k) for k in sorted(session.rows)],
        "verdict_requests": session.answers,
        "delays_sec": session.latency_summary(),
    }


def one_bin(session, k: int) -> dict:
    row, fusion = session.rows[k], session.fusion
    data = fusion.bin(k).data
    get = lambda source: data.get(source) or {}
    sounds, clap, pitch, speakers, rate = (get(s) for s in ("ast", "clap", "pitch", "diarization", "rate"))
    v = dict(row["verdict"]) if row["verdict"] else None
    first = v.pop("first", None) if v else None
    return {
        "start": row["t0"], "end": row["t1"],
        "text": fusion.speech_text(k),
        "words": fusion.final_words(k, k),
        "sound_events": [{"label": n, "score": p} for n, p in sounds.get("tags", [])],
        "emotion": {"scores": clap.get("scores"), "flags": clap.get("flags", [])},
        "pitch": {"median_hz": pitch.get("median_hz"), "hz_every_40_ms": pitch.get("f0", []), "flags": pitch.get("flags", [])},
        "loudness_rms": pitch.get("rms"),
        "speakers": {"turns": [{"start": a, "end": b, "speaker": n} for a, b, n in speakers.get("segments", [])],
                     **speakers.get("stats", {}), "flags": speakers.get("flags", [])},
        "speaking_rate": {"syllables_per_sec": rate.get("syllables_per_sec"), "flags": rate.get("flags", [])},
        "evidence": fusion.line(k),  # as the language model reads it
        "missing": {s: st for s, st in row["sources"].items() if st in (ERROR, OFF)},
        "verdict": v, "first_verdict": first,
    }
