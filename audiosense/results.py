"""Files written at the end of a session."""
from __future__ import annotations

import csv
import json

from .verdict import SCORES, UNKNOWN


def srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_results(session) -> None:
    """summary.csv keeps the columns of the batch pipeline; an UNKNOWN verdict has no score."""
    rows = [session.rows[k] for k in sorted(session.rows)]
    with (session.run_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(["file", "start", "end", "class1", "class2", "class3", "comments", "session_verdict",
                      "missing_sources", "unheard_quotes", "verdict_delay_sec", "verdict_model",
                      "model_answer", "unheard_sounds", "revised_at", "first_verdict"])
        for r in rows:
            v = r["verdict"] or {"label": UNKNOWN, "text": "no verdict", "lag": ""}
            score = SCORES[v["label"]]
            missing = ";".join(f"{s}:{st}" for s, st in r["sources"].items() if st not in ("ok", "gated"))
            cells = (r["cells"] + ["", "", ""])[:3]
            out.writerow([session.name, r["t0"], r["t1"], *cells, comment(v), "" if score is None else score,
                          missing, "; ".join(v.get("unheard", [])), v["lag"], v.get("model", ""),
                          v.get("answer", ""), "; ".join(v.get("unheard_sounds", [])),
                          v.get("revised_at", ""), comment(v["first"]) if "first" in v else ""])
    with (session.run_dir / "captions.srt").open("w", encoding="utf-8") as f:
        for i, r in enumerate((r for r in rows if r["verdict"]), 1):
            f.write(f"{i}\n{srt_time(r['t0'])} --> {srt_time(r['t1'])}\n{comment(r['verdict'])}\n\n")
    (session.run_dir / "session.json").write_text(json.dumps({
        "source": session.name, "stopped_early": session.stopped_early, "context": session.settings.context,
        "speech_engine": session.settings.asr_engine, "session": session.session(),
        "verdicts": [{"start": r["t0"], "end": r["t1"], **r["verdict"]} for r in rows if r["verdict"]],
        "sources": session.sources, "latency_sec": session.latency_summary(),
        "causality_violations": session.violations}, indent=2), encoding="utf-8")


def comment(v: dict) -> str:
    if v["label"] == UNKNOWN:
        return f"UNKNOWN - {v['text']}"
    if v.get("unheard"):
        return f"UNSURE - quotes words that were not heard. The model said: {v['text']}"
    return v["text"]
