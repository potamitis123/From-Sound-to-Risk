"""What the dashboard offers: verdict models, speech engines, languages and policies."""
from __future__ import annotations

import json
import urllib.request

from .config import ASR_ENGINES, OPENAI_ASR_MODEL, OPENAI_ASR_PRICE, OPENAI_LLMS, Settings, check_verdict_bins, contexts, languages, policy_summary
from .openai_api import api_key

NO_KEY = "needs the OPENAI_API_KEY environment variable"


def ollama_models(settings: Settings) -> list[dict]:
    try:
        with urllib.request.urlopen(settings.llm_url.removesuffix("/v1") + "/api/tags", timeout=3) as r:
            return [m for m in json.load(r)["models"] if "completion" in m.get("capabilities", ["completion"])]
    except (OSError, ValueError, KeyError):
        return []


def option(id_: str, label: str, note: str = "", blocked: str = "") -> dict:
    return {"id": id_, "label": f"{label} ({blocked})" if blocked else label, "note": note, "disabled": bool(blocked)}


def llm_id(settings: Settings) -> str:
    return "off" if settings.llm_backend == "none" else f"{settings.llm_backend}:{settings.llm_model}"


def list_choices(settings: Settings) -> dict:
    blocked = "" if api_key() else NO_KEY
    llms = [option(f"ollama:{m['name']}", f"{m['name']}, local, {m['size'] / 1e9:.1f} GB") for m in ollama_models(settings)]
    named = [settings.llm_model] if settings.llm_backend == "openai" else []  # maybe another, from the command line
    for model in dict.fromkeys(OPENAI_LLMS + named):
        llms.append(option(f"openai:{model}", f"{model}, OpenAI",
                           "Paid. Sends the transcript and sound labels to OpenAI, never audio or video.", blocked))
    if llm_id(settings) not in [o["id"] for o in llms]:  # not installed, or no verdicts
        llms.insert(0, option(llm_id(settings), "No verdicts" if llm_id(settings) == "off" else settings.llm_model))
    if llm_id(settings) != "off":
        llms.append(option("off", "No verdicts"))
    engines = [option("whisper", f"Whisper {settings.asr_model}, local"),
               option("openai", f"{OPENAI_ASR_MODEL}, OpenAI, {OPENAI_ASR_PRICE}",
                      f"Paid, {OPENAI_ASR_PRICE}. Sends the audio to OpenAI, never the video. "
                      "Word times are approximate. The language list is Whisper's; this service may not support all of it.", blocked)]
    gpus = [option("auto", "Automatic: as many models as fit"), option("asr", "Speech recognition only"),
            option("off", "Not used: every model on the CPU", "Whisper large-v3 is far slower than real time on a CPU.")]
    if settings.gpu not in [g["id"] for g in gpus]:
        gpus.insert(0, option(settings.gpu, f"As started: {settings.gpu.replace(',', ', ')}"))
    assert [e["id"] for e in engines] == list(ASR_ENGINES)
    return {"llm": llms, "asr_engine": engines,
            "language": [option(code, name) for code, name in languages(settings.asr_model).items()],
            "context": [policy_option(c) for c in contexts()], "gpu": gpus}


def policy_option(context: str) -> dict:
    policy = policy_summary(context)
    return {**option(context, f"{context}: {policy['short']}" if policy["short"] else context), "policy": policy}


def check(choices: dict, field: str, value) -> str:
    """The value, if it is on offer. Raises ValueError with a reason otherwise."""
    for o in choices[field]:
        if o["id"] == value:
            if o["disabled"]:
                raise ValueError(o["label"])
            return value
    raise ValueError(f"unknown {field}: {value!r}")


def set_llm(settings: Settings, id_: str) -> None:
    settings.llm_backend, _, settings.llm_model = ("none", "", settings.llm_model) if id_ == "off" else id_.partition(":")


def apply_choices(settings: Settings, choices: dict, wanted: dict) -> None:
    """All of the viewer's choices or, with a ValueError, none."""
    values = {f: check(choices, f, wanted.get(f)) for f in ("llm", "asr_engine", "language", "context", "gpu")}
    bins = check_verdict_bins(wanted.get("verdict_bins"))
    set_llm(settings, values["llm"])
    settings.asr_engine, settings.asr_language = values["asr_engine"], values["language"]
    settings.context, settings.verdict_bins, settings.gpu = values["context"], bins, values["gpu"]
