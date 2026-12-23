"""Settings shared by the hub and the workers."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = Path(__file__).resolve().parent

SAMPLE_RATE = 16_000
BLOCK_SAMPLES = 1_600  # 100 ms: how audio arrives at every analyzer
BIN_SEC = 2.0
BIN_SAMPLES = int(BIN_SEC * SAMPLE_RATE)
MIN_TAIL_SEC = 1.0  # a shorter remainder at the end of a file is not a bin of its own

# Which analyzers live in which conda environment. The environments cannot be
# merged, so each one gets its own worker process. Started in this order, one
# after the other, to keep the peak RAM of model loading down.
WORKERS = {
    "myenv": ["clap", "diarization"],
    "audioapp": ["ast", "asr", "pitch", "rate"],
}
HUB_ENV = "audioapp"
SOURCES = [s for group in WORKERS.values() for s in group]


ASR_ENGINES = ("whisper", "openai")
OPENAI_ASR_MODEL = "gpt-live-transcribe"
OPENAI_ASR_PRICE = "$0.017 per minute"
# Offered for the verdicts. The first is the default of the whole app, LOCAL_LLM that of --llm ollama.
OPENAI_LLMS = ["gpt-6-luna"]
LOCAL_LLM = "llama3.2:latest"  # over-sensitive; see README for the alternative
# What Whisper large-v3 understands. The most used here first, then by name.
LANGUAGES = {
    "auto": "Auto (detect)", "en": "English", "el": "Greek", "af": "Afrikaans", "sq": "Albanian",
    "am": "Amharic", "ar": "Arabic", "hy": "Armenian", "as": "Assamese", "az": "Azerbaijani", "ba": "Bashkir",
    "eu": "Basque", "be": "Belarusian", "bn": "Bengali", "bs": "Bosnian", "br": "Breton", "bg": "Bulgarian",
    "my": "Burmese", "yue": "Cantonese", "ca": "Catalan", "zh": "Chinese", "hr": "Croatian", "cs": "Czech",
    "da": "Danish", "nl": "Dutch", "et": "Estonian", "fo": "Faroese", "fi": "Finnish", "fr": "French",
    "gl": "Galician", "ka": "Georgian", "de": "German", "gu": "Gujarati", "ht": "Haitian Creole", "ha": "Hausa",
    "haw": "Hawaiian", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "is": "Icelandic", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "jw": "Javanese", "kn": "Kannada", "kk": "Kazakh", "km": "Khmer",
    "ko": "Korean", "lo": "Lao", "la": "Latin", "lv": "Latvian", "ln": "Lingala", "lt": "Lithuanian",
    "lb": "Luxembourgish", "mk": "Macedonian", "mg": "Malagasy", "ms": "Malay", "ml": "Malayalam",
    "mt": "Maltese", "mi": "Maori", "mr": "Marathi", "mn": "Mongolian", "ne": "Nepali", "no": "Norwegian",
    "nn": "Norwegian Nynorsk", "oc": "Occitan", "ps": "Pashto", "fa": "Persian", "pl": "Polish",
    "pt": "Portuguese", "pa": "Punjabi", "ro": "Romanian", "ru": "Russian", "sa": "Sanskrit", "sr": "Serbian",
    "sn": "Shona", "sd": "Sindhi", "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian", "so": "Somali",
    "es": "Spanish", "su": "Sundanese", "sw": "Swahili", "sv": "Swedish", "tl": "Tagalog", "tg": "Tajik",
    "ta": "Tamil", "tt": "Tatar", "te": "Telugu", "th": "Thai", "bo": "Tibetan", "tr": "Turkish",
    "tk": "Turkmen", "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese", "cy": "Welsh",
    "yi": "Yiddish", "yo": "Yoruba",
}

MAX_VERDICT_BINS = 20  # 40 s; the longest evidence and policy still fit the 4096 tokens that Ollama gives a model


@dataclass
class Settings:
    context: str = "shop"
    disabled: list[str] = field(default_factory=list)
    gpu: str = "auto"  # auto: the models that fit; off: none; or names, as in "asr,pitch"
    devices: dict[str, str] = field(default_factory=lambda: {s: "cpu" for s in SOURCES})  # set from gpu when the models are loaded

    sat_dir: str = str(ROOT.parent / "SAT")
    ast_model: str = "SAT_B_2s"

    asr_engine: str = "whisper"  # or openai
    asr_model: str = "large-v3"
    asr_compute: str = "int8_float16"
    asr_language: str = "auto"
    asr_step_sec: float = 1.0  # audio between two decodes; words appear while a sentence is still going on
    asr_beam: int = 1

    clap_model: str = "laion/larger_clap_music_and_speech"
    clap_threshold: float = 0.10
    clap_energy_gate_db: float = -55.0
    # Run CLAP and diarization only on bins the AST tagged as speech (paper, sec. 2.7).
    gate_on_speech: bool = False

    ast_step_sec: float = 0.5  # audio between two provisional AST results
    # Nothing is skipped when a model is slow; a replayed file waits instead.
    # At most this much audio is sent ahead of the last finished bin.
    max_ahead_sec: float = 6.0
    # Speaking rate is shown on the dashboard; the paper's LLM timeline omits it.
    rate_in_timeline: bool = False

    llm_backend: str = "openai"  # openai | ollama | none
    llm_model: str = OPENAI_LLMS[0]
    llm_url: str = "http://localhost:11434/v1"
    llm_timeout_sec: float = 60.0  # a local model may have to load first
    verdict_bins: int = 5  # what the verdict model reads: the current bin and those before it
    # Live alarm: on while this many of the latest bins are YES. A starting point, not tuned.
    alarm_yes: int = 2
    alarm_window_bins: int = 5

    def enabled_sources(self) -> list[str]:
        return [s for s in SOURCES if s not in self.disabled]

    @property
    def positive_ratio(self) -> float:
        """Share of hazardous bins that makes a session hazardous (paper, sec. 3.1)."""
        return positive_ratio(self.context)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Settings":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def positive_ratio(context: str) -> float:
    return 0.15 if context == "sports" else 0.10


def check_verdict_bins(value) -> int:
    try:
        bins = int(str(value))
    except ValueError:
        bins = 0
    if not 1 <= bins <= MAX_VERDICT_BINS:
        raise ValueError(f"Bins per verdict must be a whole number from 1 to {MAX_VERDICT_BINS}.")
    return bins


def contexts() -> list[str]:
    return sorted(p.stem for p in (PACKAGE / "prompts").glob("*.txt"))


def system_prompt(context: str) -> str:
    return (PACKAGE / "prompts" / f"{context}.txt").read_text(encoding="utf-8").strip()


def policy_summary(context: str) -> dict:
    """What the viewer reads about a policy. It is never sent to a model."""
    path = PACKAGE / "prompts" / f"{context}.summary.json"
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"name": context, "short": found.get("short", ""), "points": found.get("points", []), "limits": found.get("limits", []),
            "looks_back_bins": math.ceil(found.get("looks_back_sec", 0) / BIN_SEC), "hazardous_from_share": positive_ratio(context)}


def languages(asr_model: str) -> dict[str, str]:
    """On offer for a Whisper model. Only the v3 models know Cantonese; the others would silently hear nothing."""
    return {c: n for c, n in LANGUAGES.items() if c != "yue" or "v3" in asr_model or "turbo" in asr_model}
