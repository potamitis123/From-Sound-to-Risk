"""What both OpenAI options share. The key is read here, on this computer, and goes nowhere but to OpenAI."""
from __future__ import annotations

import os
import re


def api_key() -> str:
    return os.environ.get("OPENAI_API_KEY", "").strip()


def base_url() -> str:
    return (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")


def redact(text: str) -> str:
    """OpenAI's error messages repeat part of the key; keep it out of logs, files and the browser."""
    if api_key():
        text = text.replace(api_key(), "[key]")
    return re.sub(r"\bsk-[\w*.-]+", "[key]", text)
