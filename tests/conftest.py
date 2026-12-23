import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# OpenAI is the default verdict model. No test, nor a program it starts, may reach the paid service:
# there is no key, and the address leads nowhere. test_openai.py points both at a local stand-in.
os.environ.pop("OPENAI_API_KEY", None)
os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"
