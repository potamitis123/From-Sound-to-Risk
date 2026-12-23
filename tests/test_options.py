"""Which verdict model a run gets from the command line."""
import pytest

from audiosense.__main__ import parse_args
from audiosense.config import LOCAL_LLM, MAX_VERDICT_BINS, OPENAI_LLMS, PACKAGE, Settings
from audiosense.openai_api import api_key, base_url

LUNA = ("openai", OPENAI_LLMS[0])


@pytest.fixture
def options(monkeypatch, tmp_path):
    (tmp_path / "a.wav").touch()

    def parse(*args, key="sk-test"):
        monkeypatch.setenv("OPENAI_API_KEY", key)
        monkeypatch.setattr("sys.argv", ["run.py", str(tmp_path / "a.wav"), *args])
        a, s = parse_args()
        return (s.llm_backend, s.llm_model), a.notice, s.asr_engine
    return parse


def test_tests_cannot_reach_openai():
    assert not api_key() and base_url() == "http://127.0.0.1:9/v1"


def test_defaults(options):
    assert options() == options("--start") == (LUNA, "", "whisper")
    assert options("--llm", "ollama") == (("ollama", LOCAL_LLM), "", "whisper")


def test_a_local_model_name_is_never_sent_to_openai(options):
    assert options("--llm-model", "qwen3.5:4b", key="")[0] == ("ollama", "qwen3.5:4b")
    assert options("--llm-model", OPENAI_LLMS[0])[0] == LUNA
    assert options("--llm", "openai", "--llm-model", "gpt-other")[0] == ("openai", "gpt-other")


def test_without_a_key_the_panel_offers_the_local_model_and_says_why(options):
    model, notice, _ = options(key="")
    assert model == ("ollama", LOCAL_LLM) and "OPENAI_API_KEY" in notice and LOCAL_LLM in notice


@pytest.mark.parametrize("args", [["--start"], ["--exit-when-done"], ["--llm", "openai"], ["--llm-model", OPENAI_LLMS[0]]])
def test_without_a_key_nothing_is_switched_behind_your_back(options, capsys, args):
    with pytest.raises(SystemExit):
        options(*args, key="")
    assert "--llm ollama" in capsys.readouterr().err


def test_no_file_opens_the_first_page_and_a_batch_needs_no_file(monkeypatch, tmp_path):
    def parse(*args, key=""):
        monkeypatch.setenv("OPENAI_API_KEY", key)
        monkeypatch.setattr("sys.argv", ["run.py", *args])
        return parse_args()
    assert parse()[0].source is None
    assert parse("--batch", str(tmp_path), "--llm", "ollama")[0].batch == tmp_path
    for bad in (["--start"], ["--exit-when-done"], ["--batch", str(tmp_path)], ["mic", "--batch", str(tmp_path), "--llm", "ollama"]):
        with pytest.raises(SystemExit):  # the batch without a key would not have the default model
            parse(*bad)


def test_local_models_need_no_key(options):
    assert options("--start", "--llm", "ollama", key="")[1] == options("--start", "--llm", "none", key="")[1] == ""


def test_bins_per_verdict(options, monkeypatch, capsys):
    assert Settings().verdict_bins == 5
    options("--verdict-bins", "20")
    assert parse_args()[1].verdict_bins == 20
    for wrong in ("0", "21", "2.5", "x"):
        with pytest.raises(SystemExit):
            options("--verdict-bins", wrong)
        assert "whole number from 1 to 20" in capsys.readouterr().err
    assert f'max="{MAX_VERDICT_BINS}"' in (PACKAGE / "web" / "index.html").read_text(encoding="utf-8")
