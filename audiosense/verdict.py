"""LLM verdicts over a rolling window, and the session-level decision.

A missing answer is never treated as "no hazard": failures, timeouts, skipped
bins and NO answers given without sound tags or words all become UNKNOWN.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .config import Settings, system_prompt
from .openai_api import api_key, base_url, redact

YES, NO, UNSURE, UNKNOWN = "YES", "NO", "UNSURE", "UNKNOWN"
SCORES = {YES: 1.0, NO: 0.0, UNSURE: 0.5, UNKNOWN: None}
# Above this share of UNKNOWN and UNSURE bins the session cannot be called clear.
MAX_UNKNOWN_SHARE = 0.20

INSTRUCTION = "Be brief. Reply strictly as: YES - <why>  or  NO - <why>. Keep under 25 words."
TASK = ("You are an audio surveillance agent. Audio classes and speech has been transcribed in labels together "
        "with argument and agitation/emotional flags.\n"
        "You need to decide if there is a hazardous or life threatening situation.\n"
        "Timeline (rolling window):\n")


@dataclass
class Verdict:
    label: str
    text: str
    proc_ms: float = 0.0
    model: str = ""
    answer: str = ""  # what the model said, before any rule changed the label
    unheard: list[str] = field(default_factory=list)  # quotes that are not in the evidence
    unheard_sounds: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return self.answer in ("", UNKNOWN)


def user_message(lines: list[str]) -> str:
    return TASK + "\n".join(f"- {ln}" for ln in lines) + "\n\n" + INSTRUCTION


def parse(text: str) -> str:
    t = (text or "").strip().lstrip("*\"' ").upper()
    if t.startswith("YES"):
        return YES
    if t.startswith("NO") and not t.startswith("NOT"):
        return NO
    return UNSURE if t else UNKNOWN


def plain(text: str) -> str:
    """Lower case words only, so that case, punctuation and the style of apostrophes do not matter."""
    return " ".join(re.findall(r"[^\W_]+", re.sub(r"['\u2018\u2019]", "", text.lower())))


QUOTED = re.compile(r"[\"\u201c]([^\"\u201c\u201d]+)[\"\u201d]|(?<!\w)[\u2018']([^\u2018]+?)[\u2019'](?!\w)")


def unheard_quotes(reason: str, lines: list[str], words: str = "") -> list[str]:
    """Phrases the model puts in quotation marks although they are nowhere in its evidence.

    Small models copy example phrases from the policy prompt ("don't move") as if they had been said.
    lines is what the model was shown; words is the running text of the same bins, for quotes
    that go across the border between two bins.
    """
    shown = [f" {plain(' '.join(lines))} ", f" {plain(words)} "]
    quotes = [q for pair in QUOTED.findall(reason) for q in pair]
    return [q for q in quotes if any(p and not any(f" {p} " in text for text in shown)
                                     for p in map(plain, re.split(r"\.\.\.|\u2026", q)))]


# What a reason may claim to have heard, and the evidence that would support it.
SOUND_CLAIMS = {
    "gunshot": (r"gun ?shots?|gunfire", r"gun|artillery|fusillade"),
    "glass": (r"glass", r"glass|shatter"),
    "explosion": (r"explosions?", r"explosion|boom|burst|eruption|artillery"),
    "scream": (r"scream\w*|shriek\w*", r"scream|shriek|yell|shout"),
    "siren": (r"sirens?", r"siren|alarm|emergency vehicle|police car|ambulance"),
    "impact": (r"impacts?", r"thump|thud|slap|smack|whack|thwack|bang|crash|smash|slam|hit\b|knock|break|crack|"
                            r"explosion|gun|punch|hammer|crush"),
}


def unheard_sounds(reason: str, lines: list[str]) -> list[str]:
    """Sounds a reason mentions without support in its evidence. A rough check, so it only warns."""
    evidence = " ".join(lines).lower()
    clauses = [c for c in re.split(r"[;,.+]", QUOTED.sub(" ", reason).lower()) if not re.search(r"\b(no|not|nor|without|lack\w*)\b", c)]
    return [name for name, (claim, support) in SOUND_CLAIMS.items()
            if any(re.search(rf"\b(?:{claim})\b", c) for c in clauses) and not re.search(rf"\b(?:{support})", evidence)]


class LLM:
    """Any OpenAI-compatible chat endpoint; local Ollama by default."""

    def __init__(self, settings: Settings, client=None):
        self.model = settings.llm_model  # a copy: the setting can change during a run
        self.system = system_prompt(settings.context)
        self.options = {}
        if client is None:
            from openai import OpenAI
            if settings.llm_backend == "openai":
                if not api_key():
                    raise ValueError("OpenAI needs the OPENAI_API_KEY environment variable.")
                client = OpenAI(api_key=api_key(), base_url=base_url(), timeout=20, max_retries=1)
                self.options = {"temperature": 0, "max_completion_tokens": 80}
                if not settings.llm_model.startswith("gpt-4"):
                    self.options["reasoning_effort"] = "none"  # reasoning would use up the 80 tokens
            else:
                client = OpenAI(base_url=settings.llm_url, api_key="ollama",
                                timeout=settings.llm_timeout_sec, max_retries=0)
                self.options = {"temperature": 0, "max_tokens": 80}
                if not settings.llm_model.startswith(("llama", "gemma2")):
                    self.options["reasoning_effort"] = "none"  # thinking would use up the 80 tokens
        self.client = client

    def ask(self, lines: list[str], gap: str = "", words: str = "") -> Verdict:
        """gap: why a NO cannot be trusted, if so. words: the speech in these lines as running text."""
        start = time.perf_counter()
        answer, unheard, sounds = "", [], []
        try:
            reply = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": self.system},
                          {"role": "user", "content": user_message(lines)}],
                **self.options)
            text = (reply.choices[0].message.content or "").strip()
            label = answer = parse(text)
            unheard = unheard_quotes(text, lines, words)
            sounds = unheard_sounds(text, lines) if answer == YES else []
            if label == UNKNOWN:
                text = "LLM returned an empty answer"
            elif label == NO and gap:
                label, text = UNKNOWN, f"{gap} for this bin, so NO is not trusted. LLM said: {text}"
            elif unheard:  # the reason rests on words that nobody was heard saying
                label = UNSURE
        except Exception as e:
            label, text = UNKNOWN, redact(f"LLM call failed: {type(e).__name__}: {e}")
        return Verdict(label, " ".join(text.split()), (time.perf_counter() - start) * 1000, self.model,
                       answer, unheard, sounds)


ALARM, NO_ALARM, CANNOT_JUDGE = "ALARM", "NO_ALARM", "CANNOT_JUDGE"


def live_alarm(changes: list[tuple[float, int, str]], needed: int, window: int) -> dict:
    """The alarm looks at the latest bins only, so quiet audio before them cannot hold it back.

    It is on while at least `needed` of the last `window` bins are YES. changes: (audio time, bin, label)
    in order of time; a bin that is judged again comes twice, and counts with its new label only from then on.
    Returns the present state and all alarms so far. The end of an alarm that is still on is None.
    """
    labels, alarms, recent, on = {}, [], [], False
    last = -1
    for t, k, label in changes:
        labels[k], last = label, max(last, k)
        recent = [labels[i] for i in range(last - window + 1, last + 1) if i in labels]
        was, on = on, recent.count(YES) >= needed
        if on and not was:
            alarms.append({"start": t, "end": None})
        elif was and not on:
            alarms[-1]["end"] = t
    if on:
        state = ALARM
    elif not recent or recent.count(UNKNOWN) + recent.count(UNSURE) > len(recent) / 2:
        state = CANNOT_JUDGE
    else:
        state = NO_ALARM
    return {"state": state, "yes": recent.count(YES), "needed": needed, "window": window, "alarms": alarms}


def session_state(labels: list[str], threshold: float) -> dict:
    """The paper's session verdict from the per-bin labels so far."""
    counts = {name: labels.count(name) for name in (YES, NO, UNSURE, UNKNOWN)}
    decided = len(labels) - counts[UNKNOWN]
    ratio = counts[YES] / decided if decided else 0.0
    if counts[YES] and ratio >= threshold:
        state = "HAZARD"
    elif not decided or (counts[UNKNOWN] + counts[UNSURE]) / len(labels) > MAX_UNKNOWN_SHARE:
        state = "UNKNOWN"
    else:
        state = "NO_HAZARD"
    return {"state": state, "ratio": round(ratio, 4), "threshold": threshold, "bins": len(labels), "counts": counts}
