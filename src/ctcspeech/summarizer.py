"""Summarization stage: turn-level, role-aware, with a deterministic baseline.

Two backends matter for the portfolio story:

* `ExtractiveSummarizer` - no weights, no GPU, runs in CI. It is also the honest
  floor: any generative model that cannot beat it on the factuality proxy is not
  shipping. It picks the sentences carrying the most request/resolution cues and
  the most named entities/numbers, which is what an agent actually skims for.
* `LocalCausalSummarizer` - a 7-8 B instruct model behind a role-labelled prompt,
  int8 on one 24 GB GPU, or a fine-tuned encoder-decoder (T5-base) if GPU memory
  is the constraint. The fine-tuning recipe is week 4.

Summaries are produced *per speaker run* (agent asks, customer explains, agent
commits), never per call, so attribution errors stay local to one run.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from ctcspeech.metrics import normalize, summary_factuality
from ctcspeech.types import Role, Summary, Turn

_COMMIT_CUES = re.compile(
    r"\b(i will|i.ll|let me|i.can|i.ve|we.ll|please|confirm|done|submitted|refund|"
    r"escalat\w+|account number|resolved|closure)\b", re.IGNORECASE)
_ISSUE_CUES = re.compile(
    r"\b(problem|issue|complain|not working|failed|charged|wrong|delay|cancel|refund)\b",
    re.IGNORECASE)
_SENT = re.compile(r"(?<=[.?!])\s+|(?<=[。！？])")


class Summarizer(Protocol):
    name: str

    def summarize(self, turns: Sequence[Turn], *, speaker: str, role: Role) -> Summary: ...


class ExtractiveSummarizer:
    """Lead-cue scoring baseline. Deterministic and cheap enough to run on every
    turn of every call, which makes it usable as the online fallback when the GPU
    is saturated."""

    name = "extractive"

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def score(self, sentence: str) -> float:
        s = sentence.strip()
        if not s:
            return 0.0
        words = len(s.split())
        cues = len(_COMMIT_CUES.findall(s)) + len(_ISSUE_CUES.findall(s))
        entities = len(re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", s))
        numbers = len(re.findall(r"\b\d[\d,.]*\b", s))
        return cues * 2.0 + entities * 1.0 + numbers * 1.0 - abs(words - 12) * 0.05

    def summarize(self, turns: Sequence[Turn], *, speaker: str, role: Role) -> Summary:
        text = " ".join(t.text for t in turns if t.text.strip())
        sentences = [s for s in _SENT.split(text) if s.strip()]
        ranked = sorted(range(len(sentences)), key=lambda i: -self.score(sentences[i]))
        picked = sorted(ranked[: self.max_sentences])
        body = " ".join(sentences[i] for i in picked) if picked else ""
        indexes = tuple(t.index for t in turns)
        return Summary(
            speaker=speaker, role=role, text=body, turn_indexes=indexes,
            model=self.name,
            # An empty body has no claims to check, so it has no grade: `Summary.factuality`
            # is `float | None` exactly for this, and 1.0 here would tell the reviewer the
            # summarizer produced a flawless summary when it produced nothing.
            factuality=summary_factuality(body, text).score if body else None,
        )


class LocalCausalSummarizer:
    """Instruct model run locally (vLLM/transformers int8). Prompt carries the
    role labels *and* the diarization confidence, so the model is told which
    speaker assignment is uncertain instead of being handed a confident lie."""

    name = "local_causal"

    TEMPLATE = (
        "You are a contact-centre analyst. Summarise the {role} side of this call "
        "in at most 2 sentences, present tense, third person ({speaker}).\n"
        "Rules: only facts stated in the transcript. Never invent amounts, dates, "
        "reference numbers or commitments. Redacted placeholders like <PHONE_NUMBER> "
        "are expected and must not be expanded.\n"
        "Uncertain speaker labels are written as speaker=review.\n\n"
        "TRANSCRIPT\n{transcript}\n\nSUMMARY:"
    )

    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct", *, max_new_tokens: int = 96,
                 endpoint: str = "http://localhost:8000/v1") -> None:
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.endpoint = endpoint

    def build_prompt(self, turns: Sequence[Turn], speaker: str, role: Role) -> str:
        lines = [f"[{t.role.value}] {t.speaker}: {t.text}" for t in turns if t.text]
        return self.TEMPLATE.format(role=role.value, speaker=speaker,
                                    transcript="\n".join(lines))

    def summarize(self, turns: Sequence[Turn], *, speaker: str, role: Role) -> Summary:
        source = " ".join(t.text for t in turns)
        try:  # prefer a local OpenAI-compatible endpoint (vLLM) if one is up
            import httpx

            resp = httpx.post(
                f"{self.endpoint}/completions",
                json={"model": self.model, "prompt": self.build_prompt(turns, speaker, role),
                      "max_tokens": self.max_new_tokens, "temperature": 0.1},
                timeout=20.0,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["text"].strip()
        except Exception as exc:
            raise NotImplementedError(
                "no local inference endpoint reachable at "
                f"{self.endpoint}: start vLLM (make gpu-serve) or install transformers "
                "int8 (requirements-gpu.txt). Week-4 work: the fine-tuned adapter "
                "(Earnings-22 style turn summaries as SFT targets) goes here."
            ) from exc
        return Summary(
            speaker=speaker, role=role, text=text,
            turn_indexes=tuple(t.index for t in turns), model=self.model,
            factuality=summary_factuality(text, source).score,
            unsupported_claims=summary_factuality(text, source).unsupported,
        )


def group_by_speaker(turns: Sequence[Turn], *, max_gap_s: float = 8.0,
                     max_group_s: float = 180.0) -> list[list[Turn]]:
    """Contiguous runs per speaker; the unit the summarizer consumes."""
    groups: list[list[Turn]] = []
    for turn in sorted(turns, key=lambda t: t.start):
        if groups and groups[-1][0].speaker == turn.speaker and \
                turn.start - groups[-1][-1].end <= max_gap_s and \
                turn.end - groups[-1][0].start <= max_group_s:
            groups[-1].append(turn)
        else:
            groups.append([turn])
    return groups


def per_call_digest(summaries: Sequence[Summary]) -> dict[str, object]:
    """The record an agent closes a ticket with: outcome, commitments, open items.

    `min_factuality` is the worst *graded* summary. Ungraded ones (no text produced) are
    skipped rather than floored to 1.0, which would hide a failed summariser, and null
    when nothing in the call was gradeable.
    """
    commitments = [s.text for s in summaries if s.role is Role.AGENT]
    requests = [s.text for s in summaries if s.role is Role.CUSTOMER]
    facts = " ".join(s.text for s in summaries)
    graded = [s.factuality for s in summaries if s.factuality is not None]
    return {
        "turns_summarized": len(summaries),
        "agent_commitments": commitments,
        "customer_asks": requests,
        "min_factuality": min(graded) if graded else None,
        "summaries_graded": len(graded),
        "token_len": len(normalize(facts).split()),
    }
