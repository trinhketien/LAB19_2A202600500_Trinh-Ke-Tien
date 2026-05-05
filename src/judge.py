"""LLM-as-judge for benchmark scoring."""
from __future__ import annotations

import json

from .llm_client import LLM


JUDGE_SYSTEM = """You are an impartial grader. Given a question, a reference (ground-truth) answer, and a candidate answer from a system, decide:
- correct: Does the candidate answer contain all the key facts in the reference (allowing rewording, partial credit if MOST key facts present)?
- score: 1.0 = fully correct/comprehensive, 0.5 = partially correct (some key facts missing or one wrong), 0.0 = wrong or "I don't have enough information".
- hallucination: true if the candidate fabricates a fact NOT in the reference (a substantively wrong claim, not just missing info).

Return STRICT JSON: {"score": <float>, "hallucination": <bool>, "reason": "<short reason>"}"""


def judge(llm: LLM, question: str, reference: str, candidate: str) -> dict:
    user = (
        f"Question: {question}\n\n"
        f"Reference answer: {reference}\n\n"
        f"Candidate answer: {candidate}\n\n"
        "Grade now."
    )
    raw = llm.chat(JUDGE_SYSTEM, user, label="judge", json_mode=True, model="gpt-4o-mini")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"score": 0.0, "hallucination": False, "reason": "judge parse error"}
