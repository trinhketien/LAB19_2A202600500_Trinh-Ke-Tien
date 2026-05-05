"""LLM-based NER + Relation Extraction.

For each chunk we ask the LLM to produce JSON with entities and triples.
We also ask it to do coreference resolution (resolve pronouns to canonical entities).
"""
from __future__ import annotations

import json
from typing import TypedDict

from .llm_client import LLM


class Triple(TypedDict):
    subject: str
    predicate: str
    object: str


SYSTEM_PROMPT = """You are an information extraction system for building a Knowledge Graph.

Given a passage, output a JSON object with two fields:
1. "entities": list of canonical entity names mentioned in the passage. Use the most specific full name (e.g. "Sam Altman" not "Altman", "OpenAI" not "the company"). Resolve pronouns (he, she, it) to their referent before extraction.
2. "triples": list of (subject, predicate, object) facts. Every subject and object MUST appear in "entities". Predicate is an UPPER_SNAKE_CASE verb-phrase like FOUNDED_BY, WORKED_AT, ACQUIRED_BY, INVESTED_IN, CEO_OF, BORN_IN, FOUNDED_IN_YEAR, DEVELOPED, CO_FOUNDED.

Rules:
- Use one canonical name per entity; do NOT include duplicates that differ only by case or abbreviation.
- For dates/years, you may use the year as an object entity (e.g. "2015").
- If a person worked at multiple places, output one triple per workplace.
- Do not invent facts not stated in the passage.
- Output STRICT JSON only, no commentary.

Example input: "OpenAI was founded in 2015 by Sam Altman and Elon Musk."
Example output:
{"entities": ["OpenAI", "Sam Altman", "Elon Musk", "2015"],
 "triples": [
   {"subject": "OpenAI", "predicate": "FOUNDED_BY", "object": "Sam Altman"},
   {"subject": "OpenAI", "predicate": "FOUNDED_BY", "object": "Elon Musk"},
   {"subject": "OpenAI", "predicate": "FOUNDED_IN_YEAR", "object": "2015"}
 ]}
"""


def extract_chunk(llm: LLM, text: str) -> dict:
    """Extract entities + triples from one chunk. Returns parsed JSON dict."""
    user = f"Passage:\n\"\"\"\n{text}\n\"\"\"\n\nReturn JSON now."
    raw = llm.chat(SYSTEM_PROMPT, user, label="extract", json_mode=True)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: empty
        return {"entities": [], "triples": []}


def extract_corpus(llm: LLM, corpus: list[dict]) -> list[dict]:
    """Run extraction over the full corpus.

    Returns a list of dicts: {chunk_id, text, entities, triples}.
    """
    results = []
    for chunk in corpus:
        out = extract_chunk(llm, chunk["text"])
        results.append(
            {
                "chunk_id": chunk["id"],
                "text": chunk["text"],
                "entities": out.get("entities", []),
                "triples": out.get("triples", []),
            }
        )
    return results
