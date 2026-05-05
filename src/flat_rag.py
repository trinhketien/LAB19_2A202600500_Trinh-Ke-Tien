"""Flat RAG baseline: in-memory cosine-similarity vector store over chunks."""
from __future__ import annotations

import numpy as np

from .llm_client import LLM


ANSWER_SYSTEM = """You are a precise question-answering assistant. Answer the user's question using ONLY the passages provided. If the passages do not contain enough information, say "I don't have enough information." Do not invent facts. Be concise."""


class FlatRAG:
    def __init__(self, llm: LLM, corpus: list[dict]):
        self.llm = llm
        self.corpus = corpus
        texts = [c["text"] for c in corpus]
        embs = llm.embed(texts, label="flat_index_embed")
        self.matrix = np.array(embs, dtype=np.float32)
        # L2-normalize for cosine via dot product
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True) + 1e-9
        self.matrix /= norms

    def retrieve(self, query: str, k: int = 4) -> list[dict]:
        q_emb = np.array(
            self.llm.embed([query], label="flat_query_embed")[0], dtype=np.float32
        )
        q_emb /= np.linalg.norm(q_emb) + 1e-9
        scores = self.matrix @ q_emb
        top_idx = np.argsort(-scores)[:k]
        return [
            {"chunk": self.corpus[i], "score": float(scores[i])} for i in top_idx
        ]

    def answer(self, query: str, k: int = 4) -> dict:
        hits = self.retrieve(query, k=k)
        ctx = "\n\n".join(
            f"[{h['chunk']['id']}]: {h['chunk']['text']}" for h in hits
        )
        user_prompt = f"Question: {query}\n\nPassages:\n{ctx}\n\nAnswer:"
        ans = self.llm.chat(ANSWER_SYSTEM, user_prompt, label="flatrag_gen")
        return {
            "answer": ans,
            "retrieved_ids": [h["chunk"]["id"] for h in hits],
            "scores": [h["score"] for h in hits],
        }
