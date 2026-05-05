"""GraphRAG retrieval: query → seed nodes → BFS depth-2 → textualization → LLM."""
from __future__ import annotations

import json
import re

import networkx as nx
import numpy as np

from .graph_builder import normalize
from .llm_client import LLM


_DATE_RE = re.compile(r"^\d{3,4}$")


def is_date_like(name: str) -> bool:
    return bool(_DATE_RE.match(name.strip()))


SEED_SYSTEM = """Extract the key named entities from the user question that should be looked up in a Knowledge Graph.
Return STRICT JSON: {"entities": ["Entity1", "Entity2", ...]}.
Use canonical full names, not pronouns."""


ANSWER_SYSTEM = """You are a precise question-answering assistant. Answer the user's question using ONLY the relationships listed in the provided context. If the context does not contain enough information, say "I don't have enough information." Do not invent facts. Be concise."""


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def extract_query_entities(llm: LLM, query: str) -> list[str]:
    raw = llm.chat(SEED_SYSTEM, query, label="query_ner", json_mode=True)
    try:
        return json.loads(raw).get("entities", [])
    except json.JSONDecodeError:
        return []


def find_seed_nodes(
    G: nx.MultiDiGraph,
    query_entities: list[str],
    query_embedding: np.ndarray | None = None,
    top_k_semantic: int = 6,
    sem_threshold: float = 0.45,
) -> list[str]:
    """Hybrid: exact/normalized name match first, then semantic similarity fallback.
    Date-only entities (e.g. "2015") are dropped — they create noise in BFS."""
    seeds: set[str] = set()

    # Exact / normalized match
    norm_to_node = {normalize(n): n for n in G.nodes}
    for q in query_entities:
        if is_date_like(q):
            continue
        n = normalize(q)
        if n in norm_to_node:
            seeds.add(norm_to_node[n])
            continue
        # substring fallback (only for multi-word queries to avoid noise)
        if len(n) >= 4:
            for nn, node in norm_to_node.items():
                if is_date_like(node):
                    continue
                if n in nn or nn in n:
                    seeds.add(node)

    # Always do semantic top-K to catch entities the query NER missed
    if query_embedding is not None:
        scored = []
        for node in G.nodes:
            if is_date_like(node):
                continue
            emb = G.nodes[node].get("embedding")
            if emb is None:
                continue
            scored.append((cosine_sim(query_embedding, emb), node))
        scored.sort(reverse=True)
        for score, node in scored[:top_k_semantic]:
            if score >= sem_threshold:
                seeds.add(node)

    return list(seeds)


def bfs_subgraph(
    G: nx.MultiDiGraph, seeds: list[str], depth: int = 2, max_edges: int = 200
) -> nx.MultiDiGraph:
    """BFS depth-N from seeds (treating graph as undirected for traversal)."""
    visited: set[str] = set()
    frontier: set[str] = set(s for s in seeds if s in G.nodes)
    visited.update(frontier)
    for _ in range(depth):
        next_frontier: set[str] = set()
        for node in frontier:
            for nbr in list(G.successors(node)) + list(G.predecessors(node)):
                if nbr not in visited:
                    next_frontier.add(nbr)
        visited.update(next_frontier)
        frontier = next_frontier
        if not frontier:
            break

    sub = G.subgraph(visited).copy()
    if sub.number_of_edges() > max_edges:
        # Keep edges incident to seeds first, then trim. Use stable sort key
        # without including the data-dict (dicts aren't comparable).
        seed_set = set(seeds)
        edges = list(sub.edges(keys=True, data=True))
        priority = []
        for u, v, k, d in edges:
            score = (u in seed_set) + (v in seed_set)
            priority.append((-score, u, v, k, d))  # negate for ascending sort
        priority.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
        keep = priority[:max_edges]
        sub = nx.MultiDiGraph()
        for n in visited:
            sub.add_node(n, **G.nodes[n])
        for _, u, v, k, d in keep:
            sub.add_edge(u, v, key=k, **d)
    return sub


def collect_source_chunks(
    G: nx.MultiDiGraph,
    sub: nx.MultiDiGraph,
    seeds: list[str],
    corpus_by_id: dict[str, str],
    max_chunks: int = 5,
) -> list[str]:
    """Best-practice: pull source chunks for seed nodes (and high-degree subgraph nodes).
    The lecture explicitly recommends keeping a pointer from graph node back to source chunk."""
    chunk_priority: dict[str, int] = {}
    # Seeds get highest priority
    for s in seeds:
        if s in G.nodes:
            for c in G.nodes[s].get("source_chunks", []):
                chunk_priority[c] = chunk_priority.get(c, 0) + 3
    # Other subgraph nodes contribute weakly
    for n in sub.nodes:
        if n in seeds:
            continue
        for c in G.nodes[n].get("source_chunks", []):
            chunk_priority[c] = chunk_priority.get(c, 0) + 1

    ordered = sorted(chunk_priority.items(), key=lambda x: (-x[1], x[0]))
    return [corpus_by_id[c] for c, _ in ordered[:max_chunks] if c in corpus_by_id]


def textualize(
    sub: nx.MultiDiGraph,
    source_chunks: list[str] | None = None,
) -> str:
    """Convert subgraph into natural-language facts for the LLM, plus source chunks."""
    parts: list[str] = []

    if sub.number_of_edges() > 0:
        parts.append("Relationships from knowledge graph:")
        pred_pretty = lambda p: p.replace("_", " ").lower()
        for u, v, k, d in sub.edges(keys=True, data=True):
            parts.append(f"- {u} {pred_pretty(d.get('predicate', k))} {v}.")
    else:
        parts.append("(no relationships found in the knowledge graph for this query)")

    if source_chunks:
        parts.append("\nSource passages:")
        for i, c in enumerate(source_chunks, 1):
            parts.append(f"[{i}] {c}")

    return "\n".join(parts)


def graphrag_answer(
    llm: LLM,
    G: nx.MultiDiGraph,
    query: str,
    corpus_by_id: dict[str, str] | None = None,
    depth: int = 2,
) -> dict:
    """Full GraphRAG pipeline. Returns dict with answer + diagnostics."""
    # 1. Query NER
    q_entities = extract_query_entities(llm, query)

    # 2. Embed query for hybrid seed
    q_emb = np.array(llm.embed([query], label="query_embed")[0], dtype=np.float32)

    # 3. Seed matching
    seeds = find_seed_nodes(G, q_entities, q_emb)

    # 4. BFS subgraph
    sub = bfs_subgraph(G, seeds, depth=depth)

    # 5. Pull source chunks for seeds (best-practice hybrid)
    src_chunks: list[str] = []
    if corpus_by_id is not None:
        src_chunks = collect_source_chunks(G, sub, seeds, corpus_by_id, max_chunks=7)

    # 6. Textualize
    context = textualize(sub, src_chunks)

    # 7. Generate
    user_prompt = f"Question: {query}\n\nContext:\n{context}\n\nAnswer:"
    answer = llm.chat(ANSWER_SYSTEM, user_prompt, label="graphrag_gen")

    return {
        "answer": answer,
        "query_entities": q_entities,
        "seeds": seeds,
        "subgraph_nodes": sub.number_of_nodes(),
        "subgraph_edges": sub.number_of_edges(),
        "num_source_chunks": len(src_chunks),
        "context": context,
    }
