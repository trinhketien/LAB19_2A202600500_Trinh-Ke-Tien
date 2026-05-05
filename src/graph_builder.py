"""Build NetworkX MultiDiGraph from extracted triples + add embeddings + dedup."""
from __future__ import annotations

import re
from collections import defaultdict

import networkx as nx
import numpy as np

from .llm_client import LLM


def normalize(name: str) -> str:
    """Lowercase + strip punctuation for matching keys."""
    s = name.lower().strip()
    s = re.sub(r"[\.\,\(\)\[\]\"']", "", s)
    s = re.sub(r"\s+", " ", s)
    # Drop leading articles
    s = re.sub(r"^(the|a|an) ", "", s)
    return s


def canonical_form(variants: list[str]) -> str:
    """Pick the longest variant as canonical (usually most specific)."""
    return max(variants, key=lambda v: (len(v), v))


def dedupe_entities(entity_lists: list[list[str]]) -> dict[str, str]:
    """String-matching dedup. Returns map: original_name -> canonical_name."""
    groups: dict[str, list[str]] = defaultdict(list)
    for ents in entity_lists:
        for e in ents:
            groups[normalize(e)].append(e)

    mapping: dict[str, str] = {}
    canonicals: dict[str, str] = {}  # normalized -> canonical
    for norm, variants in groups.items():
        canon = canonical_form(list(set(variants)))
        canonicals[norm] = canon
        for v in variants:
            mapping[v] = canon
    return mapping


def build_graph(extraction_results: list[dict], llm: LLM | None = None) -> nx.MultiDiGraph:
    """Build the KG. Each node carries description text; each edge carries source chunk id."""
    G = nx.MultiDiGraph()

    # 1. Dedup entities globally
    entity_mapping = dedupe_entities([r["entities"] for r in extraction_results])

    # 2. Add nodes with provenance + accumulated description
    node_descriptions: dict[str, list[str]] = defaultdict(list)
    node_chunks: dict[str, set] = defaultdict(set)
    for r in extraction_results:
        for e in r["entities"]:
            canon = entity_mapping.get(e, e)
            node_descriptions[canon].append(r["text"])
            node_chunks[canon].add(r["chunk_id"])

    for node, descs in node_descriptions.items():
        G.add_node(
            node,
            description=" ".join(descs[:3]),  # cap to avoid super-context
            source_chunks=sorted(node_chunks[node]),
        )

    # 3. Add edges
    for r in extraction_results:
        for t in r["triples"]:
            s = entity_mapping.get(t["subject"], t["subject"])
            o = entity_mapping.get(t["object"], t["object"])
            p = t["predicate"]
            if s not in G.nodes:
                G.add_node(s, description="", source_chunks=[r["chunk_id"]])
            if o not in G.nodes:
                G.add_node(o, description="", source_chunks=[r["chunk_id"]])
            G.add_edge(s, o, key=p, predicate=p, source_chunk=r["chunk_id"])

    # 4. Embed every node label (and short description) for hybrid seed matching
    if llm is not None:
        nodes = list(G.nodes)
        # Combine name + truncated description for richer embeddings
        embed_inputs = []
        for n in nodes:
            desc = G.nodes[n].get("description", "")
            embed_inputs.append(f"{n}. {desc[:300]}".strip())
        # Batch embed (OpenAI accepts list)
        embs = llm.embed(embed_inputs, label="node_embed")
        for n, emb in zip(nodes, embs):
            G.nodes[n]["embedding"] = np.array(emb, dtype=np.float32)

    return G


def graph_stats(G: nx.MultiDiGraph) -> dict:
    return {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "num_components": nx.number_weakly_connected_components(G),
        "avg_degree": (
            sum(dict(G.degree()).values()) / max(1, G.number_of_nodes())
        ),
    }
