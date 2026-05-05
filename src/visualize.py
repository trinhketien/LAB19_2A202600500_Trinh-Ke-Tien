"""Matplotlib visualization for the knowledge graph."""
from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx


def draw_graph(G: nx.MultiDiGraph, out_path: str, max_nodes: int = 60, title: str = "Tech Company Knowledge Graph"):
    """Render a readable subset of the graph (top-degree nodes if too large)."""
    if G.number_of_nodes() > max_nodes:
        # Keep top-degree nodes
        top = sorted(G.degree, key=lambda x: -x[1])[:max_nodes]
        keep = {n for n, _ in top}
        H = G.subgraph(keep).copy()
    else:
        H = G

    plt.figure(figsize=(18, 12))
    pos = nx.spring_layout(H, k=1.2, iterations=80, seed=42)

    # Color by degree
    degrees = dict(H.degree())
    node_sizes = [200 + 80 * degrees[n] for n in H.nodes]
    node_colors = [degrees[n] for n in H.nodes]

    nx.draw_networkx_nodes(
        H, pos, node_size=node_sizes, node_color=node_colors, cmap=plt.cm.viridis, alpha=0.85
    )
    nx.draw_networkx_labels(H, pos, font_size=8, font_weight="bold")

    # Draw edges (simplified, no key duplication)
    nx.draw_networkx_edges(
        H, pos, alpha=0.35, arrows=True, arrowsize=10, edge_color="gray", width=0.8
    )

    # Edge labels (predicate) — only for a subset to avoid clutter
    edge_labels = {}
    seen = set()
    for u, v, k, d in H.edges(keys=True, data=True):
        if (u, v) in seen:
            continue
        seen.add((u, v))
        edge_labels[(u, v)] = d.get("predicate", k)
    nx.draw_networkx_edge_labels(H, pos, edge_labels=edge_labels, font_size=6, alpha=0.7)

    plt.title(f"{title}\n({H.number_of_nodes()} nodes, {H.number_of_edges()} edges shown)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path
