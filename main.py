"""End-to-end Lab Day 19 runner.

Steps:
  1. Load corpus + benchmark questions.
  2. Run LLM extraction (cached if already done).
  3. Build NetworkX graph + node embeddings.
  4. Build Flat RAG baseline.
  5. Run 20 benchmark questions through both systems, judge with LLM.
  6. Save graph visualization, per-question CSV, and markdown report.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

from src.extractor import extract_corpus
from src.flat_rag import FlatRAG
from src.graph_builder import build_graph, graph_stats
from src.graphrag import graphrag_answer
from src.judge import judge
from src.llm_client import LLM
from src.visualize import draw_graph


ROOT = Path(__file__).parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
OUT = ROOT / "outputs"
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    print("=" * 60)
    print("LAB DAY 19 — GraphRAG vs Flat RAG benchmark")
    print("=" * 60)

    llm = LLM()

    # 1. Load data
    corpus = load_json(DATA / "tech_corpus.json")
    questions = load_json(DATA / "benchmark_questions.json")
    print(f"\n[1] Loaded corpus: {len(corpus)} chunks, {len(questions)} questions")

    # 2. Extraction (cached)
    extract_path = CACHE / "extractions.json"
    if extract_path.exists():
        print(f"[2] Using cached extraction at {extract_path.name}")
        extractions = load_json(extract_path)
    else:
        print("[2] Running LLM extraction...")
        t0 = time.perf_counter()
        extractions = extract_corpus(llm, corpus)
        print(f"    extracted in {time.perf_counter()-t0:.1f}s")
        save_json(extractions, extract_path)
    total_triples = sum(len(r["triples"]) for r in extractions)
    total_entities = sum(len(r["entities"]) for r in extractions)
    print(f"    {total_entities} entity mentions, {total_triples} raw triples")

    # 3. Build graph
    graph_path = CACHE / "graph.gpickle"
    if graph_path.exists():
        print(f"[3] Using cached graph at {graph_path.name}")
        with open(graph_path, "rb") as f:
            G = pickle.load(f)
    else:
        print("[3] Building NetworkX graph + node embeddings...")
        G = build_graph(extractions, llm=llm)
        with open(graph_path, "wb") as f:
            pickle.dump(G, f)
    stats = graph_stats(G)
    print(f"    {stats}")

    # 4. Flat RAG
    print("\n[4] Building Flat RAG (chunk embeddings)...")
    flat = FlatRAG(llm, corpus)

    # 5. Benchmark
    print("\n[5] Running benchmark on 20 questions...")
    corpus_by_id = {c["id"]: c["text"] for c in corpus}
    rows = []
    for q in questions:
        print(f"  - {q['id']} [{q['type']}]: {q['question'][:70]}...")

        # Flat RAG
        t0 = time.perf_counter()
        flat_out = flat.answer(q["question"], k=4)
        flat_lat = time.perf_counter() - t0

        # GraphRAG
        t0 = time.perf_counter()
        graph_out = graphrag_answer(
            llm, G, q["question"], corpus_by_id=corpus_by_id, depth=2
        )
        graph_lat = time.perf_counter() - t0

        # Judge both
        flat_judge = judge(llm, q["question"], q["ground_truth"], flat_out["answer"])
        graph_judge = judge(llm, q["question"], q["ground_truth"], graph_out["answer"])

        rows.append(
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "ground_truth": q["ground_truth"],
                "flat_answer": flat_out["answer"],
                "flat_score": flat_judge.get("score", 0.0),
                "flat_halluc": flat_judge.get("hallucination", False),
                "flat_latency": round(flat_lat, 2),
                "flat_retrieved": flat_out["retrieved_ids"],
                "graph_answer": graph_out["answer"],
                "graph_score": graph_judge.get("score", 0.0),
                "graph_halluc": graph_judge.get("hallucination", False),
                "graph_latency": round(graph_lat, 2),
                "graph_seeds": graph_out["seeds"],
                "graph_subgraph": (
                    graph_out["subgraph_nodes"],
                    graph_out["subgraph_edges"],
                ),
            }
        )

    save_json(rows, OUT / "benchmark_results.json")

    # 6. Visualize
    print("\n[6] Rendering graph visualization...")
    draw_graph(G, str(OUT / "graph.png"))
    print(f"    saved {OUT/'graph.png'}")

    # 7. Aggregate stats + report
    flat_avg = sum(r["flat_score"] for r in rows) / len(rows)
    graph_avg = sum(r["graph_score"] for r in rows) / len(rows)
    flat_halluc = sum(1 for r in rows if r["flat_halluc"])
    graph_halluc = sum(1 for r in rows if r["graph_halluc"])
    flat_lat_avg = sum(r["flat_latency"] for r in rows) / len(rows)
    graph_lat_avg = sum(r["graph_latency"] for r in rows) / len(rows)

    by_type = {}
    for r in rows:
        slot = by_type.setdefault(r["type"], {"flat": [], "graph": []})
        slot["flat"].append(r["flat_score"])
        slot["graph"].append(r["graph_score"])

    summary = {
        "graph_stats": stats,
        "flat_avg_score": round(flat_avg, 3),
        "graph_avg_score": round(graph_avg, 3),
        "delta": round(graph_avg - flat_avg, 3),
        "flat_hallucinations": flat_halluc,
        "graph_hallucinations": graph_halluc,
        "flat_avg_latency_s": round(flat_lat_avg, 2),
        "graph_avg_latency_s": round(graph_lat_avg, 2),
        "by_type": {
            t: {
                "flat": round(sum(v["flat"]) / len(v["flat"]), 3),
                "graph": round(sum(v["graph"]) / len(v["graph"]), 3),
            }
            for t, v in by_type.items()
        },
        "usage": llm.usage.by_label,
        "total_cost_usd": round(llm.usage.total_cost, 4),
        "total_calls": llm.usage.calls,
        "total_elapsed_s": round(llm.usage.elapsed, 1),
    }
    save_json(summary, OUT / "summary.json")

    # Markdown report
    write_report(rows, summary)

    print("\n" + "=" * 60)
    print("DONE.")
    print(f"  Flat RAG  avg score: {flat_avg:.3f}  (halluc: {flat_halluc}/{len(rows)})")
    print(f"  GraphRAG  avg score: {graph_avg:.3f}  (halluc: {graph_halluc}/{len(rows)})")
    print(f"  Delta:               +{(graph_avg-flat_avg)*100:.1f} pp")
    print(f"  Total cost:          ${llm.usage.total_cost:.4f}")
    print(f"  Total LLM calls:     {llm.usage.calls}")
    print(f"  Outputs saved to:    {OUT}")


def write_report(rows, summary):
    lines = []
    lines.append("# Lab Day 19 — GraphRAG vs Flat RAG Benchmark Report\n")
    lines.append("## 1. Tổng quan kết quả\n")
    lines.append(f"- **Số node trong KG**: {summary['graph_stats']['num_nodes']}")
    lines.append(f"- **Số edge (triples)**: {summary['graph_stats']['num_edges']}")
    lines.append(f"- **Số connected components**: {summary['graph_stats']['num_components']}")
    lines.append(f"- **Avg degree**: {summary['graph_stats']['avg_degree']:.2f}\n")

    lines.append("## 2. Bảng so sánh tổng\n")
    lines.append("| Metric | Flat RAG | GraphRAG | Δ |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| Avg score | {summary['flat_avg_score']} | {summary['graph_avg_score']} | "
        f"**{summary['delta']:+.3f}** |"
    )
    lines.append(
        f"| Hallucinations | {summary['flat_hallucinations']}/{len(rows)} | "
        f"{summary['graph_hallucinations']}/{len(rows)} | — |"
    )
    lines.append(
        f"| Avg latency (s) | {summary['flat_avg_latency_s']} | "
        f"{summary['graph_avg_latency_s']} | — |"
    )
    lines.append("")

    lines.append("## 3. Theo loại câu hỏi\n")
    lines.append("| Loại | Flat RAG | GraphRAG | Δ |")
    lines.append("|---|---|---|---|")
    for t, v in summary["by_type"].items():
        delta = v["graph"] - v["flat"]
        lines.append(f"| {t} | {v['flat']} | {v['graph']} | {delta:+.3f} |")
    lines.append("")

    lines.append("## 4. Chi tiết 20 câu hỏi\n")
    lines.append("| ID | Type | Flat | Graph | Winner | Question |")
    lines.append("|---|---|---|---|---|---|")
    for r in rows:
        if r["graph_score"] > r["flat_score"]:
            w = "🏆 Graph"
        elif r["flat_score"] > r["graph_score"]:
            w = "Flat"
        else:
            w = "tie"
        q_short = r["question"][:80].replace("|", "\\|")
        lines.append(
            f"| {r['id']} | {r['type']} | {r['flat_score']} | "
            f"{r['graph_score']} | {w} | {q_short} |"
        )
    lines.append("")

    lines.append("## 5. Phân tích Failure Modes\n")
    flat_fails = [r for r in rows if r["flat_score"] < r["graph_score"]]
    graph_fails = [r for r in rows if r["graph_score"] < r["flat_score"]]
    lines.append(f"### 5.1 Flat RAG thua ({len(flat_fails)} câu)")
    for r in flat_fails:
        lines.append(f"\n**{r['id']}** — {r['question']}")
        lines.append(f"- Reference: _{r['ground_truth']}_")
        lines.append(f"- Flat ({r['flat_score']}): {r['flat_answer']}")
        lines.append(f"- Graph ({r['graph_score']}): {r['graph_answer']}")
    if graph_fails:
        lines.append(f"\n### 5.2 GraphRAG thua ({len(graph_fails)} câu)")
        for r in graph_fails:
            lines.append(f"\n**{r['id']}** — {r['question']}")
            lines.append(f"- Reference: _{r['ground_truth']}_")
            lines.append(f"- Flat ({r['flat_score']}): {r['flat_answer']}")
            lines.append(f"- Graph ({r['graph_score']}): {r['graph_answer']}")

    lines.append("\n## 6. Chi phí (Token + Cost)\n")
    lines.append("| Stage | Calls | Prompt tokens | Completion tokens | Time (s) | Cost (USD) |")
    lines.append("|---|---|---|---|---|---|")
    for label, slot in summary["usage"].items():
        lines.append(
            f"| {label} | {slot['calls']} | {slot['prompt']} | "
            f"{slot['completion']} | {slot['elapsed']:.1f} | ${slot['cost']:.4f} |"
        )
    lines.append(f"\n**Total cost: ${summary['total_cost_usd']}**, "
                 f"**{summary['total_calls']} calls**, "
                 f"**{summary['total_elapsed_s']}s** total LLM time.")

    lines.append("\n## 7. Visualization\n")
    lines.append("![Knowledge Graph](graph.png)")

    out_path = OUT / "benchmark_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"    report saved to {out_path}")


if __name__ == "__main__":
    main()
