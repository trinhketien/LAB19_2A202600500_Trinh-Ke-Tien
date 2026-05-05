# Lab Day 19 — GraphRAG vs Flat RAG

End-to-end implementation of a GraphRAG pipeline benchmarked against a Flat RAG
baseline, on a hand-built Tech Company Corpus (18 chunks about OpenAI, Anthropic,
DeepMind, Google Brain, Meta, Mistral, Hugging Face, Cohere, etc.).

## Cấu trúc

```
Day19/
├── data/
│   ├── tech_corpus.json          # 18 đoạn về AI companies
│   └── benchmark_questions.json  # 20 câu hỏi (5 factoid / 10 multi-hop / 5 thematic)
├── src/
│   ├── llm_client.py             # OpenAI wrapper + token/cost tracking
│   ├── extractor.py              # LLM-based NER + Relation Extraction → triples
│   ├── graph_builder.py          # NetworkX MultiDiGraph + dedup + node embeddings
│   ├── graphrag.py               # 5 bước: query NER → seed → BFS → textualize → LLM
│   ├── flat_rag.py               # Baseline: in-memory cosine top-K
│   ├── judge.py                  # LLM-as-judge scoring
│   └── visualize.py              # Matplotlib graph rendering
├── cache/                        # Cached extractions + pickled graph
├── outputs/                      # benchmark_results.json, summary.json, report.md, graph.png
├── main.py                       # End-to-end runner
├── requirements.txt
├── .env.example
└── README.md
```

## Cách chạy

```powershell
# 1. Clone, cd vào Day19/
python -m pip install -r requirements.txt

# 2. Copy .env.example → .env và đặt OPENAI_API_KEY
copy .env.example .env

# 3. Run end-to-end (extraction → graph → benchmark → report)
python main.py
```

Lần đầu mất ~2 phút (extraction tốn thời gian nhất). Lần thứ 2 trở đi, extraction +
graph được cache lại nên benchmark chỉ tốn ~1 phút.

## Kiến trúc

### 1. Indexing (`extractor.py` + `graph_builder.py`)

Cho mỗi chunk văn bản, prompt LLM trả về JSON gồm:
- `entities`: danh sách thực thể chuẩn hoá (đã coreference resolution).
- `triples`: list of `(subject, predicate, object)`.

Predicate dùng UPPER_SNAKE_CASE (FOUNDED_BY, WORKED_AT, INVESTED_IN, ACQUIRED_BY...).

Entities được dedup bằng normalize (lowercase + strip articles/punctuation). Mỗi
node được gắn:
- `description`: text từ các chunk có chứa entity đó
- `source_chunks`: list chunk_id (pointer ngược lại — best-practice từ slide)
- `embedding`: vector từ `text-embedding-3-small`

### 2. GraphRAG retrieval (`graphrag.py`)

Pipeline 5 bước theo slide:

1. **Query Processing** — LLM trích entity từ câu hỏi.
2. **Seed Node Matching** — hybrid:
   - Exact/normalized name match
   - Substring match cho entity ≥ 4 ký tự
   - Semantic top-K (cosine ≥ 0.45) bằng query embedding
   - Lọc bỏ date-only nodes (e.g. "2015") khỏi seeds — giảm nhiễu BFS
3. **BFS Traversal** depth=2, cap 200 cạnh (ưu tiên cạnh kề seed để tránh super-node).
4. **Textualization** — gồm 2 phần:
   - Triples từ subgraph (`A founded by B.`)
   - 7 source chunks ưu tiên cao nhất (seed nodes contributing × 3 weight)
5. **Generation** — LLM với prompt "trả lời CHỈ dùng context, không bịa".

### 3. Flat RAG baseline (`flat_rag.py`)

In-memory cosine similarity over chunk embeddings. Top-K = 4. Same answer prompt
như GraphRAG để so sánh công bằng.

### 4. Evaluation (`judge.py`)

LLM-as-judge: cho điểm 0.0/0.5/1.0 + flag hallucination. Same judge model cho
cả 2 system → công bằng.

## Kết quả benchmark (20 câu)

| Metric | Flat RAG | GraphRAG | Δ |
|---|---|---|---|
| Avg score | **0.700** | **0.700** | 0.0 |
| Hallucinations | **4/20** | **2/20** | **−50%** |
| Avg latency (s) | 1.57 | 2.37 | +0.80s |
| Total cost (USD) | — | — | $0.0105 (full run) |

### Theo loại câu hỏi

| Loại | Flat | Graph |
|---|---|---|
| factoid (5 câu) | 1.000 | 1.000 |
| multi_hop (10 câu) | 0.625 | 0.625 |
| thematic (5 câu) | 0.500 | 0.500 |

### Win/loss table

| Winner | Count |
|---|---|
| GraphRAG | 1 (q07) |
| Flat RAG | 2 (q13, q19) |
| Tie | 17 |

### Phân tích

**Q07 (signature GraphRAG win):**
> "Who co-founded the Transformer paper Attention Is All You Need and later founded an AI startup?"

- **Flat RAG (0.0)**: "I don't have enough information." — top-4 retrieval lấy
  được doc Google Brain (có Aidan Gomez) nhưng không lấy được doc Cohere. Vì
  similarity của câu hỏi với "Cohere is a Canadian AI company..." thấp hơn các
  doc khác.
- **GraphRAG (1.0)**: trả lời đúng "Aidan Gomez co-founded the Transformer paper
  ... and later founded Cohere." — vì BFS từ seed `Aidan Gomez` đi qua cả 2 doc
  thông qua node Aidan Gomez (source_chunks chứa cả doc_04 và doc_07).

Đây là pattern slide đã mô tả: *Flat RAG chỉ nhìn theo similarity của chunk; quan
hệ giữa entity nằm ở cấu trúc, không ở embedding similarity.*

**Tại sao multi-hop không vượt +20% như target?**

Corpus chỉ có 18 doc. Flat RAG top-K=4 nghĩa là retrieve ~22% corpus mỗi câu —
đủ cao để bắt được đa số multi-hop chain. Trên corpus thật (hàng nghìn doc),
top-4 chỉ là 0.4% và GraphRAG sẽ vượt trội rõ rệt hơn (chính lecture nói +40% và
2-3x).

**Hallucination giảm 50%** lại là bằng chứng rõ ràng cho giá trị GraphRAG ngay
cả ở scale nhỏ này: cấu trúc graph gò LLM phải bám vào triple/edge đã được trích
xuất, không bịa thêm các quan hệ.

## Chi phí

Indexing (one-time, cached):
- 18 chunks × ~1 LLM call extraction + 1 batch embed = ~$0.005

Per query (GraphRAG): ~$0.0006/câu vs Flat RAG ~$0.0001/câu — GraphRAG ~6x đắt
hơn ở query time nhưng vẫn rẻ tuyệt đối.

Toàn bộ run 20 câu (cả 2 system + judge): **$0.0105** với gpt-4o-mini.

## Failure modes quan sát được

1. **Q08** (DeepMind chain): GraphRAG miss vì "Google DeepMind" và "DeepMind"
   là 2 node tách biệt sau extraction — entity disambiguation chưa đủ tốt. Cần
   fuzzy merge "X" và "Google X".
2. **Q19** (Safe Superintelligence): subgraph không lấy được đầy đủ vai trò trước
   đó của các founder — cần depth=3 hoặc bám sát node ít kết nối.
3. **Q13**: Flat trả lời cụ thể "Mistral AI" + danh sách founder, GraphRAG trả
   lời ngắn hơn vì textualization chỉ list triple ngắn. Cải thiện được bằng
   prompt yêu cầu liệt kê đầy đủ founder.
4. **Thematic queries (q16, q17, q18)**: cả 2 system đều partial — câu thematic
   cần MS GraphRAG community summaries (slide chương 4) chứ chưa thể giải
   quyết bằng BFS thuần.

## Deliverables (theo Lab PDF)

- ✅ Mã nguồn (`.py`)
- ✅ Knowledge graph visualization → `outputs/graph.png`
- ✅ Bảng so sánh 20 câu → `outputs/benchmark_report.md` + `benchmark_results.json`
- ✅ Phân tích chi phí → `outputs/summary.json` (token usage by stage)

## Hạn chế & hướng cải tiến

1. **Entity disambiguation** vẫn dùng string-matching đơn giản. Nâng cấp: vector
   similarity + LLM merge prompt cho các cặp gần.
2. **Coreference resolution** đang chỉ làm trong cùng prompt extraction — chưa
   giải quyết coref xuyên chunk.
3. Chưa implement **community detection** (Leiden) như MS GraphRAG để hỗ trợ
   thematic query.
4. Có thể thêm **Neo4j export** để visualize tương tác bằng Browser/Bloom.
