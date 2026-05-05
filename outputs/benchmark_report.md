# Lab Day 19 — GraphRAG vs Flat RAG Benchmark Report

## 1. Tổng quan kết quả

- **Số node trong KG**: 150
- **Số edge (triples)**: 207
- **Số connected components**: 14
- **Avg degree**: 2.76

## 2. Bảng so sánh tổng

| Metric | Flat RAG | GraphRAG | Δ |
|---|---|---|---|
| Avg score | 0.7 | 0.7 | **+0.000** |
| Hallucinations | 4/20 | 2/20 | — |
| Avg latency (s) | 1.57 | 2.37 | — |

## 3. Theo loại câu hỏi

| Loại | Flat RAG | GraphRAG | Δ |
|---|---|---|---|
| factoid | 1.0 | 1.0 | +0.000 |
| multi_hop | 0.625 | 0.625 | +0.000 |
| thematic | 0.5 | 0.5 | +0.000 |

## 4. Chi tiết 20 câu hỏi

| ID | Type | Flat | Graph | Winner | Question |
|---|---|---|---|---|---|
| q01 | factoid | 1.0 | 1.0 | tie | Who is the CEO of OpenAI? |
| q02 | factoid | 1.0 | 1.0 | tie | When was Anthropic founded and by whom? |
| q03 | factoid | 1.0 | 1.0 | tie | Who acquired DeepMind and in what year? |
| q04 | factoid | 1.0 | 1.0 | tie | Which company developed the Grok chatbot? |
| q05 | factoid | 1.0 | 1.0 | tie | Who founded Microsoft? |
| q06 | multi_hop | 0.5 | 0.5 | tie | Which AI companies were founded by people who previously worked at OpenAI? |
| q07 | multi_hop | 0.0 | 1.0 | 🏆 Graph | Who co-founded the Transformer paper Attention Is All You Need and later founded |
| q08 | multi_hop | 0.5 | 0.5 | tie | Which AI startups have founders who previously worked at DeepMind? |
| q09 | multi_hop | 1.0 | 1.0 | tie | How is Elon Musk connected to OpenAI and to xAI? |
| q10 | multi_hop | 0.5 | 0.5 | tie | Which companies has Microsoft invested in or hired leadership from? |
| q11 | multi_hop | 0.5 | 0.5 | tie | What is the connection between Ilya Sutskever and Geoffrey Hinton? |
| q12 | multi_hop | 1.0 | 1.0 | tie | Which AI labs has Nvidia invested in? |
| q13 | multi_hop | 1.0 | 0.5 | Flat | Which AI startup was founded by former Meta researchers who worked on LLaMA? |
| q14 | multi_hop | 0.5 | 0.5 | tie | Trace Andrej Karpathy's career across companies. |
| q15 | multi_hop | 0.5 | 0.5 | tie | Which 2018 Turing Award winners are mentioned and where did they work? |
| q16 | thematic | 0.5 | 0.5 | tie | Which companies are major competitors of OpenAI in the large language model spac |
| q17 | thematic | 0.5 | 0.5 | tie | Summarize the relationship between Google and major AI labs. |
| q18 | thematic | 0.5 | 0.5 | tie | Which French AI companies are mentioned and what are their products? |
| q19 | multi_hop | 1.0 | 0.5 | Flat | Who founded Safe Superintelligence and what was their previous role? |
| q20 | multi_hop | 0.5 | 0.5 | tie | Name AI startups co-founded by former Google or DeepMind employees. |

## 5. Phân tích Failure Modes

### 5.1 Flat RAG thua (1 câu)

**q07** — Who co-founded the Transformer paper Attention Is All You Need and later founded an AI startup?
- Reference: _Aidan Gomez was a co-author of Attention Is All You Need at Google Brain and later co-founded Cohere in 2019._
- Flat (0.0): I don't have enough information.
- Graph (1.0): Aidan Gomez co-founded the Transformer paper Attention Is All You Need and later founded the AI startup Cohere.

### 5.2 GraphRAG thua (2 câu)

**q13** — Which AI startup was founded by former Meta researchers who worked on LLaMA?
- Reference: _Mistral AI was co-founded by Guillaume Lample and TimothĂ©e Lacroix, who previously worked at Meta on the LLaMA model._
- Flat (1.0): Mistral AI is the startup founded by former Meta researchers who worked on LLaMA.
- Graph (0.5): Mistral AI was founded by former Meta researchers who worked on LLaMA.

**q19** — Who founded Safe Superintelligence and what was their previous role?
- Reference: _Safe Superintelligence was founded in June 2024 by Ilya Sutskever (co-founder and former Chief Scientist of OpenAI), Daniel Gross (previously a partner at Y Combinator), and Daniel Levy (previously at OpenAI)._
- Flat (1.0): Safe Superintelligence was founded by Ilya Sutskever, Daniel Gross, and Daniel Levy. Ilya Sutskever was previously the Chief Scientist of OpenAI, Daniel Gross was a partner at Y Combinator, and Daniel Levy worked at OpenAI before joining SSI.
- Graph (0.5): Ilya Sutskever founded Safe Superintelligence Inc. and was previously the Chief Scientist of OpenAI.

## 6. Chi phí (Token + Cost)

| Stage | Calls | Prompt tokens | Completion tokens | Time (s) | Cost (USD) |
|---|---|---|---|---|---|
| flat_index_embed | 1 | 1635 | 0 | 1.5 | $0.0000 |
| flat_query_embed | 20 | 237 | 0 | 5.7 | $0.0000 |
| flatrag_gen | 20 | 9521 | 750 | 25.7 | $0.0019 |
| query_ner | 20 | 1377 | 363 | 18.8 | $0.0004 |
| query_embed | 20 | 237 | 0 | 5.7 | $0.0000 |
| graphrag_gen | 20 | 34267 | 615 | 22.8 | $0.0055 |
| judge | 40 | 10325 | 1827 | 52.1 | $0.0026 |

**Total cost: $0.0105**, **141 calls**, **132.3s** total LLM time.

## 7. Visualization

![Knowledge Graph](graph.png)