# Lab Day 19: NodeRAG-style GraphRAG with Wikipedia Tech Company Corpus

## 1. Project Overview

This project compares two retrieval-augmented question answering approaches:

1. **Flat RAG** using sentence embeddings and FAISS vector search.
2. **NodeRAG-style GraphRAG** using a heterogeneous knowledge graph and 2-hop graph traversal.

The corpus is based on Wikipedia technology-company sources. The goal is to evaluate whether graph-based retrieval improves answer quality for multi-hop and relationship-heavy questions.

---

## 2. Lab Objectives

The project follows the required GraphRAG workflow:

```text
1. Receive a user question.
2. Extract the main entity or entities from the question.
3. Find matching graph nodes and traverse related nodes within a 2-hop range.
4. Convert graph facts into textual context and generate an answer.
5. Compare Flat RAG and GraphRAG using benchmark questions.
```

Required deliverables:

```text
1. Source code
2. Knowledge graph visualization
3. 20-question benchmark comparison table
4. Cost/time/token analysis report
```

---

## 3. Project Structure

```text
lab19_noderag_tech_company/
├── data/
│   ├── wiki_pages.json
│   ├── wiki_seed_corpus.json
│   ├── wiki_triples.json
│   ├── wiki_raw_corpus.json
│   └── wiki_chunked_corpus.json
│
├── outputs/
│   ├── wiki_tech_graph.png
│   ├── extracted_triples.csv
│   ├── benchmark_results.csv
│   ├── evaluation_summary.csv
│   └── report_generated.md
│
├── src/
│   ├── schema.py
│   ├── wiki_loader.py
│   ├── utils.py
│   ├── flat_rag.py
│   ├── graph_builder.py
│   ├── graph_rag.py
│   ├── evaluator.py
│   └── report_generator.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

## 4. Dataset and Running Modes

The dataset uses 10 Wikipedia technology-company sources:

```text
OpenAI
Microsoft
Google
Apple Inc.
Amazon
Meta Platforms
Nvidia
Tesla, Inc.
YouTube
LinkedIn
```

The project supports two corpus modes.

### 4.1 Online Wikipedia API Mode

When running:

```bash
python main.py
```

the system attempts to download Wikipedia page summaries through the Wikipedia REST API.

### 4.2 Offline Seed Corpus Mode

When running:

```bash
python main.py --offline
```

the system uses the local fallback corpus:

```text
data/wiki_seed_corpus.json
```

This is useful when the Wi-Fi connection is weak or Wikipedia requests fail.

---

## 5. System Design

### 5.1 Flat RAG

Flat RAG is implemented in:

```text
src/flat_rag.py
```

It uses:

```text
Embedding model: sentence-transformers/all-MiniLM-L6-v2
Vector index: FAISS
Similarity: cosine similarity through normalized vectors
```

Flat RAG pipeline:

```text
Wikipedia document
→ Text chunking
→ Sentence embedding
→ FAISS vector index
→ User question embedding
→ Top-k semantic retrieval
→ Extractive answer generation
```

Flat RAG is strong when the answer appears directly in retrieved text. However, it does not explicitly model entity-to-entity relationships.

### 5.2 GraphRAG / NodeRAG-style Design

GraphRAG is implemented in:

```text
src/graph_builder.py
src/graph_rag.py
```

The graph is built from manually verified Wikipedia-derived triples in:

```text
data/wiki_triples.json
```

Example triples:

```text
Microsoft --INVESTED_IN--> OpenAI
Microsoft --ACQUIRED--> LinkedIn
Google --ACQUIRED--> YouTube
Google --DEVELOPED--> Android
OpenAI --DEVELOPED--> ChatGPT
```

GraphRAG pipeline:

```text
Wikipedia-derived triples
→ Heterogeneous knowledge graph
→ User question
→ Query entity detection
→ 2-hop graph traversal
→ Relation-level context textualization
→ Graph-grounded answer generation
```

---

## 6. Required Query Logic Mapping

The required query logic is implemented in:

```text
src/graph_rag.py
```

| Lab Requirement | Code Location |
|---|---|
| Receive question | `GraphRAG.answer(question)` |
| Extract entities | `GraphRAG.extract_query_entities(question)` |
| Find graph nodes | `GraphRAG.retrieve_graph_context(query_entities)` |
| Traverse 2-hop neighborhood | `GraphRAG._get_k_hop_neighbors(start_node, k)` |
| Textualize graph facts | `GraphRAG.retrieve_graph_context(...)` |
| Generate answer | `GraphRAG._generate_answer(question)` |

For reproducibility, this lab uses a deterministic rule-based answer generator instead of calling an external LLM API. The graph facts are still textualized and could be sent to an LLM in a production version.

Example textualized context:

```text
(Google) --ACQUIRED--> (YouTube) [source=Google]
(Google) --DEVELOPED--> (Android) [source=Google]
```

---

## 7. Knowledge Graph

The graph contains node types such as:

```text
Company
Person
ProductOrPlatform
Year
Domain
```

Relations include:

```text
FOUNDED_BY
FOUNDED_IN
ACQUIRED
ACQUIRED_IN
DEVELOPED
INVESTED_IN
OPERATES_IN
ASSOCIATED_WITH
INSTANCE_OF
CREATED
ALSO_KNOWN_AS
FORMERLY_KNOWN_AS
```

The graph visualization is saved as:

```text
outputs/wiki_tech_graph.png
```

---

## 8. Benchmark Evaluation

Benchmark logic is implemented in:

```text
src/evaluator.py
```

The benchmark contains:

```text
20 total questions
9 simple 1-hop questions
11 multi-hop / relationship-heavy questions
```

Question types include founder lookup, acquisition lookup, product-domain reasoning, person bridge, year filtering, aggregation, and set intersection.

Example multi-hop question:

```text
Which company invested in OpenAI and also acquired LinkedIn?
```

Expected answer:

```text
Microsoft
```

---

## 9. Evaluation Metrics

The project evaluates both systems using:

```text
Correct answer count
Accuracy
Simple-question accuracy
Multi-hop-question accuracy
Winner distribution
Performance by reasoning type
Average query time
Estimated token usage
Failure/error analysis
```

Generated files:

```text
outputs/benchmark_results.csv
outputs/evaluation_summary.csv
outputs/report_generated.md
```

---

## 10. Setup Instructions

Create virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Recommended NumPy version for FAISS compatibility:

```text
numpy==1.26.4
```

If FAISS or NumPy conflicts occur:

```bash
pip uninstall -y numpy faiss-cpu sentence-transformers
pip install -r requirements.txt
```

---

## 11. Run Instructions

Recommended stable run:

```bash
python main.py --offline
```

Run with Wikipedia API:

```bash
python main.py
```

On the first run, the embedding model will be downloaded from Hugging Face:

```text
sentence-transformers/all-MiniLM-L6-v2
```

This can take time if the Wi-Fi connection is weak. After the first successful download, the model is cached locally and future runs are faster.

Non-fatal warnings may include:

```text
TRANSFORMERS_CACHE is deprecated
symlink warning on Windows
Retrying download from Hugging Face
```

---

## 12. Expected Outputs

After successful execution, the project creates:

```text
outputs/wiki_tech_graph.png
outputs/extracted_triples.csv
outputs/benchmark_results.csv
outputs/evaluation_summary.csv
outputs/report_generated.md
```

These are the main files to submit.

---

## 13. File-by-file Explanation

| File | Purpose |
|---|---|
| `main.py` | Runs the full pipeline: data prep, Flat RAG, GraphRAG, benchmark, report |
| `src/wiki_loader.py` | Downloads Wikipedia summaries, falls back to seed corpus, chunks text |
| `src/flat_rag.py` | Implements embedding-based Flat RAG with FAISS |
| `src/graph_builder.py` | Builds and visualizes the knowledge graph |
| `src/graph_rag.py` | Implements entity extraction, 2-hop traversal, textualization, and graph answer logic |
| `src/evaluator.py` | Runs the 20-question benchmark and scoring |
| `src/report_generator.py` | Generates the final markdown evaluation report |
| `src/utils.py` | Utility functions for loading, normalization, token estimate, and scoring |
| `src/schema.py` | Defines `Document`, `Triple`, and `BenchmarkCase` data structures |

---

## 14. Why GraphRAG Should Perform Better

Flat RAG retrieves semantically similar chunks.

GraphRAG uses explicit graph facts such as:

```text
Microsoft --INVESTED_IN--> OpenAI
Microsoft --ACQUIRED--> LinkedIn
```

For a question like:

```text
Which company invested in OpenAI and also acquired LinkedIn?
```

Flat RAG may retrieve relevant chunks but may not combine the two relationships correctly.

GraphRAG can directly identify the shared subject:

```text
Microsoft
```

This makes GraphRAG stronger for multi-hop reasoning, entity relationship questions, aggregation, filtering, set intersection, and traceable answers.

---

## 15. Limitations

This lab uses manually verified triples instead of fully automatic relation extraction. This improves reproducibility but is less scalable.

The answer generator is rule-based rather than a real LLM call. This makes evaluation deterministic, but a production system would normally send retrieved graph context to an LLM for natural language generation.

---

## 16. Future Improvements

Possible improvements:

```text
Use LLM-based triple extraction from Wikipedia text
Store graph in Neo4j
Use ChromaDB as an alternative vector store
Add OpenAI or local LLM generation
Add graph-based ranking
Add better entity linking and alias resolution
Add automatic precision/recall evaluation
```

---


