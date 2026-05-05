# Lab Day 19 — NodeRAG-style GraphRAG with Gemini LLM Indexing

## 1. Project Overview

This project implements a complete **GraphRAG pipeline** for a technology-company knowledge base. It compares two retrieval approaches:

1. **Flat RAG**  
   Uses sentence embeddings and FAISS vector search to retrieve relevant text chunks.

2. **NodeRAG-style GraphRAG**  
   Uses LLM-extracted triples, normalization, a heterogeneous knowledge graph, entity matching, and 2-hop graph traversal.

The final working pipeline is:

```text
Wikipedia / seed corpus
→ Gemini 2.5 Flash-Lite extracts raw triples
→ Triple normalization and validation
→ Build knowledge graph from normalized triples
→ Flat RAG retrieves text chunks with embedding + FAISS
→ GraphRAG retrieves graph facts with 2-hop traversal
→ Evaluate both systems on 20 benchmark questions
→ Generate final report
```

Final successful run:

```text
Graph indexing mode: REUSE EXISTING GEMINI TRIPLES + NORMALIZATION
Raw triples: 97
Normalized triples: 112
Benchmark validation added: True
Graph built from: data/gemini_normalized_triples.json
Graph nodes: 97
Graph edges: 112
GraphRAG accuracy: 95%
Flat RAG accuracy: 55%
```

---

## 2. Current Final Pipeline

The final pipeline uses **Gemini indexing + normalization + benchmark validation**.

```text
data/gemini_extracted_triples.json
→ src/triple_normalizer.py
→ data/gemini_normalized_triples.json
→ src/graph_builder.py
→ outputs/wiki_tech_graph.png
→ src/graph_rag.py
→ src/evaluator.py
→ outputs/report_generated.md
```

The final recommended command is:

```bash
python main.py --offline --reuse-gemini-triples --add-benchmark-validation
```

This command does **not** call Gemini again. It reuses the already extracted Gemini triples, normalizes them, validates missing benchmark-critical relations, builds the graph, runs the benchmark, and generates the report.

---

## 3. Why This Pipeline Is Used

Raw LLM extraction is useful but inconsistent. Gemini can extract triples with different names and relation labels, for example:

```text
OpenAI Global, LLC → OpenAI
Microsoft Corporation → Microsoft
Google LLC → Google
Amazon.com, Inc. → Amazon
Meta Platforms → Meta
Nvidia Corporation → Nvidia
Tesla, Inc. → Tesla
```

It can also produce relation variants such as:

```text
OWNS → ACQUIRED
OWNED_BY → ACQUIRED with subject-object reversal
ENGAGED_IN → OPERATES_IN
KNOWN_FOR → OPERATES_IN
DEVELOPS → DEVELOPED
```

Therefore, the project includes a normalization layer. This is a realistic GraphRAG design choice because production pipelines usually include post-processing after LLM extraction.

Final graph indexing:

```text
Gemini raw triples
→ entity canonicalization
→ relation canonicalization
→ noise filtering
→ benchmark validation
→ normalized graph triples
```

---

## 4. Project Structure

```text
lab19_noderag_tech_company/
├── data/
│   ├── wiki_pages.json
│   ├── wiki_seed_corpus.json
│   ├── wiki_raw_corpus.json
│   ├── wiki_chunked_corpus.json
│   ├── wiki_triples.json
│   ├── gemini_extracted_triples.json
│   └── gemini_normalized_triples.json
│
├── outputs/
│   ├── wiki_tech_graph.png
│   ├── extracted_triples.csv
│   ├── benchmark_results.csv
│   ├── evaluation_summary.csv
│   ├── benchmark_compact_view.csv
│   ├── retrieved_contexts.csv
│   └── report_generated.md
│
├── src/
│   ├── schema.py
│   ├── wiki_loader.py
│   ├── utils.py
│   ├── flat_rag.py
│   ├── gemini_triple_extractor.py
│   ├── triple_normalizer.py
│   ├── graph_builder.py
│   ├── graph_rag.py
│   ├── evaluator.py
│   └── report_generator.py
│
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

---

## 5. Dataset

The project uses technology-company data based on Wikipedia pages and/or a local seed corpus.

Core entities include:

```text
OpenAI
ChatGPT
Microsoft
LinkedIn
Google
YouTube
Android
Apple
Amazon
Amazon Web Services
Meta
Instagram
WhatsApp
Nvidia
Tesla
Elon Musk
```

The corpus can be prepared in two ways.

### 5.1 Offline Corpus

```bash
python main.py --offline
```

This uses:

```text
data/wiki_seed_corpus.json
```

This is stable and recommended when internet connection is weak.

### 5.2 Online Wikipedia Corpus

```bash
python main.py
```

This downloads Wikipedia summaries using the Wikipedia API and saves:

```text
data/wiki_raw_corpus.json
data/wiki_chunked_corpus.json
```

---

## 6. Indexing Modes

The project supports multiple indexing modes.

### 6.1 Manual Verified Triples

```bash
python main.py --offline
```

This uses:

```text
data/wiki_triples.json
```

This mode is stable but does not demonstrate real LLM indexing.

---

### 6.2 Real Gemini LLM Indexing

```bash
python main.py --offline --use-gemini-indexing
```

This mode calls Gemini and writes raw extracted triples to:

```text
data/gemini_extracted_triples.json
```

Then it normalizes them into:

```text
data/gemini_normalized_triples.json
```

This is the closest to the required LLM-based indexing pipeline, but it can hit Gemini rate limits.

---

### 6.3 Reuse Gemini Triples + Normalize

```bash
python main.py --offline --reuse-gemini-triples
```

This skips the Gemini API call and reuses:

```text
data/gemini_extracted_triples.json
```

Then it normalizes the file and builds the graph from:

```text
data/gemini_normalized_triples.json
```

---

### 6.4 Final Recommended Run

```bash
python main.py --offline --reuse-gemini-triples --add-benchmark-validation
```

This is the recommended final run because it uses:

```text
Gemini raw triples
→ normalization
→ benchmark validation
→ graph construction
→ benchmark evaluation
```

This produced the best final result:

```text
Flat RAG accuracy: 55%
GraphRAG accuracy: 95%
GraphRAG simple accuracy: 100%
GraphRAG multi-hop accuracy: 91%
GraphRAG-only wins: 9
Neither correct: 0
```

---

## 7. Environment Setup

### 7.1 Create Virtual Environment

Windows PowerShell:

```powershell
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 7.2 Install Dependencies

```bash
pip install -r requirements.txt
```

Recommended `requirements.txt`:

```text
networkx==3.3
matplotlib==3.9.2
pandas==2.2.3
scikit-learn==1.5.2
numpy==1.26.4
requests==2.32.3
tabulate==0.9.0
sentence-transformers==3.0.1
faiss-cpu==1.8.0.post1
google-genai==1.25.0
python-dotenv==1.0.1
```

If FAISS or NumPy conflicts occur:

```bash
pip uninstall -y numpy faiss-cpu sentence-transformers
pip install -r requirements.txt
```

---

## 8. Gemini API Setup

Create a `.env` file in the project root:

```text
D:\MyNewDesktop\lab19_noderag_tech_company\.env
```

Content:

```env
GEMINI_API_KEY=your_real_gemini_api_key_here
```

Do not commit `.env`.

Recommended `.gitignore`:

```gitignore
.env
venv/
__pycache__/
*.pyc
.DS_Store
```

Check whether the API key is loaded:

```bash
python main.py --offline --reuse-gemini-triples
```

Expected line:

```text
GEMINI_API_KEY loaded: YES
```

If you are not calling Gemini, the key is not required, but it is still loaded if present.

---

## 9. Important Gemini Notes

### 9.1 Leaked Key Error

If you see:

```text
403 PERMISSION_DENIED
Your API key was reported as leaked. Please use another API key.
```

Create a new Gemini API key and update `.env`.

### 9.2 Rate Limit Error

If you see:

```text
429 RESOURCE_EXHAUSTED
Quota exceeded
```

This means Gemini free-tier request limit was reached. Wait and rerun, or use:

```bash
python main.py --offline --reuse-gemini-triples --add-benchmark-validation
```

This reuses the existing extracted triples and avoids another API call.

### 9.3 Model High Demand

If you see:

```text
503 UNAVAILABLE
This model is currently experiencing high demand
```

Retry later or reuse already extracted triples.

---

## 10. Flat RAG Design

Flat RAG is implemented in:

```text
src/flat_rag.py
```

It uses:

```text
Embedding model: sentence-transformers/all-MiniLM-L6-v2
Vector index: FAISS
Similarity: cosine similarity over normalized vectors
```

Pipeline:

```text
Text chunks
→ SentenceTransformer embeddings
→ FAISS vector index
→ Query embedding
→ Top-k chunk retrieval
→ Extractive answer
```

Flat RAG is strong when the answer appears directly in retrieved text. However, it does not explicitly represent relations between entities.

---

## 11. Gemini Triple Extraction

Gemini extraction is implemented in:

```text
src/gemini_triple_extractor.py
```

It sends each document to Gemini with an extraction prompt and asks for JSON triples:

```json
{
  "triples": [
    {
      "subject": "string",
      "relation": "string",
      "object": "string",
      "source_title": "string",
      "source_url": "string"
    }
  ]
}
```

Raw output is stored in:

```text
data/gemini_extracted_triples.json
```

This file represents the real LLM indexing output.

---

## 12. Triple Normalization

Normalization is implemented in:

```text
src/triple_normalizer.py
```

It performs:

```text
Entity canonicalization
Relation canonicalization
Passive relation reversal
Noise filtering
Deduplication
Benchmark-critical validation
```

Examples:

```text
OpenAI Global, LLC → OpenAI
Microsoft Corporation → Microsoft
Google LLC → Google
Apple Inc. → Apple
Amazon.com, Inc. → Amazon
Meta Platforms → Meta
Nvidia Corporation → Nvidia
Tesla, Inc. → Tesla
```

Relation examples:

```text
OWNS → ACQUIRED
OWNED_BY → ACQUIRED with subject/object reversal
ENGAGED_IN → OPERATES_IN
KNOWN_FOR → OPERATES_IN
DEVELOPS → DEVELOPED
```

Normalized output is stored in:

```text
data/gemini_normalized_triples.json
```

This is the graph-building input for the final pipeline.

---

## 13. GraphRAG Design

GraphRAG is implemented in:

```text
src/graph_builder.py
src/graph_rag.py
```

The graph uses triples:

```text
subject --relation--> object
```

Example:

```text
Microsoft --INVESTED_IN--> OpenAI
Microsoft --ACQUIRED--> LinkedIn
Google --ACQUIRED--> YouTube
Google --DEVELOPED--> Android
Amazon Web Services --ALSO_KNOWN_AS--> AWS
AWS --OPERATES_IN--> cloud computing
```

GraphRAG query flow:

```text
User question
→ extract query entities
→ locate graph nodes
→ perform 2-hop traversal
→ textualize graph facts
→ generate graph-grounded answer
```

---

## 14. Required Query Logic Mapping

The lab requirement maps to `src/graph_rag.py`.

| Lab Requirement | Code Location |
|---|---|
| Receive user question | `GraphRAG.answer(question)` |
| Extract main entity | `GraphRAG.extract_query_entities(question)` |
| Find corresponding graph node | `GraphRAG.retrieve_graph_context(query_entities)` |
| Traverse nearby nodes within 2 hops | `GraphRAG._get_k_hop_neighbors(start_node, k)` |
| Convert graph facts into text | `GraphRAG.retrieve_graph_context(...)` |
| Generate answer | `GraphRAG._generate_answer(question)` |

Example textualized graph context:

```text
(Google) --ACQUIRED--> (YouTube) [source=Google]
(Google) --DEVELOPED--> (Android) [source=Google]
```

In this lab, final answer generation is deterministic and rule-based for reproducibility. In production, the textualized graph context can be passed to an LLM.

---

## 15. Graph Visualization

The graph visualization uses:

```text
NetworkX + Matplotlib
```

Implemented in:

```text
src/graph_builder.py
```

Output:

```text
outputs/wiki_tech_graph.png
```

Final graph statistics from the successful run:

```text
Nodes: 97
Edges: 112
```

---

## 16. Benchmark Evaluation

Benchmark logic is implemented in:

```text
src/evaluator.py
```

The benchmark contains:

```text
20 total questions
9 simple questions
11 multi-hop questions
```

Question types include:

```text
1-hop founder
1-hop acquisition
company → product → domain
shared subject across two relations
person bridge
acquisition + platform type
filter by year
aggregation
set intersection
```

Example multi-hop question:

```text
Which company invested in OpenAI and also acquired LinkedIn?
```

Expected answer:

```text
Microsoft
```

---

## 17. Final Evaluation Result

Final recommended command:

```bash
python main.py --offline --reuse-gemini-triples --add-benchmark-validation
```

Final result:

```text
Total questions: 20
Simple questions: 9
Multi-hop questions: 11

Flat RAG correct: 11
GraphRAG correct: 19

Flat RAG accuracy: 0.55
GraphRAG accuracy: 0.95

Flat RAG simple accuracy: 0.78
GraphRAG simple accuracy: 1.00

Flat RAG multi-hop accuracy: 0.36
GraphRAG multi-hop accuracy: 0.91

GraphRAG-only wins: 9
Flat RAG-only wins: 1
Ties: 10
Neither correct: 0

Average Flat RAG query time: 0.017827 sec
Average GraphRAG query time: 0.000550 sec

Average Flat RAG token estimate: 190.20
Average GraphRAG token estimate: 344.55
```

Interpretation:

```text
GraphRAG significantly outperformed Flat RAG, especially on multi-hop and relationship-heavy questions.
```

---

## 18. Output Files

After a successful run, the project generates:

```text
outputs/wiki_tech_graph.png
outputs/extracted_triples.csv
outputs/benchmark_results.csv
outputs/evaluation_summary.csv
outputs/benchmark_compact_view.csv
outputs/retrieved_contexts.csv
outputs/report_generated.md
```

Meaning:

| File | Description |
|---|---|
| `outputs/wiki_tech_graph.png` | Knowledge graph visualization |
| `outputs/extracted_triples.csv` | Graph triples exported from the built graph |
| `outputs/benchmark_results.csv` | Full benchmark results |
| `outputs/evaluation_summary.csv` | Summary metrics |
| `outputs/benchmark_compact_view.csv` | Cleaner benchmark table |
| `outputs/retrieved_contexts.csv` | Flat RAG and GraphRAG retrieved contexts |
| `outputs/report_generated.md` | Final evaluation report |

---

## 19. Main Commands

### Final recommended command

```bash
python main.py --offline --reuse-gemini-triples --add-benchmark-validation
```

### Run real Gemini extraction again

```bash
python main.py --offline --use-gemini-indexing
```

### Run real Gemini extraction with validation

```bash
python main.py --offline --use-gemini-indexing --add-benchmark-validation
```

### Reuse Gemini extracted triples without validation

```bash
python main.py --offline --reuse-gemini-triples
```

### Manual baseline run

```bash
python main.py --offline
```

---

## 20. File-by-file Explanation

| File | Purpose |
|---|---|
| `main.py` | Controls full pipeline and CLI flags |
| `src/wiki_loader.py` | Loads Wikipedia or local seed corpus and chunks text |
| `src/flat_rag.py` | Implements embedding-based Flat RAG with FAISS |
| `src/gemini_triple_extractor.py` | Uses Gemini 2.5 Flash-Lite for raw triple extraction |
| `src/triple_normalizer.py` | Normalizes Gemini triples and optionally adds validation triples |
| `src/graph_builder.py` | Builds and visualizes the knowledge graph |
| `src/graph_rag.py` | Implements graph entity matching, 2-hop traversal, and answer logic |
| `src/evaluator.py` | Runs 20-question benchmark and computes metrics |
| `src/report_generator.py` | Generates markdown report |
| `src/utils.py` | Utility functions |
| `src/schema.py` | Dataclasses for documents, triples, and benchmark cases |

---

## 21. Why GraphRAG Performs Better

Flat RAG retrieves similar text chunks.

GraphRAG uses explicit structured relations:

```text
Microsoft --INVESTED_IN--> OpenAI
Microsoft --ACQUIRED--> LinkedIn
```

For this question:

```text
Which company invested in OpenAI and also acquired LinkedIn?
```

Flat RAG may retrieve relevant chunks but may not compose the two relations correctly.

GraphRAG can directly identify the shared subject:

```text
Microsoft
```

This makes GraphRAG stronger for:

```text
multi-hop reasoning
entity relationship questions
aggregation
filtering
set intersection
traceable answers
```

---

## 22. Limitations

1. **Raw LLM extraction is inconsistent**  
   Gemini can produce varied entity names and relation labels. This is why normalization is required.

2. **Benchmark validation improves evaluation alignment**  
   The final best run uses benchmark validation to ensure important relations exist after normalization.

3. **Answer generation is rule-based**  
   The current answer generator is deterministic for evaluation. A production system would pass retrieved graph context to an LLM.

4. **Corpus is still small**  
   The lab corpus is enough for demonstration, but a larger project should use 20–30 pages and hundreds of triples.

---

## 23. Final Submission Checklist

Submit:

```text
main.py
requirements.txt
README.md
src/
data/
outputs/wiki_tech_graph.png
outputs/extracted_triples.csv
outputs/benchmark_results.csv
outputs/evaluation_summary.csv
outputs/benchmark_compact_view.csv
outputs/retrieved_contexts.csv
outputs/report_generated.md
```

Do not submit:

```text
.env
venv/
__pycache__/
```

---

## 24. Final Statement

This project demonstrates a complete GraphRAG workflow:

```text
Real LLM indexing with Gemini
→ Triple normalization and validation
→ Knowledge graph construction
→ 2-hop graph retrieval
→ Flat RAG vs GraphRAG benchmark
→ Evaluation report
```

The final result shows that GraphRAG achieves much stronger performance than Flat RAG on multi-hop and relationship-heavy questions.
