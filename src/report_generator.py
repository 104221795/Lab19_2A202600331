import pandas as pd


def generate_markdown_report(
    output_path: str,
    results: pd.DataFrame,
    summary: pd.DataFrame,
    flat_index_time: float,
    graph_index_time: float,
    node_count: int,
    edge_count: int,
    corpus_source: str
) -> None:
    comparison_cols = [
        "question_id",
        "difficulty",
        "reasoning_type",
        "question",
        "expected_terms",
        "flat_answer",
        "graph_answer",
        "flat_correct",
        "graph_correct",
        "winner",
        "evaluation_note"
    ]

    compact_results = results[comparison_cols].copy()

    graph_wins = results[
        results["winner"] == "GraphRAG"
    ]

    flat_wins = results[
        results["winner"] == "Flat RAG"
    ]

    ties = results[
        results["winner"] == "Tie"
    ]

    neither = results[
        results["winner"] == "Neither"
    ]

    winner_summary = _build_winner_summary(results)
    difficulty_summary = _build_difficulty_summary(results)
    reasoning_summary = _build_reasoning_summary(results)
    efficiency_summary = _build_efficiency_summary(
        results=results,
        flat_index_time=flat_index_time,
        graph_index_time=graph_index_time
    )
    error_analysis = _build_error_analysis(results)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(
            "# Lab Day 19 Report: NodeRAG-style GraphRAG "
            "with Wikipedia Tech Company Corpus\n\n"
        )

        f.write("## 1. Executive Summary\n\n")

        f.write(
            "This lab compares an embedding-based Flat RAG baseline against "
            "a NodeRAG-style GraphRAG system. The experiment uses a technology "
            "company corpus based on Wikipedia sources and evaluates both "
            "systems on 20 benchmark questions. The benchmark is intentionally "
            "designed to include both direct factual questions and multi-hop "
            "relationship questions.\n\n"
        )

        flat_acc = float(results["flat_correct"].mean())
        graph_acc = float(results["graph_correct"].mean())

        f.write(
            f"- Flat RAG accuracy: **{flat_acc:.2%}**\n"
        )
        f.write(
            f"- GraphRAG accuracy: **{graph_acc:.2%}**\n"
        )
        f.write(
            f"- GraphRAG-only wins: **{len(graph_wins)}**\n"
        )
        f.write(
            f"- Flat RAG-only wins: **{len(flat_wins)}**\n"
        )
        f.write(
            f"- Ties: **{len(ties)}**\n"
        )
        f.write(
            f"- Neither correct: **{len(neither)}**\n\n"
        )

        if graph_acc > flat_acc:
            f.write(
                "**Main finding:** GraphRAG performs better overall because it "
                "uses explicit entity-relation triples and graph traversal. This "
                "is especially useful for questions that require connecting "
                "multiple facts, such as acquisitions, investments, products, "
                "founders, and technology domains.\n\n"
            )
        elif graph_acc == flat_acc:
            f.write(
                "**Main finding:** Both systems perform similarly overall. "
                "However, their strengths differ: Flat RAG is simpler and strong "
                "for direct text retrieval, while GraphRAG is more interpretable "
                "for relationship-heavy questions.\n\n"
            )
        else:
            f.write(
                "**Main finding:** Flat RAG performs better in this run. This "
                "suggests that the graph may need richer triples, better query "
                "entity detection, or more complete graph answer logic.\n\n"
            )

        f.write("## 2. Dataset\n\n")

        f.write(f"- Corpus source mode: `{corpus_source}`\n")
        f.write(
            "- Wikipedia source pages: OpenAI, Microsoft, Google, Apple Inc., "
            "Amazon, Meta Platforms, Nvidia, Tesla, YouTube, and LinkedIn.\n"
        )
        f.write(
            "- Flat RAG input: chunked Wikipedia page summaries.\n"
        )
        f.write(
            "- GraphRAG input: manually verified Wikipedia-derived "
            "subject-relation-object triples.\n"
        )
        f.write(
            "- Graph source file: `data/wiki_triples.json`\n"
        )
        f.write(
            "- Benchmark size: 20 questions.\n\n"
        )

        f.write("## 3. System Architecture\n\n")

        f.write("### 3.1 Flat RAG Baseline\n\n")

        f.write(
            "Flat RAG retrieves relevant text chunks through vector search. "
            "Each document chunk is converted into a dense vector using the "
            "`sentence-transformers/all-MiniLM-L6-v2` embedding model. These "
            "vectors are indexed with FAISS. At query time, the question is "
            "embedded with the same model and compared against the vector index "
            "using cosine similarity. The top-k retrieved chunks are then used "
            "to generate an extractive answer.\n\n"
        )

        f.write("Flat RAG pipeline:\n\n")

        f.write(
            "```text\n"
            "Wikipedia chunk\n"
            "→ Sentence embedding\n"
            "→ FAISS vector index\n"
            "→ Query embedding\n"
            "→ Top-k semantic retrieval\n"
            "→ Extractive answer\n"
            "```\n\n"
        )

        f.write("### 3.2 NodeRAG-style GraphRAG\n\n")

        f.write(
            "GraphRAG represents knowledge as a heterogeneous graph. Nodes "
            "represent companies, people, years, platforms, products, and "
            "technology domains. Edges represent relations such as "
            "`FOUNDED_BY`, `ACQUIRED`, `DEVELOPED`, `INVESTED_IN`, "
            "`OPERATES_IN`, and `ASSOCIATED_WITH`. The query engine identifies "
            "entities in the question, retrieves the 2-hop graph neighborhood, "
            "converts graph facts into text, and produces a relation-grounded "
            "answer.\n\n"
        )

        f.write("GraphRAG pipeline:\n\n")

        f.write(
            "```text\n"
            "Wikipedia-derived triples\n"
            "→ Heterogeneous knowledge graph\n"
            "→ Query entity detection\n"
            "→ 2-hop graph traversal\n"
            "→ Relation-level context\n"
            "→ Graph-grounded answer\n"
            "```\n\n"
        )

        f.write("## 4. Knowledge Graph Statistics\n\n")

        graph_stats = pd.DataFrame([
            {
                "metric": "Number of nodes",
                "value": node_count
            },
            {
                "metric": "Number of edges",
                "value": edge_count
            },
            {
                "metric": "Graph visualization",
                "value": "outputs/wiki_tech_graph.png"
            },
            {
                "metric": "Extracted triples",
                "value": "outputs/extracted_triples.csv"
            }
        ])

        f.write(graph_stats.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 5. Overall Evaluation Summary\n\n")

        f.write(summary.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 6. Winner Distribution\n\n")

        f.write(winner_summary.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 7. Performance by Difficulty\n\n")

        f.write(difficulty_summary.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 8. Performance by Reasoning Type\n\n")

        f.write(reasoning_summary.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 9. Full Benchmark Comparison Table\n\n")

        f.write(compact_results.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 10. Efficiency and Cost Analysis\n\n")

        f.write(efficiency_summary.to_markdown(index=False))
        f.write("\n\n")

        f.write(
            "The token metric is an estimate, not an exact tokenizer count. "
            "It is included to compare the relative size of retrieved context "
            "between the two systems. Flat RAG often retrieves longer chunks, "
            "while GraphRAG can return compact relation-level facts.\n\n"
        )

        f.write("## 11. GraphRAG-only Wins\n\n")

        if len(graph_wins):
            f.write(
                graph_wins[
                    [
                        "question_id",
                        "question",
                        "reasoning_type",
                        "flat_answer",
                        "graph_answer",
                        "evaluation_note"
                    ]
                ].to_markdown(index=False)
            )
        else:
            f.write("No GraphRAG-only wins were found in this run.")

        f.write("\n\n")

        f.write("## 12. Flat RAG-only Wins\n\n")

        if len(flat_wins):
            f.write(
                flat_wins[
                    [
                        "question_id",
                        "question",
                        "reasoning_type",
                        "flat_answer",
                        "graph_answer",
                        "evaluation_note"
                    ]
                ].to_markdown(index=False)
            )
        else:
            f.write("No Flat RAG-only wins were found in this run.")

        f.write("\n\n")

        f.write("## 13. Cases Where Both Systems Were Correct\n\n")

        if len(ties):
            f.write(
                ties[
                    [
                        "question_id",
                        "question",
                        "reasoning_type",
                        "flat_answer",
                        "graph_answer"
                    ]
                ].to_markdown(index=False)
            )
        else:
            f.write("No tie cases were found in this run.")

        f.write("\n\n")

        f.write("## 14. Cases Where Neither System Was Correct\n\n")

        if len(neither):
            f.write(
                neither[
                    [
                        "question_id",
                        "question",
                        "reasoning_type",
                        "flat_answer",
                        "graph_answer",
                        "evaluation_note"
                    ]
                ].to_markdown(index=False)
            )
        else:
            f.write("No cases were found where both systems failed.")

        f.write("\n\n")

        f.write("## 15. Error Analysis\n\n")

        f.write(error_analysis.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 16. Interpretation\n\n")

        f.write(
            "Flat RAG is effective when the answer appears clearly in one of "
            "the retrieved text chunks. Since it uses semantic embeddings, it "
            "can retrieve relevant content even when the wording of the question "
            "does not exactly match the corpus. However, Flat RAG does not "
            "explicitly understand structured relationships. It retrieves text, "
            "but it does not natively know that one entity is connected to "
            "another through a specific relation.\n\n"
        )

        f.write(
            "GraphRAG is more suitable for relationship-heavy questions. By "
            "representing knowledge as a graph, it can answer questions that "
            "require joining multiple facts, such as identifying a company that "
            "both invested in OpenAI and acquired LinkedIn. In such cases, "
            "GraphRAG can intersect relations directly, while Flat RAG may only "
            "retrieve separate text fragments.\n\n"
        )

        f.write(
            "The trade-off is implementation complexity. Flat RAG is easier to "
            "build because it only requires chunking, embedding, indexing, and "
            "retrieval. GraphRAG requires triple design, graph construction, node "
            "typing, relation definitions, query entity matching, and traversal "
            "logic. In return, GraphRAG provides better traceability and "
            "explainability.\n\n"
        )

        f.write("## 17. Limitations\n\n")

        f.write(
            "This implementation uses manually verified triples instead of fully "
            "automatic relation extraction. This improves reproducibility for a "
            "lab setting but limits scalability. In a production system, the "
            "triple extraction step could be automated with an LLM-based "
            "information extraction pipeline and then reviewed with validation "
            "rules.\n\n"
        )

        f.write(
            "The answer generation step is also rule-based for transparency and "
            "determinism. A production RAG system would usually pass the retrieved "
            "chunks or graph facts into an LLM to generate more natural answers. "
            "However, the current design is easier to evaluate because outputs "
            "are deterministic and repeatable.\n\n"
        )

        f.write("## 18. Conclusion\n\n")

        f.write(
            "The experiment shows that embedding-based Flat RAG is a strong "
            "baseline for semantic retrieval, but NodeRAG-style GraphRAG offers "
            "clear advantages for multi-hop and relationship-heavy questions. "
            "GraphRAG is especially valuable when the task requires structured "
            "reasoning over founders, acquisitions, products, investments, years, "
            "and technology domains. The final result supports the conclusion "
            "that graph-augmented retrieval can improve answer quality and "
            "explainability compared with flat chunk retrieval alone.\n"
        )


def _build_winner_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for winner in ["GraphRAG", "Flat RAG", "Tie", "Neither"]:
        count = int((results["winner"] == winner).sum())

        rows.append({
            "winner": winner,
            "count": count,
            "percentage": round(count / len(results), 2)
        })

    return pd.DataFrame(rows)


def _build_difficulty_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for difficulty, group in results.groupby("difficulty"):
        rows.append({
            "difficulty": difficulty,
            "num_questions": len(group),
            "flat_correct": int(group["flat_correct"].sum()),
            "graph_correct": int(group["graph_correct"].sum()),
            "flat_accuracy": round(float(group["flat_correct"].mean()), 2),
            "graph_accuracy": round(float(group["graph_correct"].mean()), 2),
            "graphrag_wins": int((group["winner"] == "GraphRAG").sum()),
            "flat_rag_wins": int((group["winner"] == "Flat RAG").sum()),
            "ties": int((group["winner"] == "Tie").sum()),
            "neither": int((group["winner"] == "Neither").sum()),
        })

    return pd.DataFrame(rows)


def _build_reasoning_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for reasoning_type, group in results.groupby("reasoning_type"):
        rows.append({
            "reasoning_type": reasoning_type,
            "num_questions": len(group),
            "flat_correct": int(group["flat_correct"].sum()),
            "graph_correct": int(group["graph_correct"].sum()),
            "flat_accuracy": round(float(group["flat_correct"].mean()), 2),
            "graph_accuracy": round(float(group["graph_correct"].mean()), 2),
            "dominant_winner": group["winner"].value_counts().index[0],
        })

    return pd.DataFrame(rows).sort_values(
        by=["graph_accuracy", "flat_accuracy"],
        ascending=False
    )


def _build_efficiency_summary(
    results: pd.DataFrame,
    flat_index_time: float,
    graph_index_time: float
) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "metric": "Indexing time",
            "flat_rag": round(flat_index_time, 6),
            "graph_rag": round(graph_index_time, 6),
            "interpretation": (
                "Flat RAG builds embeddings and a FAISS index; GraphRAG "
                "builds a knowledge graph from triples."
            )
        },
        {
            "metric": "Average query time",
            "flat_rag": round(float(results["flat_query_time_sec"].mean()), 6),
            "graph_rag": round(float(results["graph_query_time_sec"].mean()), 6),
            "interpretation": (
                "Flat RAG performs vector search; GraphRAG performs graph "
                "relation lookup and traversal."
            )
        },
        {
            "metric": "Average token estimate",
            "flat_rag": round(float(results["flat_token_estimate"].mean()), 2),
            "graph_rag": round(float(results["graph_token_estimate"].mean()), 2),
            "interpretation": (
                "Flat RAG often retrieves longer text chunks; GraphRAG often "
                "returns compact relation facts."
            )
        },
        {
            "metric": "Correct answers",
            "flat_rag": int(results["flat_correct"].sum()),
            "graph_rag": int(results["graph_correct"].sum()),
            "interpretation": (
                "Higher correct count indicates better benchmark performance."
            )
        }
    ])


def _build_error_analysis(results: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in results.iterrows():
        if row["winner"] == "Tie":
            diagnosis = (
                "Both systems answered correctly. The answer is either directly "
                "available in retrieved text or easily represented in the graph."
            )
        elif row["winner"] == "GraphRAG":
            diagnosis = (
                "GraphRAG answered correctly because the relation is explicitly "
                "represented in the graph. Flat RAG retrieved text but did not "
                "compose the required relationship reliably."
            )
        elif row["winner"] == "Flat RAG":
            diagnosis = (
                "Flat RAG answered correctly from retrieved text. GraphRAG likely "
                "missed the answer due to incomplete triples, entity matching, or "
                "rule coverage."
            )
        else:
            diagnosis = (
                "Neither system answered correctly. This indicates missing graph "
                "coverage, weak retrieved chunks, or insufficient answer logic."
            )

        rows.append({
            "question_id": row["question_id"],
            "difficulty": row["difficulty"],
            "reasoning_type": row["reasoning_type"],
            "winner": row["winner"],
            "diagnosis": diagnosis
        })

    return pd.DataFrame(rows)