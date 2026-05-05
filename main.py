import argparse
import os
import time

from src.evaluator import Evaluator
from src.flat_rag import FlatRAG
from src.graph_builder import GraphBuilder
from src.graph_rag import GraphRAG
from src.report_generator import generate_markdown_report
from src.utils import load_documents
from src.wiki_loader import build_chunked_corpus, download_wikipedia_corpus


def prepare_data(offline: bool = False) -> str:
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_path = "data/wiki_raw_corpus.json"
    chunk_path = "data/wiki_chunked_corpus.json"

    if offline:
        print("Offline mode enabled. Using data/wiki_seed_corpus.json.")

        raw_path = "data/wiki_seed_corpus.json"
        corpus_source = "offline_seed_corpus"

    else:
        download_wikipedia_corpus(
            pages_path="data/wiki_pages.json",
            output_path=raw_path,
            fallback_path="data/wiki_seed_corpus.json"
        )

        corpus_source = "wikipedia_api_or_fallback"

    build_chunked_corpus(
        input_path=raw_path,
        output_path=chunk_path,
        max_words=90,
        overlap_words=15
    )

    return corpus_source


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use local seed corpus instead of downloading Wikipedia summaries."
    )

    args = parser.parse_args()

    print("Step 1: Preparing Wikipedia corpus...")

    corpus_source = prepare_data(
        offline=args.offline
    )

    print("\nStep 2: Loading chunked documents for Flat RAG...")

    documents = load_documents(
        "data/wiki_chunked_corpus.json"
    )

    print(f"Loaded {len(documents)} chunks.")

    print("\nStep 3: Building Flat RAG baseline...")

    flat_start = time.perf_counter()

    flat_rag = FlatRAG(
        documents=documents,
        top_k=3
    )

    flat_index_time = time.perf_counter() - flat_start

    print(f"Flat RAG indexing time: {flat_index_time:.6f}s")

    print("\nStep 4: Building NodeRAG-style knowledge graph...")

    graph_start = time.perf_counter()

    graph_builder = GraphBuilder(
        "data/wiki_triples.json"
    )

    graph = graph_builder.build()

    graph_index_time = time.perf_counter() - graph_start

    print(f"GraphRAG indexing time: {graph_index_time:.6f}s")
    print(f"Nodes: {graph.number_of_nodes()}")
    print(f"Edges: {graph.number_of_edges()}")

    print("\nStep 5: Exporting graph deliverables...")

    graph_builder.export_triples_csv(
        "outputs/extracted_triples.csv"
    )

    graph_builder.visualize(
        "outputs/wiki_tech_graph.png"
    )

    print("Saved outputs/extracted_triples.csv")
    print("Saved outputs/wiki_tech_graph.png")

    print("\nStep 6: Running benchmark evaluation...")

    graph_rag = GraphRAG(
        graph=graph,
        hop_limit=2
    )

    evaluator = Evaluator(
        flat_rag=flat_rag,
        graph_rag=graph_rag
    )

    results = evaluator.run()
    summary = evaluator.summarize(results)

    results.to_csv(
        "outputs/benchmark_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        "outputs/evaluation_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== Evaluation Summary =====")
    print(summary.to_string(index=False))

    print("\nStep 7: Generating markdown report...")

    generate_markdown_report(
        output_path="outputs/report_generated.md",
        results=results,
        summary=summary,
        flat_index_time=flat_index_time,
        graph_index_time=graph_index_time,
        node_count=graph.number_of_nodes(),
        edge_count=graph.number_of_edges(),
        corpus_source=corpus_source
    )

    print("\nDone. Required deliverables created:")
    print("- outputs/wiki_tech_graph.png")
    print("- outputs/extracted_triples.csv")
    print("- outputs/benchmark_results.csv")
    print("- outputs/evaluation_summary.csv")
    print("- outputs/report_generated.md")


if __name__ == "__main__":
    main()