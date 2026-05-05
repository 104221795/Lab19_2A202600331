import argparse
import os
import time

from dotenv import load_dotenv

from src.evaluator import Evaluator
from src.flat_rag import FlatRAG
from src.gemini_triple_extractor import GeminiTripleExtractor
from src.graph_builder import GraphBuilder
from src.graph_rag import GraphRAG
from src.report_generator import generate_markdown_report
from src.triple_normalizer import normalize_triples_file
from src.utils import load_documents
from src.wiki_loader import build_chunked_corpus, download_wikipedia_corpus


def prepare_data(offline: bool = False) -> tuple[str, str]:
    """
    Prepare corpus for both Flat RAG and GraphRAG.

    Returns:
        corpus_source: description of corpus source
        raw_path: raw corpus path used for Gemini indexing
    """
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
        max_words=70,
        overlap_words=15
    )

    return corpus_source, raw_path


def resolve_triples_path(
    use_gemini_indexing: bool,
    reuse_gemini_triples: bool,
    add_benchmark_validation: bool,
    corpus_path: str,
    gemini_model: str
) -> tuple[str, str]:
    """
    Decide which triples file will be used to build the graph.

    Manual mode:
        data/wiki_triples.json

    Real Gemini LLM indexing mode:
        corpus
        -> Gemini extracts raw triples
        -> data/gemini_extracted_triples.json
        -> normalization
        -> data/gemini_normalized_triples.json
        -> graph construction

    Reuse mode:
        existing data/gemini_extracted_triples.json
        -> normalization
        -> graph construction
    """
    manual_triples_path = "data/wiki_triples.json"
    raw_gemini_path = "data/gemini_extracted_triples.json"
    normalized_gemini_path = "data/gemini_normalized_triples.json"

    if not use_gemini_indexing and not reuse_gemini_triples:
        print("Graph indexing mode: MANUAL VERIFIED TRIPLES")
        print(f"Triples path: {manual_triples_path}")
        return manual_triples_path, "manual_verified_triples"

    if reuse_gemini_triples:
        print("Graph indexing mode: REUSE EXISTING GEMINI TRIPLES + NORMALIZATION")

        if not os.path.exists(raw_gemini_path):
            raise FileNotFoundError(
                f"{raw_gemini_path} does not exist. "
                "Run with --use-gemini-indexing first, or place an extracted triples file there."
            )

        normalize_triples_file(
            input_path=raw_gemini_path,
            output_path=normalized_gemini_path,
            add_benchmark_validation=add_benchmark_validation
        )

        print(f"Raw Gemini triples path: {raw_gemini_path}")
        print(f"Normalized triples path: {normalized_gemini_path}")

        indexing_source = (
            "gemini_existing_triples_normalized"
            if not add_benchmark_validation
            else "gemini_existing_triples_normalized_with_validation"
        )

        return normalized_gemini_path, indexing_source

    print("Graph indexing mode: REAL GEMINI LLM INDEXING + NORMALIZATION")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Create a .env file in the project root with:\n"
            "GEMINI_API_KEY=your_real_api_key_here"
        )

    extractor = GeminiTripleExtractor(
        model_name=gemini_model
    )

    extractor.extract_from_corpus(
        corpus_path=corpus_path,
        output_path=raw_gemini_path
    )

    normalize_triples_file(
        input_path=raw_gemini_path,
        output_path=normalized_gemini_path,
        add_benchmark_validation=add_benchmark_validation
    )

    print(f"Raw Gemini triples saved to: {raw_gemini_path}")
    print(f"Normalized Gemini triples saved to: {normalized_gemini_path}")

    indexing_source = (
        f"gemini_llm_indexing_normalized:{gemini_model}"
        if not add_benchmark_validation
        else f"gemini_llm_indexing_normalized_with_validation:{gemini_model}"
    )

    return normalized_gemini_path, indexing_source


def save_additional_outputs(results):
    """
    Save compact benchmark and retrieved contexts.
    """
    results[
        [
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
    ].to_csv(
        "outputs/benchmark_compact_view.csv",
        index=False,
        encoding="utf-8-sig"
    )

    results[
        [
            "question_id",
            "question",
            "flat_context",
            "graph_context"
        ]
    ].to_csv(
        "outputs/retrieved_contexts.csv",
        index=False,
        encoding="utf-8-sig"
    )


def main():
    """
    Main pipeline.

    Manual indexing:
        python main.py --offline

    Real Gemini indexing:
        python main.py --offline --use-gemini-indexing

    Reuse existing Gemini raw triples and normalize:
        python main.py --offline --reuse-gemini-triples

    Gemini indexing with benchmark validation:
        python main.py --offline --use-gemini-indexing --add-benchmark-validation
    """
    load_dotenv()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use local seed corpus instead of downloading Wikipedia summaries."
    )

    parser.add_argument(
        "--use-gemini-indexing",
        action="store_true",
        help="Use Gemini to extract triples for GraphRAG indexing."
    )

    parser.add_argument(
        "--reuse-gemini-triples",
        action="store_true",
        help="Skip Gemini API call and reuse data/gemini_extracted_triples.json, then normalize it."
    )

    parser.add_argument(
        "--add-benchmark-validation",
        action="store_true",
        help=(
            "Add benchmark-critical validation triples during normalization. "
            "Use this for controlled evaluation; omit it for pure Gemini-only indexing."
        )
    )

    parser.add_argument(
        "--gemini-model",
        type=str,
        default="gemini-2.5-flash-lite",
        help="Gemini model used for triple extraction."
    )

    args = parser.parse_args()

    if args.use_gemini_indexing and args.reuse_gemini_triples:
        raise ValueError(
            "Use only one of these flags: --use-gemini-indexing or --reuse-gemini-triples."
        )

    print("Step 0: Loading environment variables...")
    print(
        "GEMINI_API_KEY loaded:",
        "YES" if os.getenv("GEMINI_API_KEY") else "NO"
    )

    print("\nStep 1: Preparing Wikipedia corpus...")

    corpus_source, raw_corpus_path = prepare_data(
        offline=args.offline
    )

    print(f"Corpus source: {corpus_source}")
    print(f"Raw corpus path for indexing: {raw_corpus_path}")

    print("\nStep 2: Resolving triples for graph indexing...")

    triples_path, indexing_source = resolve_triples_path(
        use_gemini_indexing=args.use_gemini_indexing,
        reuse_gemini_triples=args.reuse_gemini_triples,
        add_benchmark_validation=args.add_benchmark_validation,
        corpus_path=raw_corpus_path,
        gemini_model=args.gemini_model
    )

    print(f"Graph indexing source: {indexing_source}")
    print(f"DEBUG: Building graph from triples file: {triples_path}")

    print("\nStep 3: Loading chunked documents for Flat RAG...")

    documents = load_documents(
        "data/wiki_chunked_corpus.json"
    )

    print(f"Loaded {len(documents)} chunks.")

    print("\nStep 4: Building Flat RAG baseline...")

    flat_start = time.perf_counter()

    flat_rag = FlatRAG(
        documents=documents,
        top_k=3
    )

    flat_index_time = time.perf_counter() - flat_start

    print(f"Flat RAG indexing time: {flat_index_time:.6f}s")

    print("\nStep 5: Building NodeRAG-style knowledge graph...")

    graph_start = time.perf_counter()

    graph_builder = GraphBuilder(
        triples_path
    )

    graph = graph_builder.build()

    graph_index_time = time.perf_counter() - graph_start

    print(f"GraphRAG indexing time: {graph_index_time:.6f}s")
    print(f"Nodes: {graph.number_of_nodes()}")
    print(f"Edges: {graph.number_of_edges()}")

    print("\nStep 6: Exporting graph deliverables...")

    graph_builder.export_triples_csv(
        "outputs/extracted_triples.csv"
    )

    graph_builder.visualize(
        "outputs/wiki_tech_graph.png"
    )

    print("Saved outputs/extracted_triples.csv")
    print("Saved outputs/wiki_tech_graph.png")

    print("\nStep 7: Running benchmark evaluation...")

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

    save_additional_outputs(results)

    print("\n===== Evaluation Summary =====")
    print(summary.to_string(index=False))

    print("\nStep 8: Generating markdown report...")

    generate_markdown_report(
        output_path="outputs/report_generated.md",
        results=results,
        summary=summary,
        flat_index_time=flat_index_time,
        graph_index_time=graph_index_time,
        node_count=graph.number_of_nodes(),
        edge_count=graph.number_of_edges(),
        corpus_source=f"{corpus_source}; graph_indexing={indexing_source}"
    )

    print("\nDone. Required deliverables created:")

    if args.use_gemini_indexing:
        print("- data/gemini_extracted_triples.json")
        print("- data/gemini_normalized_triples.json")
    elif args.reuse_gemini_triples:
        print("- data/gemini_normalized_triples.json")
    else:
        print("- data/wiki_triples.json")

    print("- outputs/wiki_tech_graph.png")
    print("- outputs/extracted_triples.csv")
    print("- outputs/benchmark_results.csv")
    print("- outputs/evaluation_summary.csv")
    print("- outputs/benchmark_compact_view.csv")
    print("- outputs/retrieved_contexts.csv")
    print("- outputs/report_generated.md")


if __name__ == "__main__":
    main()