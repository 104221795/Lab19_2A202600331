from typing import List

import pandas as pd

from src.schema import BenchmarkCase
from src.utils import check_expected_terms


def build_benchmark_cases() -> List[BenchmarkCase]:
    """
    20 benchmark questions.

    The benchmark is intentionally split into:
    - Simple 1-hop factual questions
    - Multi-hop relationship questions
    - Aggregation/filtering questions

    This makes the Flat RAG vs GraphRAG comparison more meaningful.
    """
    return [
        BenchmarkCase(
            1,
            "Who founded OpenAI?",
            ["OpenAI", "Sam Altman"],
            "simple",
            "1-hop founder"
        ),
        BenchmarkCase(
            2,
            "Who founded Microsoft?",
            ["Microsoft", "Bill Gates", "Paul Allen"],
            "simple",
            "1-hop founder"
        ),
        BenchmarkCase(
            3,
            "Who founded Google?",
            ["Google", "Larry Page", "Sergey Brin"],
            "simple",
            "1-hop founder"
        ),
        BenchmarkCase(
            4,
            "Who founded Apple?",
            ["Apple", "Steve Jobs", "Steve Wozniak"],
            "simple",
            "1-hop founder"
        ),
        BenchmarkCase(
            5,
            "Who founded Nvidia?",
            ["Nvidia", "Jensen Huang"],
            "simple",
            "1-hop founder"
        ),
        BenchmarkCase(
            6,
            "Which company acquired YouTube?",
            ["Google", "YouTube"],
            "simple",
            "1-hop acquisition"
        ),
        BenchmarkCase(
            7,
            "Which company acquired LinkedIn?",
            ["Microsoft", "LinkedIn"],
            "simple",
            "1-hop acquisition"
        ),
        BenchmarkCase(
            8,
            "Which company acquired Instagram?",
            ["Meta", "Instagram"],
            "simple",
            "1-hop acquisition"
        ),
        BenchmarkCase(
            9,
            "Which company acquired WhatsApp?",
            ["Meta", "WhatsApp"],
            "simple",
            "1-hop acquisition"
        ),
        BenchmarkCase(
            10,
            "Which company is connected to cloud computing through AWS?",
            ["Amazon", "AWS", "cloud computing"],
            "multi-hop",
            "company -> product -> domain"
        ),
        BenchmarkCase(
            11,
            "Which company invested in OpenAI and also acquired LinkedIn?",
            ["Microsoft", "OpenAI", "LinkedIn"],
            "multi-hop",
            "shared subject across two relations"
        ),
        BenchmarkCase(
            12,
            "Which company acquired YouTube and developed Android?",
            ["Google", "YouTube", "Android"],
            "multi-hop",
            "shared subject across two relations"
        ),
        BenchmarkCase(
            13,
            "Which person is connected to both OpenAI and Tesla?",
            ["Elon Musk", "OpenAI", "Tesla"],
            "multi-hop",
            "person bridge"
        ),
        BenchmarkCase(
            14,
            "Which company is associated with generative AI and developed ChatGPT?",
            ["OpenAI", "generative AI", "ChatGPT"],
            "multi-hop",
            "company -> product and domain"
        ),
        BenchmarkCase(
            15,
            "Which company acquired a professional networking platform?",
            ["Microsoft", "LinkedIn", "professional networking platform"],
            "multi-hop",
            "acquisition + platform type"
        ),
        BenchmarkCase(
            16,
            "Which company acquired a video sharing platform?",
            ["Google", "YouTube", "video sharing platform"],
            "multi-hop",
            "acquisition + platform type"
        ),
        BenchmarkCase(
            17,
            "Which companies were founded before 2000?",
            ["Microsoft", "Apple", "Amazon", "Google", "Nvidia"],
            "multi-hop",
            "filter by year"
        ),
        BenchmarkCase(
            18,
            "Which companies were founded after 2000?",
            ["OpenAI", "Meta", "Tesla"],
            "multi-hop",
            "filter by year"
        ),
        BenchmarkCase(
            19,
            "Which companies have more than one founder?",
            ["OpenAI", "Microsoft", "Google", "Apple", "Nvidia", "Tesla"],
            "multi-hop",
            "aggregation"
        ),
        BenchmarkCase(
            20,
            "Which companies have both founder and acquisition relationships?",
            ["Google", "Microsoft", "Meta"],
            "multi-hop",
            "set intersection"
        )
    ]


class Evaluator:
    def __init__(self, flat_rag, graph_rag):
        self.flat_rag = flat_rag
        self.graph_rag = graph_rag
        self.cases = build_benchmark_cases()

    def run(self) -> pd.DataFrame:
        rows = []

        for case in self.cases:
            flat_result = self.flat_rag.answer(case.question)
            graph_result = self.graph_rag.answer(case.question)

            flat_correct = check_expected_terms(
                flat_result["answer"],
                case.expected_terms
            )

            graph_correct = check_expected_terms(
                graph_result["answer"],
                case.expected_terms
            )

            winner = self._decide_winner(
                flat_correct=flat_correct,
                graph_correct=graph_correct
            )

            evaluation_note = self._build_evaluation_note(
                flat_correct=flat_correct,
                graph_correct=graph_correct,
                difficulty=case.difficulty,
                reasoning_type=case.reasoning_type
            )

            rows.append({
                "question_id": case.question_id,
                "difficulty": case.difficulty,
                "reasoning_type": case.reasoning_type,
                "question": case.question,
                "expected_terms": "; ".join(case.expected_terms),

                "flat_answer": flat_result["answer"],
                "graph_answer": graph_result["answer"],

                "flat_correct": flat_correct,
                "graph_correct": graph_correct,
                "winner": winner,
                "evaluation_note": evaluation_note,

                "flat_query_time_sec": round(flat_result["query_time"], 6),
                "graph_query_time_sec": round(graph_result["query_time"], 6),
                "time_difference_sec": round(
                    flat_result["query_time"] - graph_result["query_time"],
                    6
                ),

                "flat_token_estimate": flat_result["token_estimate"],
                "graph_token_estimate": graph_result["token_estimate"],
                "token_difference": (
                    flat_result["token_estimate"]
                    - graph_result["token_estimate"]
                ),

                "flat_context": flat_result["context"],
                "graph_context": graph_result["context"]
            })

        return pd.DataFrame(rows)

    def summarize(self, results: pd.DataFrame) -> pd.DataFrame:
        simple = results[results["difficulty"] == "simple"]
        multi = results[results["difficulty"] == "multi-hop"]

        rows = [
            ("Total questions", len(results)),
            ("Simple questions", len(simple)),
            ("Multi-hop questions", len(multi)),

            ("Flat RAG correct", int(results["flat_correct"].sum())),
            ("GraphRAG correct", int(results["graph_correct"].sum())),

            ("Flat RAG accuracy", round(float(results["flat_correct"].mean()), 2)),
            ("GraphRAG accuracy", round(float(results["graph_correct"].mean()), 2)),

            (
                "Flat RAG simple accuracy",
                round(float(simple["flat_correct"].mean()), 2)
                if len(simple)
                else 0
            ),
            (
                "GraphRAG simple accuracy",
                round(float(simple["graph_correct"].mean()), 2)
                if len(simple)
                else 0
            ),
            (
                "Flat RAG multi-hop accuracy",
                round(float(multi["flat_correct"].mean()), 2)
                if len(multi)
                else 0
            ),
            (
                "GraphRAG multi-hop accuracy",
                round(float(multi["graph_correct"].mean()), 2)
                if len(multi)
                else 0
            ),

            ("GraphRAG-only wins", int((results["winner"] == "GraphRAG").sum())),
            ("Flat RAG-only wins", int((results["winner"] == "Flat RAG").sum())),
            ("Ties", int((results["winner"] == "Tie").sum())),
            ("Neither correct", int((results["winner"] == "Neither").sum())),

            (
                "Average Flat RAG query time",
                round(float(results["flat_query_time_sec"].mean()), 6)
            ),
            (
                "Average GraphRAG query time",
                round(float(results["graph_query_time_sec"].mean()), 6)
            ),
            (
                "Average Flat RAG token estimate",
                round(float(results["flat_token_estimate"].mean()), 2)
            ),
            (
                "Average GraphRAG token estimate",
                round(float(results["graph_token_estimate"].mean()), 2)
            )
        ]

        return pd.DataFrame(
            rows,
            columns=["metric", "value"]
        )

    def summarize_by_difficulty(self, results: pd.DataFrame) -> pd.DataFrame:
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
                "avg_flat_time": round(float(group["flat_query_time_sec"].mean()), 6),
                "avg_graph_time": round(float(group["graph_query_time_sec"].mean()), 6),
                "avg_flat_tokens": round(float(group["flat_token_estimate"].mean()), 2),
                "avg_graph_tokens": round(float(group["graph_token_estimate"].mean()), 2),
            })

        return pd.DataFrame(rows)

    def summarize_by_reasoning_type(self, results: pd.DataFrame) -> pd.DataFrame:
        rows = []

        for reasoning_type, group in results.groupby("reasoning_type"):
            rows.append({
                "reasoning_type": reasoning_type,
                "num_questions": len(group),
                "flat_correct": int(group["flat_correct"].sum()),
                "graph_correct": int(group["graph_correct"].sum()),
                "flat_accuracy": round(float(group["flat_correct"].mean()), 2),
                "graph_accuracy": round(float(group["graph_correct"].mean()), 2),
                "dominant_winner": self._dominant_winner(group),
            })

        return pd.DataFrame(rows).sort_values(
            by=["graph_accuracy", "flat_accuracy"],
            ascending=False
        )

    def summarize_winner_counts(self, results: pd.DataFrame) -> pd.DataFrame:
        counts = results["winner"].value_counts().reset_index()
        counts.columns = ["winner", "count"]
        counts["percentage"] = round(counts["count"] / len(results), 2)

        return counts

    def build_error_analysis(self, results: pd.DataFrame) -> pd.DataFrame:
        rows = []

        for _, row in results.iterrows():
            if row["winner"] == "Tie":
                issue = "Both systems answered correctly."
            elif row["winner"] == "GraphRAG":
                issue = (
                    "Flat RAG failed because retrieved text did not directly "
                    "compose the required entity relationship. GraphRAG succeeded "
                    "by using explicit graph relations."
                )
            elif row["winner"] == "Flat RAG":
                issue = (
                    "Flat RAG answered correctly from retrieved text, while "
                    "GraphRAG failed due to missing or unmatched graph rule/relation."
                )
            else:
                issue = (
                    "Both systems failed. This usually indicates missing graph "
                    "coverage, weak answer generation, or insufficient retrieved context."
                )

            rows.append({
                "question_id": row["question_id"],
                "question": row["question"],
                "difficulty": row["difficulty"],
                "reasoning_type": row["reasoning_type"],
                "winner": row["winner"],
                "diagnosis": issue
            })

        return pd.DataFrame(rows)

    def _decide_winner(
        self,
        flat_correct: bool,
        graph_correct: bool
    ) -> str:
        if graph_correct and not flat_correct:
            return "GraphRAG"

        if flat_correct and not graph_correct:
            return "Flat RAG"

        if flat_correct and graph_correct:
            return "Tie"

        return "Neither"

    def _build_evaluation_note(
        self,
        flat_correct: bool,
        graph_correct: bool,
        difficulty: str,
        reasoning_type: str
    ) -> str:
        if flat_correct and graph_correct:
            return (
                f"Both systems answered correctly. The question is {difficulty} "
                f"and belongs to {reasoning_type}."
            )

        if graph_correct and not flat_correct:
            return (
                f"GraphRAG outperformed Flat RAG. The question requires "
                f"{reasoning_type}, where explicit entity-relation structure helps."
            )

        if flat_correct and not graph_correct:
            return (
                f"Flat RAG outperformed GraphRAG. The answer was likely present "
                f"in a retrieved text chunk, while graph logic did not cover it."
            )

        return (
            f"Neither system fully answered the question. This suggests missing "
            f"context, missing graph triples, or insufficient answer logic."
        )

    def _dominant_winner(self, group: pd.DataFrame) -> str:
        counts = group["winner"].value_counts()

        if counts.empty:
            return "N/A"

        return counts.index[0]