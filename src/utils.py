import json
import re
from typing import List

from src.schema import Document


def load_documents(path: str) -> List[Document]:
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    docs = []

    for row in rows:
        docs.append(
            Document(
                doc_id=row["id"],
                title=row.get("title", ""),
                url=row.get("url", ""),
                text=row["text"]
            )
        )

    return docs


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text


def estimate_tokens(text: str) -> int:
    """
    Lightweight token estimate for lab reporting.

    This is not an exact tokenizer.
    It is used for relative comparison between Flat RAG and GraphRAG.
    """
    words = text.split()

    return max(1, int(len(words) / 0.75))


def check_expected_terms(answer: str, expected_terms: List[str]) -> bool:
    """
    Check whether all expected key terms appear in the answer.
    """
    answer_norm = normalize_text(answer)

    return all(normalize_text(term) in answer_norm for term in expected_terms)


def safe_csv_text(text: str) -> str:
    return text.replace("\n", " ").replace("\r", " ").strip()