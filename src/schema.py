from dataclasses import dataclass
from typing import List


@dataclass
class Document:
    doc_id: str
    title: str
    url: str
    text: str


@dataclass
class Triple:
    subject: str
    relation: str
    object: str
    source_title: str
    source_url: str


@dataclass
class BenchmarkCase:
    question_id: int
    question: str
    expected_terms: List[str]
    difficulty: str
    reasoning_type: str