import re
import time
from typing import List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.schema import Document
from src.utils import estimate_tokens


class FlatRAG:
    """
    Embedding-based Flat RAG baseline.

    This version uses:
    - SentenceTransformer embedding model
    - FAISS vector index
    - Cosine similarity via normalized vectors

    This is closer to the lab requirement because Flat RAG is now implemented
    as vector retrieval instead of keyword-based TF-IDF retrieval.
    """

    def __init__(
        self,
        documents: List[Document],
        top_k: int = 3,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.documents = documents
        self.top_k = top_k
        self.embedding_model_name = embedding_model_name

        self.doc_ids = [doc.doc_id for doc in documents]

        self.doc_texts = [
            f"Title: {doc.title}. Source: {doc.url}. Text: {doc.text}"
            for doc in documents
        ]

        print(f"Loading embedding model: {self.embedding_model_name}")

        self.embedding_model = SentenceTransformer(
            self.embedding_model_name
        )

        self.embeddings = self._embed_texts(
            self.doc_texts
        )

        self.index = self._build_faiss_index(
            self.embeddings
        )

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Convert text chunks into dense vectors.

        normalize_embeddings=True makes dot product equivalent to cosine similarity.
        """
        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings.astype("float32")

    def _build_faiss_index(self, embeddings: np.ndarray):
        """
        Build FAISS index.

        IndexFlatIP = inner product index.
        Because vectors are normalized, inner product approximates cosine similarity.
        """
        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(
            dimension
        )

        index.add(
            embeddings
        )

        return index

    def retrieve(self, question: str) -> List[Tuple[str, str, float]]:
        query_embedding = self._embed_texts(
            [question]
        )

        scores, indices = self.index.search(
            query_embedding,
            self.top_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            results.append(
                (
                    self.doc_ids[idx],
                    self.doc_texts[idx],
                    float(score)
                )
            )

        return results

    def answer(self, question: str) -> dict:
        start = time.perf_counter()

        retrieved = self.retrieve(
            question
        )

        context = "\n".join(
            [
                f"[{doc_id} | similarity={score:.4f}] {text}"
                for doc_id, text, score in retrieved
            ]
        )

        answer = self._extractive_answer(
            question=question,
            retrieved=retrieved
        )

        end = time.perf_counter()

        return {
            "answer": answer,
            "context": context,
            "query_time": end - start,
            "token_estimate": estimate_tokens(
                question + " " + context + " " + answer
            )
        }

    def _extractive_answer(
        self,
        question: str,
        retrieved: List[Tuple[str, str, float]]
    ) -> str:
        """
        Simple extractive answer generator for Flat RAG.

        This intentionally does not perform graph reasoning.
        It selects the most relevant sentences from retrieved chunks.
        """

        question_terms = {
            token.lower()
            for token in re.findall(r"[A-Za-z][A-Za-z0-9]+", question)
            if len(token) > 2
        }

        candidate_sentences = []

        for doc_id, text, score in retrieved:
            sentences = re.split(
                r"(?<=[.!?])\s+",
                text
            )

            for sentence in sentences:
                sentence = sentence.strip()

                if not sentence:
                    continue

                # Skip metadata-only fragments because they are not real answers.
                if sentence.startswith("Title:") and "Text:" not in sentence:
                    continue

                sentence_terms = {
                    token.lower()
                    for token in re.findall(r"[A-Za-z][A-Za-z0-9]+", sentence)
                    if len(token) > 2
                }

                lexical_overlap = len(
                    question_terms & sentence_terms
                )

                combined_score = lexical_overlap + float(score)

                candidate_sentences.append(
                    (
                        combined_score,
                        sentence
                    )
                )

        candidate_sentences.sort(
            key=lambda x: x[0],
            reverse=True
        )

        selected = []

        for _, sentence in candidate_sentences:
            cleaned_sentence = sentence.replace("Text: ", "").strip()

            if cleaned_sentence and cleaned_sentence not in selected:
                selected.append(
                    cleaned_sentence
                )

            if len(selected) >= 2:
                break

        if not selected:
            return "No answer found from retrieved chunks."

        return " ".join(selected)