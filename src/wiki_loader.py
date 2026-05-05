import json
from pathlib import Path
from typing import Dict, List

import requests


WIKI_SUMMARY_ENDPOINT = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"


def _wiki_api_title(title: str) -> str:
    return title.replace(" ", "_")


def fetch_wikipedia_summary(title: str) -> Dict:
    """
    Fetch a page summary from the Wikipedia REST API.

    The project still includes an offline seed corpus, so the lab can run even
    when the school network blocks the request or the user has no internet.
    """
    url = WIKI_SUMMARY_ENDPOINT.format(title=_wiki_api_title(title))

    headers = {
        "User-Agent": "Lab19-NodeRAG-GraphRAG-StudentProject/1.0"
    }

    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()

    data = response.json()

    return {
        "title": data.get("title", title),
        "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
        "text": data.get("extract", "")
    }


def download_wikipedia_corpus(
    pages_path: str,
    output_path: str,
    fallback_path: str
) -> List[Dict]:
    """
    Download 5-10 Wikipedia sources.

    If download fails, the function falls back to local seed notes.
    This keeps the lab reproducible while still supporting real Wikipedia data.
    """
    with open(pages_path, "r", encoding="utf-8") as f:
        pages = json.load(f)

    corpus = []

    try:
        for idx, page in enumerate(pages, start=1):
            item = fetch_wikipedia_summary(page["title"])

            if not item["text"]:
                raise ValueError(f"No extract returned for {page['title']}")

            corpus.append({
                "id": f"wiki_{idx:03d}",
                "title": item["title"],
                "url": item["url"] or page.get("url", ""),
                "text": item["text"]
            })

        print("Wikipedia download completed successfully.")

    except Exception as exc:
        print(f"WARNING: Wikipedia download failed: {exc}")
        print("Using local fallback corpus from data/wiki_seed_corpus.json.")

        with open(fallback_path, "r", encoding="utf-8") as f:
            corpus = json.load(f)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)

    return corpus


def chunk_text(text: str, max_words: int = 90, overlap_words: int = 15) -> List[str]:
    """
    Split text into overlapping chunks for Flat RAG.
    Overlap makes Flat RAG stronger, which creates a fairer comparison.
    """
    words = text.split()

    if not words:
        return []

    chunks = []
    step = max(1, max_words - overlap_words)

    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + max_words]).strip()

        if chunk:
            chunks.append(chunk)

    return chunks


def build_chunked_corpus(
    input_path: str,
    output_path: str,
    max_words: int = 90,
    overlap_words: int = 15
) -> List[Dict]:
    """
    Convert page-level Wikipedia corpus to chunk-level documents.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        pages = json.load(f)

    chunks = []

    for page in pages:
        page_chunks = chunk_text(
            text=page["text"],
            max_words=max_words,
            overlap_words=overlap_words
        )

        for idx, chunk in enumerate(page_chunks, start=1):
            chunks.append({
                "id": f"{page['id']}_chunk_{idx:02d}",
                "title": page["title"],
                "url": page["url"],
                "text": chunk
            })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return chunks