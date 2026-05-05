import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List

from google import genai
from google.genai import types


TRIPLE_EXTRACTION_PROMPT = """
You are an information extraction assistant for a GraphRAG indexing pipeline.

Task:
Extract knowledge graph triples from the provided technology company document.

Return ONLY valid JSON. Do not include markdown, explanation, comments, or code fences.

Required JSON schema:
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

Extraction rules:
1. Extract only facts explicitly supported by the input text.
2. Do not hallucinate facts.
3. Use concise canonical entity names.
4. Use uppercase relation names.
5. Prefer these relation labels when appropriate:
   - FOUNDED_BY
   - FOUNDED_IN
   - ACQUIRED
   - ACQUIRED_IN
   - DEVELOPED
   - CREATED
   - INVESTED_IN
   - OPERATES_IN
   - ASSOCIATED_WITH
   - INSTANCE_OF
   - ALSO_KNOWN_AS
   - FORMERLY_KNOWN_AS
6. If the text does not contain enough information for a relation, skip it.
7. Each triple must include source_title and source_url from the input.
8. Keep objects short. Example: use "2016", not "in the year 2016".
"""


class GeminiTripleExtractor:
    """
    Gemini-based triple extractor for GraphRAG indexing.

    This replaces manual indexing with an LLM-based indexing stage:
    corpus text -> Gemini extraction -> triples JSON -> graph construction.
    """

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash-lite",
        api_key_env: str = "GEMINI_API_KEY",
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_sleep_sec: float = 2.0
    ):
        self.model_name = model_name
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_sleep_sec = retry_sleep_sec

        api_key = os.getenv(self.api_key_env)

        if not api_key:
            raise ValueError(
                f"{self.api_key_env} is missing. "
                f"Set it before running Gemini triple extraction."
            )

        self.client = genai.Client(
            api_key=api_key
        )

    def extract_from_corpus(
        self,
        corpus_path: str,
        output_path: str
    ) -> List[Dict]:
        with open(corpus_path, "r", encoding="utf-8") as f:
            corpus = json.load(f)

        all_triples = []

        for doc in corpus:
            title = doc.get("title", "")
            print(f"Gemini extracting triples from: {title}")

            triples = self.extract_from_document(doc)
            all_triples.extend(triples)

        cleaned = self.deduplicate_and_clean(all_triples)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, ensure_ascii=False, indent=2)

        print(f"Saved Gemini-extracted triples to: {output_path}")
        print(f"Total extracted triples: {len(cleaned)}")

        return cleaned

    def extract_from_document(
        self,
        doc: Dict
    ) -> List[Dict]:
        source_title = doc.get("title", "")
        source_url = doc.get("url", "")
        text = doc.get("text", "")

        payload = {
            "source_title": source_title,
            "source_url": source_url,
            "text": text
        }

        prompt = (
            TRIPLE_EXTRACTION_PROMPT
            + "\n\nInput document:\n"
            + json.dumps(payload, ensure_ascii=False)
        )

        last_error = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=self.temperature,
                        response_mime_type="application/json"
                    )
                )

                raw_text = response.text
                parsed = self.parse_json_response(raw_text)

                triples = parsed.get("triples", [])

                normalized = []

                for triple in triples:
                    normalized.append({
                        "subject": str(triple.get("subject", "")).strip(),
                        "relation": str(triple.get("relation", "")).strip().upper(),
                        "object": str(triple.get("object", "")).strip(),
                        "source_title": str(
                            triple.get("source_title", source_title)
                        ).strip() or source_title,
                        "source_url": str(
                            triple.get("source_url", source_url)
                        ).strip() or source_url
                    })

                return normalized

            except Exception as exc:
                last_error = exc
                print(
                    f"Gemini extraction failed for {source_title} "
                    f"attempt {attempt}/{self.max_retries}: {exc}"
                )
                time.sleep(self.retry_sleep_sec)

        raise RuntimeError(
            f"Gemini extraction failed for {source_title}: {last_error}"
        )

    def parse_json_response(self, raw_text: str) -> Dict:
        """
        Parse JSON safely even if the model accidentally returns code fences.
        """
        if raw_text is None:
            raise ValueError("Gemini returned empty response.")

        text = raw_text.strip()

        text = re.sub(
            r"^```json\s*",
            "",
            text
        )

        text = re.sub(
            r"^```\s*",
            "",
            text
        )

        text = re.sub(
            r"\s*```$",
            "",
            text
        )

        return json.loads(text)

    def deduplicate_and_clean(
        self,
        triples: List[Dict]
    ) -> List[Dict]:
        seen = set()
        cleaned = []

        for triple in triples:
            subject = str(triple.get("subject", "")).strip()
            relation = str(triple.get("relation", "")).strip().upper()
            obj = str(triple.get("object", "")).strip()
            source_title = str(triple.get("source_title", "")).strip()
            source_url = str(triple.get("source_url", "")).strip()

            if not subject or not relation or not obj:
                continue

            key = (
                subject.lower(),
                relation,
                obj.lower(),
                source_title.lower()
            )

            if key in seen:
                continue

            seen.add(key)

            cleaned.append({
                "subject": subject,
                "relation": relation,
                "object": obj,
                "source_title": source_title,
                "source_url": source_url
            })

        return cleaned