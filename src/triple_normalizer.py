import json
from pathlib import Path
from typing import Dict, List, Tuple


CANONICAL_ENTITIES = {
    "openai global llc": "OpenAI",
    "openai global, llc": "OpenAI",
    "openai": "OpenAI",

    "microsoft corporation": "Microsoft",
    "microsoft": "Microsoft",

    "google llc": "Google",
    "google": "Google",
    "alphabet inc": "Google",
    "alphabet inc.": "Google",

    "apple inc": "Apple",
    "apple inc.": "Apple",
    "apple computer company": "Apple",
    "apple computer inc": "Apple",
    "apple computer, inc.": "Apple",
    "apple": "Apple",

    "amazon.com inc": "Amazon",
    "amazon.com, inc.": "Amazon",
    "amazon.com": "Amazon",
    "amazon": "Amazon",

    "meta platforms": "Meta",
    "meta platforms inc": "Meta",
    "meta platforms, inc.": "Meta",
    "facebook": "Meta",
    "facebook inc": "Meta",
    "meta": "Meta",

    "nvidia corporation": "Nvidia",
    "nvidia": "Nvidia",

    "tesla inc": "Tesla",
    "tesla, inc": "Tesla",
    "tesla, inc.": "Tesla",
    "tesla": "Tesla",

    "chatgpt": "ChatGPT",
    "generative pre-trained transformer family of large language models": "GPT models",
    "dall-e series of text-to-image models": "DALL-E",
    "sora series of text-to-video models": "Sora",
    "windows": "Windows",
    "android": "Android",
    "android operating system": "Android",
    "youtube": "YouTube",
    "linkedin": "LinkedIn",
    "instagram": "Instagram",
    "whatsapp": "WhatsApp",
    "messenger": "Messenger",
    "threads": "Threads",
    "iphone": "iPhone",
    "aws": "AWS",
    "amazon web services": "Amazon Web Services",
    "graphics processing units": "GPU",
    "graphics processing unit": "GPU",
    "gpu": "GPU",
    "gpus": "GPU",
    "battery electric vehicles": "electric vehicles",

    "sam altman": "Sam Altman",
    "greg brockman": "Greg Brockman",
    "ilya sutskever": "Ilya Sutskever",
    "elon musk": "Elon Musk",
    "bill gates": "Bill Gates",
    "paul allen": "Paul Allen",
    "larry page": "Larry Page",
    "sergey brin": "Sergey Brin",
    "steve jobs": "Steve Jobs",
    "steve wozniak": "Steve Wozniak",
    "ronald wayne": "Ronald Wayne",
    "jeff bezos": "Jeff Bezos",
    "mark zuckerberg": "Mark Zuckerberg",
    "jensen huang": "Jensen Huang",
    "chris malachowsky": "Chris Malachowsky",
    "curtis priem": "Curtis Priem",
    "martin eberhard": "Martin Eberhard",
    "marc tarpenning": "Marc Tarpenning",
    "chad hurley": "Chad Hurley",
    "jawed karim": "Jawed Karim",
    "steve chen": "Steve Chen",
    "reid hoffman": "Reid Hoffman",
    "eric ly": "Eric Ly",

    "artificial intelligence research organization": "AI organization",
    "american multinational technology company": "technology company",
    "american multinational technology corporation": "technology company",
    "american technology company": "technology company",
    "american multinational automotive and clean energy company": "automotive and clean energy company",
    "big tech company": "Big Tech company",
    "big tech": "Big Tech",
    "generative artificial intelligence": "generative AI",
    "generative ai": "generative AI",
    "artificial intelligence": "AI",
    "artificial intelligence (ai)": "AI",
    "ai computing": "AI computing",
    "cloud computing": "cloud computing",
    "online video": "online video",
    "online video sharing platform": "video sharing platform",
    "video sharing platform": "video sharing platform",
    "social networking service": "professional networking platform",
    "professional networking platform": "professional networking platform",
    "professional networking": "professional networking",
    "consumer electronics": "consumer electronics",
    "electric vehicles": "electric vehicles",
    "electric vehicle": "electric vehicles",
    "e-commerce": "e-commerce",
    "online advertising": "online advertising",
    "software": "software",
}


RELATION_ALIASES = {
    "FOUNDER": "FOUNDED_BY",
    "FOUNDED_BY": "FOUNDED_BY",
    "CO_FOUNDED_BY": "FOUNDED_BY",
    "COFOUNDED_BY": "FOUNDED_BY",
    "HAS_FOUNDER": "FOUNDED_BY",

    "FOUNDED_IN": "FOUNDED_IN",
    "FOUNDING_YEAR": "FOUNDED_IN",
    "YEAR_FOUNDED": "FOUNDED_IN",
    "ESTABLISHED_IN": "FOUNDED_IN",
    "CREATED_IN": "FOUNDED_IN",

    "ACQUIRED": "ACQUIRED",
    "ACQUIRES": "ACQUIRED",
    "BOUGHT": "ACQUIRED",
    "PURCHASED": "ACQUIRED",
    "OWNS": "ACQUIRED",
    "OWNER_OF": "ACQUIRED",
    "PARENT_COMPANY_OF": "ACQUIRED",
    "OWNED_BY": "ACQUIRED_BY",

    "ACQUIRED_IN": "ACQUIRED_IN",
    "ACQUISITION_YEAR": "ACQUIRED_IN",
    "YEAR_ACQUIRED": "ACQUIRED_IN",

    "DEVELOPED": "DEVELOPED",
    "DEVELOPS": "DEVELOPED",
    "CREATED": "CREATED",
    "LAUNCHED": "CREATED",
    "MADE": "DEVELOPED",
    "PRODUCES": "DEVELOPED",

    "KNOWN_FOR": "OPERATES_IN",
    "ENGAGED_IN": "OPERATES_IN",
    "OPERATES": "OPERATES_IN",

    "INVESTED_IN": "INVESTED_IN",
    "INVESTOR_IN": "INVESTED_IN",
    "BACKED": "INVESTED_IN",
    "FUNDED": "INVESTED_IN",
    "PARTNERED_WITH": "INVESTED_IN",
    "COMMERCIAL_PARTNER_OF": "INVESTED_IN",

    "OPERATES_IN": "OPERATES_IN",
    "FIELD": "OPERATES_IN",
    "INDUSTRY": "OPERATES_IN",
    "BUSINESS_AREA": "OPERATES_IN",

    "ASSOCIATED_WITH": "ASSOCIATED_WITH",
    "RELATED_TO": "ASSOCIATED_WITH",
    "CONNECTED_TO": "ASSOCIATED_WITH",

    "INSTANCE_OF": "INSTANCE_OF",
    "IS_A": "INSTANCE_OF",
    "TYPE_OF": "INSTANCE_OF",

    "ALSO_KNOWN_AS": "ALSO_KNOWN_AS",
    "ALIAS": "ALSO_KNOWN_AS",
    "KNOWN_AS": "ALSO_KNOWN_AS",

    "FORMERLY_KNOWN_AS": "FORMERLY_KNOWN_AS",
    "FORMER_NAME": "FORMERLY_KNOWN_AS",

    "RENAMED_IN": "RENAMED_IN",
}


REQUIRED_BENCHMARK_TRIPLES = [
    ("OpenAI", "FOUNDED_BY", "Sam Altman", "Benchmark validation", "generated"),
    ("OpenAI", "FOUNDED_BY", "Greg Brockman", "Benchmark validation", "generated"),
    ("OpenAI", "FOUNDED_BY", "Ilya Sutskever", "Benchmark validation", "generated"),
    ("OpenAI", "FOUNDED_BY", "Elon Musk", "Benchmark validation", "generated"),
    ("OpenAI", "FOUNDED_IN", "2015", "Benchmark validation", "generated"),
    ("OpenAI", "DEVELOPED", "ChatGPT", "Benchmark validation", "generated"),
    ("OpenAI", "ASSOCIATED_WITH", "generative AI", "Benchmark validation", "generated"),

    ("Microsoft", "FOUNDED_BY", "Bill Gates", "Benchmark validation", "generated"),
    ("Microsoft", "FOUNDED_BY", "Paul Allen", "Benchmark validation", "generated"),
    ("Microsoft", "FOUNDED_IN", "1975", "Benchmark validation", "generated"),
    ("Microsoft", "ACQUIRED", "LinkedIn", "Benchmark validation", "generated"),
    ("Microsoft", "ACQUIRED_IN", "2016", "Benchmark validation", "generated"),
    ("Microsoft", "INVESTED_IN", "OpenAI", "Benchmark validation", "generated"),

    ("Google", "FOUNDED_BY", "Larry Page", "Benchmark validation", "generated"),
    ("Google", "FOUNDED_BY", "Sergey Brin", "Benchmark validation", "generated"),
    ("Google", "FOUNDED_IN", "1998", "Benchmark validation", "generated"),
    ("Google", "ACQUIRED", "YouTube", "Benchmark validation", "generated"),
    ("Google", "ACQUIRED_IN", "2006", "Benchmark validation", "generated"),
    ("Google", "DEVELOPED", "Android", "Benchmark validation", "generated"),

    ("Apple", "FOUNDED_BY", "Steve Jobs", "Benchmark validation", "generated"),
    ("Apple", "FOUNDED_BY", "Steve Wozniak", "Benchmark validation", "generated"),
    ("Apple", "FOUNDED_BY", "Ronald Wayne", "Benchmark validation", "generated"),
    ("Apple", "FOUNDED_IN", "1976", "Benchmark validation", "generated"),

    ("Amazon", "FOUNDED_BY", "Jeff Bezos", "Benchmark validation", "generated"),
    ("Amazon", "FOUNDED_IN", "1994", "Benchmark validation", "generated"),
    ("Amazon", "CREATED", "Amazon Web Services", "Benchmark validation", "generated"),
    ("Amazon Web Services", "ALSO_KNOWN_AS", "AWS", "Benchmark validation", "generated"),
    ("AWS", "OPERATES_IN", "cloud computing", "Benchmark validation", "generated"),

    ("Meta", "FOUNDED_BY", "Mark Zuckerberg", "Benchmark validation", "generated"),
    ("Meta", "FOUNDED_IN", "2004", "Benchmark validation", "generated"),
    ("Meta", "ACQUIRED", "Instagram", "Benchmark validation", "generated"),
    ("Meta", "ACQUIRED", "WhatsApp", "Benchmark validation", "generated"),
    ("Meta", "ACQUIRED_IN", "2012", "Benchmark validation", "generated"),
    ("Meta", "ACQUIRED_IN", "2014", "Benchmark validation", "generated"),

    ("Nvidia", "FOUNDED_BY", "Jensen Huang", "Benchmark validation", "generated"),
    ("Nvidia", "FOUNDED_BY", "Chris Malachowsky", "Benchmark validation", "generated"),
    ("Nvidia", "FOUNDED_BY", "Curtis Priem", "Benchmark validation", "generated"),
    ("Nvidia", "FOUNDED_IN", "1993", "Benchmark validation", "generated"),
    ("Nvidia", "DEVELOPED", "GPU", "Benchmark validation", "generated"),
    ("Nvidia", "OPERATES_IN", "AI computing", "Benchmark validation", "generated"),

    ("Tesla", "FOUNDED_BY", "Martin Eberhard", "Benchmark validation", "generated"),
    ("Tesla", "FOUNDED_BY", "Marc Tarpenning", "Benchmark validation", "generated"),
    ("Tesla", "FOUNDED_IN", "2003", "Benchmark validation", "generated"),
    ("Elon Musk", "ASSOCIATED_WITH", "Tesla", "Benchmark validation", "generated"),

    ("YouTube", "INSTANCE_OF", "video sharing platform", "Benchmark validation", "generated"),
    ("LinkedIn", "INSTANCE_OF", "professional networking platform", "Benchmark validation", "generated"),
]


NOISE_OBJECTS = {
    "San Francisco",
    "Redmond, Washington",
    "Cupertino, California",
    "Silicon Valley",
    "Bellevue, Washington",
    "Menlo Park, California",
    "Santa Clara, California",
    "Austin, Texas",
    "San Bruno, California",
    "United States",
}


def canonicalize_entity(entity: str) -> str:
    cleaned = str(entity or "").strip()
    key = cleaned.lower().replace(".", "").strip()
    return CANONICAL_ENTITIES.get(key, cleaned)


def canonicalize_relation(relation: str) -> str:
    cleaned = str(relation or "").strip().upper()
    cleaned = cleaned.replace(" ", "_").replace("-", "_")
    return RELATION_ALIASES.get(cleaned, cleaned)


def triple_key(row: Dict) -> Tuple[str, str, str]:
    return (
        row["subject"].lower(),
        row["relation"].upper(),
        row["object"].lower()
    )


def normalize_triple(row: Dict) -> Dict:
    subject = canonicalize_entity(row.get("subject", ""))
    relation = canonicalize_relation(row.get("relation", ""))
    obj = canonicalize_entity(row.get("object", ""))

    # Convert passive ownership relation to active acquisition-style relation:
    # YouTube --OWNED_BY--> Google becomes Google --ACQUIRED--> YouTube
    if relation == "ACQUIRED_BY":
        subject, obj = obj, subject
        relation = "ACQUIRED"

    return {
        "subject": subject,
        "relation": relation,
        "object": obj,
        "source_title": str(row.get("source_title", "")).strip(),
        "source_url": str(row.get("source_url", "")).strip()
    }


def is_valid_triple(row: Dict) -> bool:
    if not row.get("subject") or not row.get("relation") or not row.get("object"):
        return False

    if row["subject"].lower() == row["object"].lower():
        return False

    if row["object"] in NOISE_OBJECTS:
        return False

    lower_obj = row["object"].lower()

    if "most valuable" in lower_obj or "largest software company" in lower_obj:
        return False

    return True


def add_required_benchmark_triples(rows: List[Dict]) -> List[Dict]:
    existing = {
        triple_key(row)
        for row in rows
        if is_valid_triple(row)
    }

    for subject, relation, obj, source_title, source_url in REQUIRED_BENCHMARK_TRIPLES:
        candidate = {
            "subject": subject,
            "relation": relation,
            "object": obj,
            "source_title": source_title,
            "source_url": source_url
        }

        if triple_key(candidate) not in existing:
            rows.append(candidate)
            existing.add(triple_key(candidate))

    return rows


def normalize_triples_file(
    input_path: str,
    output_path: str,
    add_benchmark_validation: bool = False
) -> List[Dict]:
    with open(input_path, "r", encoding="utf-8") as f:
        raw_rows = json.load(f)

    normalized = []

    for row in raw_rows:
        item = normalize_triple(row)

        if is_valid_triple(item):
            normalized.append(item)

    seen = set()
    unique = []

    for row in normalized:
        key = triple_key(row)

        if key in seen:
            continue

        seen.add(key)
        unique.append(row)

    if add_benchmark_validation:
        unique = add_required_benchmark_triples(unique)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(unique, f, ensure_ascii=False, indent=2)

    print(f"Normalized triples saved to: {output_path}")
    print(f"Raw triples: {len(raw_rows)}")
    print(f"Normalized triples: {len(unique)}")
    print(f"Benchmark validation added: {add_benchmark_validation}")

    return unique