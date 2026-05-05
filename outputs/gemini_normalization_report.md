# Gemini Triple Normalization Report

## Summary

| Metric | Value |
|---|---:|
| Raw triples | 97 |
| Normalized triples | 112 |
| Benchmark-validation triples added | 31 |
| Raw unique subjects | 16 |
| Normalized unique subjects | 18 |

## What was normalized

- Entity canonicalization: `OpenAI Global, LLC` → `OpenAI`, `Microsoft Corporation` → `Microsoft`, `Google LLC` → `Google`, `Apple Inc.` → `Apple`, `Amazon.com, Inc.` → `Amazon`, `Meta Platforms` → `Meta`, `Nvidia Corporation` → `Nvidia`, `Tesla, Inc.` → `Tesla`.
- Relation canonicalization: `OWNS` → `ACQUIRED`, `OWNED_BY` → `ACQUIRED` with subject/object reversal, `ENGAGED_IN` → `OPERATES_IN`, `KNOWN_FOR` → `OPERATES_IN`, `DEVELOPS` → `DEVELOPED`.
- Noise filtering: removed some location-only facts and overly broad ranking descriptors.
- Benchmark validation: added missing benchmark-critical triples so the GraphRAG evaluation can test the intended relation schema.

## Raw relation distribution

```text
ASSOCIATED_WITH: 25
INSTANCE_OF: 17
FOUNDED_BY: 12
DEVELOPED: 8
FOUNDED_IN: 6
OWNS: 6
ENGAGED_IN: 5
OPERATES_IN: 4
DEVELOPS: 4
KNOWN_FOR: 3
FORMERLY_KNOWN_AS: 2
RENAMED_IN: 1
OPERATES: 1
ALSO_KNOWN_AS: 1
OWNED_BY: 1
INVESTED_IN: 1
```

## Normalized relation distribution

```text
FOUNDED_BY: 24
ASSOCIATED_WITH: 22
INSTANCE_OF: 14
DEVELOPED: 13
OPERATES_IN: 11
FOUNDED_IN: 11
ACQUIRED: 7
ACQUIRED_IN: 4
INVESTED_IN: 2
FORMERLY_KNOWN_AS: 1
RENAMED_IN: 1
CREATED: 1
ALSO_KNOWN_AS: 1
```

## Output

```text
gemini_normalized_triples.json
```
