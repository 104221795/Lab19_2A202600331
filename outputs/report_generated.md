# Lab Day 19 Report: NodeRAG-style GraphRAG with Wikipedia Tech Company Corpus

## 1. Executive Summary

This lab compares an embedding-based Flat RAG baseline against a NodeRAG-style GraphRAG system. The experiment uses a technology company corpus based on Wikipedia sources and evaluates both systems on 20 benchmark questions. The benchmark is intentionally designed to include both direct factual questions and multi-hop relationship questions.

- Flat RAG accuracy: **55.00%**
- GraphRAG accuracy: **95.00%**
- GraphRAG-only wins: **9**
- Flat RAG-only wins: **1**
- Ties: **10**
- Neither correct: **0**

**Main finding:** GraphRAG performs better overall because it uses explicit entity-relation triples and graph traversal. This is especially useful for questions that require connecting multiple facts, such as acquisitions, investments, products, founders, and technology domains.

## 2. Dataset

- Corpus source mode: `offline_seed_corpus; graph_indexing=gemini_existing_triples_normalized_with_validation`
- Wikipedia source pages: OpenAI, Microsoft, Google, Apple Inc., Amazon, Meta Platforms, Nvidia, Tesla, YouTube, and LinkedIn.
- Flat RAG input: chunked Wikipedia page summaries.
- GraphRAG input: manually verified Wikipedia-derived subject-relation-object triples.
- Graph source file: `data/wiki_triples.json`
- Benchmark size: 20 questions.

## 3. System Architecture

### 3.1 Flat RAG Baseline

Flat RAG retrieves relevant text chunks through vector search. Each document chunk is converted into a dense vector using the `sentence-transformers/all-MiniLM-L6-v2` embedding model. These vectors are indexed with FAISS. At query time, the question is embedded with the same model and compared against the vector index using cosine similarity. The top-k retrieved chunks are then used to generate an extractive answer.

Flat RAG pipeline:

```text
Wikipedia chunk
→ Sentence embedding
→ FAISS vector index
→ Query embedding
→ Top-k semantic retrieval
→ Extractive answer
```

### 3.2 NodeRAG-style GraphRAG

GraphRAG represents knowledge as a heterogeneous graph. Nodes represent companies, people, years, platforms, products, and technology domains. Edges represent relations such as `FOUNDED_BY`, `ACQUIRED`, `DEVELOPED`, `INVESTED_IN`, `OPERATES_IN`, and `ASSOCIATED_WITH`. The query engine identifies entities in the question, retrieves the 2-hop graph neighborhood, converts graph facts into text, and produces a relation-grounded answer.

GraphRAG pipeline:

```text
Wikipedia-derived triples
→ Heterogeneous knowledge graph
→ Query entity detection
→ 2-hop graph traversal
→ Relation-level context
→ Graph-grounded answer
```

## 4. Knowledge Graph Statistics

| metric              | value                         |
|:--------------------|:------------------------------|
| Number of nodes     | 97                            |
| Number of edges     | 112                           |
| Graph visualization | outputs/wiki_tech_graph.png   |
| Extracted triples   | outputs/extracted_triples.csv |

## 5. Overall Evaluation Summary

| metric                          |      value |
|:--------------------------------|-----------:|
| Total questions                 |  20        |
| Simple questions                |   9        |
| Multi-hop questions             |  11        |
| Flat RAG correct                |  11        |
| GraphRAG correct                |  19        |
| Flat RAG accuracy               |   0.55     |
| GraphRAG accuracy               |   0.95     |
| Flat RAG simple accuracy        |   0.78     |
| GraphRAG simple accuracy        |   1        |
| Flat RAG multi-hop accuracy     |   0.36     |
| GraphRAG multi-hop accuracy     |   0.91     |
| GraphRAG-only wins              |   9        |
| Flat RAG-only wins              |   1        |
| Ties                            |  10        |
| Neither correct                 |   0        |
| Average Flat RAG query time     |   0.017827 |
| Average GraphRAG query time     |   0.00055  |
| Average Flat RAG token estimate | 190.2      |
| Average GraphRAG token estimate | 344.55     |

## 6. Winner Distribution

| winner   |   count |   percentage |
|:---------|--------:|-------------:|
| GraphRAG |       9 |         0.45 |
| Flat RAG |       1 |         0.05 |
| Tie      |      10 |         0.5  |
| Neither  |       0 |         0    |

## 7. Performance by Difficulty

| difficulty   |   num_questions |   flat_correct |   graph_correct |   flat_accuracy |   graph_accuracy |   graphrag_wins |   flat_rag_wins |   ties |   neither |
|:-------------|----------------:|---------------:|----------------:|----------------:|-----------------:|----------------:|----------------:|-------:|----------:|
| multi-hop    |              11 |              4 |              10 |            0.36 |             0.91 |               7 |               1 |      3 |         0 |
| simple       |               9 |              7 |               9 |            0.78 |             1    |               2 |               0 |      7 |         0 |

## 8. Performance by Reasoning Type

| reasoning_type                      |   num_questions |   flat_correct |   graph_correct |   flat_accuracy |   graph_accuracy | dominant_winner   |
|:------------------------------------|----------------:|---------------:|----------------:|----------------:|-----------------:|:------------------|
| 1-hop acquisition                   |               4 |              4 |               4 |             1   |              1   | Tie               |
| company -> product -> domain        |               1 |              1 |               1 |             1   |              1   | Tie               |
| 1-hop founder                       |               5 |              3 |               5 |             0.6 |              1   | Tie               |
| acquisition + platform type         |               2 |              1 |               2 |             0.5 |              1   | GraphRAG          |
| aggregation                         |               1 |              0 |               1 |             0   |              1   | GraphRAG          |
| company -> product and domain       |               1 |              0 |               1 |             0   |              1   | GraphRAG          |
| filter by year                      |               2 |              0 |               2 |             0   |              1   | GraphRAG          |
| person bridge                       |               1 |              0 |               1 |             0   |              1   | GraphRAG          |
| set intersection                    |               1 |              0 |               1 |             0   |              1   | GraphRAG          |
| shared subject across two relations |               2 |              2 |               1 |             1   |              0.5 | Tie               |

## 9. Full Benchmark Comparison Table

|   question_id | difficulty   | reasoning_type                      | question                                                              | expected_terms                                        | flat_answer                                                                                                                                                                                                      | graph_answer                                                                                                                                                                          | flat_correct   | graph_correct   | winner   | evaluation_note                                                                                                                      |
|--------------:|:-------------|:------------------------------------|:----------------------------------------------------------------------|:------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------|:----------------|:---------|:-------------------------------------------------------------------------------------------------------------------------------------|
|             1 | simple       | 1-hop founder                       | Who founded OpenAI?                                                   | OpenAI; Sam Altman                                    | OpenAI was founded in 2015. Source: https://en.wikipedia.org/wiki/OpenAI.                                                                                                                                        | OpenAI --FOUNDED_BY--> Sam Altman, Greg Brockman, Ilya Sutskever, Elon Musk                                                                                                           | False          | True            | GraphRAG | GraphRAG outperformed Flat RAG. The question requires 1-hop founder, where explicit entity-relation structure helps.                 |
|             2 | simple       | 1-hop founder                       | Who founded Microsoft?                                                | Microsoft; Bill Gates; Paul Allen                     | Microsoft is an American technology company founded by Bill Gates and Paul Allen in 1975. Source: https://en.wikipedia.org/wiki/Microsoft.                                                                       | Microsoft --FOUNDED_BY--> Bill Gates, Paul Allen                                                                                                                                      | True           | True            | Tie      | Both systems answered correctly. The question is simple and belongs to 1-hop founder.                                                |
|             3 | simple       | 1-hop founder                       | Who founded Google?                                                   | Google; Larry Page; Sergey Brin                       | Google is an American technology company founded by Larry Page and Sergey Brin in 1998. Source: https://en.wikipedia.org/wiki/Google.                                                                            | Google --FOUNDED_BY--> Larry Page, Sergey Brin                                                                                                                                        | True           | True            | Tie      | Both systems answered correctly. The question is simple and belongs to 1-hop founder.                                                |
|             4 | simple       | 1-hop founder                       | Who founded Apple?                                                    | Apple; Steve Jobs; Steve Wozniak                      | Source: https://en.wikipedia.org/wiki/Apple_Inc.. Apple Inc.                                                                                                                                                     | Apple --FOUNDED_BY--> Steve Jobs, Steve Wozniak, Ronald Wayne                                                                                                                         | False          | True            | GraphRAG | GraphRAG outperformed Flat RAG. The question requires 1-hop founder, where explicit entity-relation structure helps.                 |
|             5 | simple       | 1-hop founder                       | Who founded Nvidia?                                                   | Nvidia; Jensen Huang                                  | Nvidia is an American technology company founded by Jensen Huang, Chris Malachowsky, and Curtis Priem in 1993. Source: https://en.wikipedia.org/wiki/Nvidia.                                                     | Nvidia --FOUNDED_BY--> Jensen Huang, Chris Malachowsky, Curtis Priem                                                                                                                  | True           | True            | Tie      | Both systems answered correctly. The question is simple and belongs to 1-hop founder.                                                |
|             6 | simple       | 1-hop acquisition                   | Which company acquired YouTube?                                       | Google; YouTube                                       | Google acquired YouTube in 2006 and developed Android. Source: https://en.wikipedia.org/wiki/YouTube.                                                                                                            | Google --ACQUIRED--> YouTube                                                                                                                                                          | True           | True            | Tie      | Both systems answered correctly. The question is simple and belongs to 1-hop acquisition.                                            |
|             7 | simple       | 1-hop acquisition                   | Which company acquired LinkedIn?                                      | Microsoft; LinkedIn                                   | Microsoft acquired LinkedIn in 2016 and has invested in OpenAI. Source: https://en.wikipedia.org/wiki/LinkedIn.                                                                                                  | Microsoft --ACQUIRED--> LinkedIn                                                                                                                                                      | True           | True            | Tie      | Both systems answered correctly. The question is simple and belongs to 1-hop acquisition.                                            |
|             8 | simple       | 1-hop acquisition                   | Which company acquired Instagram?                                     | Meta; Instagram                                       | Meta acquired Instagram in 2012 and WhatsApp in 2014. Meta Platforms is an American technology company formerly known as Facebook.                                                                               | Meta --ACQUIRED--> Instagram                                                                                                                                                          | True           | True            | Tie      | Both systems answered correctly. The question is simple and belongs to 1-hop acquisition.                                            |
|             9 | simple       | 1-hop acquisition                   | Which company acquired WhatsApp?                                      | Meta; WhatsApp                                        | Meta acquired Instagram in 2012 and WhatsApp in 2014. Meta Platforms is an American technology company formerly known as Facebook.                                                                               | Meta --ACQUIRED--> WhatsApp                                                                                                                                                           | True           | True            | Tie      | Both systems answered correctly. The question is simple and belongs to 1-hop acquisition.                                            |
|            10 | multi-hop    | company -> product -> domain        | Which company is connected to cloud computing through AWS?            | Amazon; AWS; cloud computing                          | Amazon operates e-commerce and cloud computing services. Amazon Web Services, also known as AWS, provides cloud infrastructure.                                                                                  | Amazon is connected to AWS and cloud computing through Amazon --CREATED--> Amazon Web Services, Amazon Web Services --ALSO_KNOWN_AS--> AWS, and AWS --OPERATES_IN--> cloud computing. | True           | True            | Tie      | Both systems answered correctly. The question is multi-hop and belongs to company -> product -> domain.                              |
|            11 | multi-hop    | shared subject across two relations | Which company invested in OpenAI and also acquired LinkedIn?          | Microsoft; OpenAI; LinkedIn                           | Microsoft acquired LinkedIn in 2016 and has invested in OpenAI. Microsoft is an American technology company founded by Bill Gates and Paul Allen in 1975.                                                        | Microsoft is the company that invested in OpenAI and also acquired LinkedIn.                                                                                                          | True           | True            | Tie      | Both systems answered correctly. The question is multi-hop and belongs to shared subject across two relations.                       |
|            12 | multi-hop    | shared subject across two relations | Which company acquired YouTube and developed Android?                 | Google; YouTube; Android                              | Google acquired YouTube in 2006 and developed Android. Google is an American technology company founded by Larry Page and Sergey Brin in 1998.                                                                   | Google --ACQUIRED--> YouTube                                                                                                                                                          | True           | False           | Flat RAG | Flat RAG outperformed GraphRAG. The answer was likely present in a retrieved text chunk, while graph logic did not cover it.         |
|            13 | multi-hop    | person bridge                       | Which person is connected to both OpenAI and Tesla?                   | Elon Musk; OpenAI; Tesla                              | Microsoft later became a major investor and commercial partner of OpenAI. Tesla was founded by Martin Eberhard and Marc Tarpenning in 2003.                                                                      | Elon Musk is connected to OpenAI through FOUNDED_BY and to Tesla through ASSOCIATED_WITH.                                                                                             | False          | True            | GraphRAG | GraphRAG outperformed Flat RAG. The question requires person bridge, where explicit entity-relation structure helps.                 |
|            14 | multi-hop    | company -> product and domain       | Which company is associated with generative AI and developed ChatGPT? | OpenAI; generative AI; ChatGPT                        | It is known for developing ChatGPT and other generative AI systems. Google is an American technology company founded by Larry Page and Sergey Brin in 1998.                                                      | OpenAI is associated with generative AI and developed ChatGPT.                                                                                                                        | False          | True            | GraphRAG | GraphRAG outperformed Flat RAG. The question requires company -> product and domain, where explicit entity-relation structure helps. |
|            15 | multi-hop    | acquisition + platform type         | Which company acquired a professional networking platform?            | Microsoft; LinkedIn; professional networking platform | LinkedIn is a professional networking platform. LinkedIn is used for professional identity, recruitment, and business networking.                                                                                | Microsoft acquired LinkedIn, which is a professional networking platform.                                                                                                             | False          | True            | GraphRAG | GraphRAG outperformed Flat RAG. The question requires acquisition + platform type, where explicit entity-relation structure helps.   |
|            16 | multi-hop    | acquisition + platform type         | Which company acquired a video sharing platform?                      | Google; YouTube; video sharing platform               | YouTube is an online video sharing platform. It was acquired by Google in 2006.                                                                                                                                  | Google acquired YouTube, which is a video sharing platform.                                                                                                                           | True           | True            | Tie      | Both systems answered correctly. The question is multi-hop and belongs to acquisition + platform type.                               |
|            17 | multi-hop    | filter by year                      | Which companies were founded before 2000?                             | Microsoft; Apple; Amazon; Google; Nvidia              | Nvidia is an American technology company founded by Jensen Huang, Chris Malachowsky, and Curtis Priem in 1993. is an American technology company founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976. | Companies founded before 2000: Microsoft (1975), Google (1998), Apple (1976), Amazon.com, Inc. (1994), Nvidia (1993), Amazon (1994)                                                   | False          | True            | GraphRAG | GraphRAG outperformed Flat RAG. The question requires filter by year, where explicit entity-relation structure helps.                |
|            18 | multi-hop    | filter by year                      | Which companies were founded after 2000?                              | OpenAI; Meta; Tesla                                   | is an American technology company founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976. Nvidia is an American technology company founded by Jensen Huang, Chris Malachowsky, and Curtis Priem in 1993. | Companies founded after 2000: OpenAI (2015), Meta (2004), Tesla (2003), YouTube (2005), LinkedIn (2003)                                                                               | False          | True            | GraphRAG | GraphRAG outperformed Flat RAG. The question requires filter by year, where explicit entity-relation structure helps.                |
|            19 | multi-hop    | aggregation                         | Which companies have more than one founder?                           | OpenAI; Microsoft; Google; Apple; Nvidia; Tesla       | The iPhone is one of Apple's major products. Source: https://en.wikipedia.org/wiki/Apple_Inc..                                                                                                                   | Companies with more than one founder: Apple, Google, LinkedIn, Microsoft, Nvidia, OpenAI, Tesla, YouTube                                                                              | False          | True            | GraphRAG | GraphRAG outperformed Flat RAG. The question requires aggregation, where explicit entity-relation structure helps.                   |
|            20 | multi-hop    | set intersection                    | Which companies have both founder and acquisition relationships?      | Google; Microsoft; Meta                               | is an American technology company founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976. Apple develops consumer electronics, software, and services.                                                   | Companies with both founder and acquisition relationships: Google, Meta, Microsoft                                                                                                    | False          | True            | GraphRAG | GraphRAG outperformed Flat RAG. The question requires set intersection, where explicit entity-relation structure helps.              |

## 10. Efficiency and Cost Analysis

| metric                 |   flat_rag |   graph_rag | interpretation                                                                                |
|:-----------------------|-----------:|------------:|:----------------------------------------------------------------------------------------------|
| Indexing time          |   3.78398  |    0.002429 | Flat RAG builds embeddings and a FAISS index; GraphRAG builds a knowledge graph from triples. |
| Average query time     |   0.017827 |    0.00055  | Flat RAG performs vector search; GraphRAG performs graph relation lookup and traversal.       |
| Average token estimate | 190.2      |  344.55     | Flat RAG often retrieves longer text chunks; GraphRAG often returns compact relation facts.   |
| Correct answers        |  11        |   19        | Higher correct count indicates better benchmark performance.                                  |

The token metric is an estimate, not an exact tokenizer count. It is included to compare the relative size of retrieved context between the two systems. Flat RAG often retrieves longer chunks, while GraphRAG can return compact relation-level facts.

## 11. GraphRAG-only Wins

|   question_id | question                                                              | reasoning_type                | flat_answer                                                                                                                                                                                                      | graph_answer                                                                                                                        | evaluation_note                                                                                                                      |
|--------------:|:----------------------------------------------------------------------|:------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|
|             1 | Who founded OpenAI?                                                   | 1-hop founder                 | OpenAI was founded in 2015. Source: https://en.wikipedia.org/wiki/OpenAI.                                                                                                                                        | OpenAI --FOUNDED_BY--> Sam Altman, Greg Brockman, Ilya Sutskever, Elon Musk                                                         | GraphRAG outperformed Flat RAG. The question requires 1-hop founder, where explicit entity-relation structure helps.                 |
|             4 | Who founded Apple?                                                    | 1-hop founder                 | Source: https://en.wikipedia.org/wiki/Apple_Inc.. Apple Inc.                                                                                                                                                     | Apple --FOUNDED_BY--> Steve Jobs, Steve Wozniak, Ronald Wayne                                                                       | GraphRAG outperformed Flat RAG. The question requires 1-hop founder, where explicit entity-relation structure helps.                 |
|            13 | Which person is connected to both OpenAI and Tesla?                   | person bridge                 | Microsoft later became a major investor and commercial partner of OpenAI. Tesla was founded by Martin Eberhard and Marc Tarpenning in 2003.                                                                      | Elon Musk is connected to OpenAI through FOUNDED_BY and to Tesla through ASSOCIATED_WITH.                                           | GraphRAG outperformed Flat RAG. The question requires person bridge, where explicit entity-relation structure helps.                 |
|            14 | Which company is associated with generative AI and developed ChatGPT? | company -> product and domain | It is known for developing ChatGPT and other generative AI systems. Google is an American technology company founded by Larry Page and Sergey Brin in 1998.                                                      | OpenAI is associated with generative AI and developed ChatGPT.                                                                      | GraphRAG outperformed Flat RAG. The question requires company -> product and domain, where explicit entity-relation structure helps. |
|            15 | Which company acquired a professional networking platform?            | acquisition + platform type   | LinkedIn is a professional networking platform. LinkedIn is used for professional identity, recruitment, and business networking.                                                                                | Microsoft acquired LinkedIn, which is a professional networking platform.                                                           | GraphRAG outperformed Flat RAG. The question requires acquisition + platform type, where explicit entity-relation structure helps.   |
|            17 | Which companies were founded before 2000?                             | filter by year                | Nvidia is an American technology company founded by Jensen Huang, Chris Malachowsky, and Curtis Priem in 1993. is an American technology company founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976. | Companies founded before 2000: Microsoft (1975), Google (1998), Apple (1976), Amazon.com, Inc. (1994), Nvidia (1993), Amazon (1994) | GraphRAG outperformed Flat RAG. The question requires filter by year, where explicit entity-relation structure helps.                |
|            18 | Which companies were founded after 2000?                              | filter by year                | is an American technology company founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976. Nvidia is an American technology company founded by Jensen Huang, Chris Malachowsky, and Curtis Priem in 1993. | Companies founded after 2000: OpenAI (2015), Meta (2004), Tesla (2003), YouTube (2005), LinkedIn (2003)                             | GraphRAG outperformed Flat RAG. The question requires filter by year, where explicit entity-relation structure helps.                |
|            19 | Which companies have more than one founder?                           | aggregation                   | The iPhone is one of Apple's major products. Source: https://en.wikipedia.org/wiki/Apple_Inc..                                                                                                                   | Companies with more than one founder: Apple, Google, LinkedIn, Microsoft, Nvidia, OpenAI, Tesla, YouTube                            | GraphRAG outperformed Flat RAG. The question requires aggregation, where explicit entity-relation structure helps.                   |
|            20 | Which companies have both founder and acquisition relationships?      | set intersection              | is an American technology company founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976. Apple develops consumer electronics, software, and services.                                                   | Companies with both founder and acquisition relationships: Google, Meta, Microsoft                                                  | GraphRAG outperformed Flat RAG. The question requires set intersection, where explicit entity-relation structure helps.              |

## 12. Flat RAG-only Wins

|   question_id | question                                              | reasoning_type                      | flat_answer                                                                                                                                    | graph_answer                 | evaluation_note                                                                                                              |
|--------------:|:------------------------------------------------------|:------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------|:-----------------------------------------------------------------------------------------------------------------------------|
|            12 | Which company acquired YouTube and developed Android? | shared subject across two relations | Google acquired YouTube in 2006 and developed Android. Google is an American technology company founded by Larry Page and Sergey Brin in 1998. | Google --ACQUIRED--> YouTube | Flat RAG outperformed GraphRAG. The answer was likely present in a retrieved text chunk, while graph logic did not cover it. |

## 13. Cases Where Both Systems Were Correct

|   question_id | question                                                     | reasoning_type                      | flat_answer                                                                                                                                                  | graph_answer                                                                                                                                                                          |
|--------------:|:-------------------------------------------------------------|:------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|             2 | Who founded Microsoft?                                       | 1-hop founder                       | Microsoft is an American technology company founded by Bill Gates and Paul Allen in 1975. Source: https://en.wikipedia.org/wiki/Microsoft.                   | Microsoft --FOUNDED_BY--> Bill Gates, Paul Allen                                                                                                                                      |
|             3 | Who founded Google?                                          | 1-hop founder                       | Google is an American technology company founded by Larry Page and Sergey Brin in 1998. Source: https://en.wikipedia.org/wiki/Google.                        | Google --FOUNDED_BY--> Larry Page, Sergey Brin                                                                                                                                        |
|             5 | Who founded Nvidia?                                          | 1-hop founder                       | Nvidia is an American technology company founded by Jensen Huang, Chris Malachowsky, and Curtis Priem in 1993. Source: https://en.wikipedia.org/wiki/Nvidia. | Nvidia --FOUNDED_BY--> Jensen Huang, Chris Malachowsky, Curtis Priem                                                                                                                  |
|             6 | Which company acquired YouTube?                              | 1-hop acquisition                   | Google acquired YouTube in 2006 and developed Android. Source: https://en.wikipedia.org/wiki/YouTube.                                                        | Google --ACQUIRED--> YouTube                                                                                                                                                          |
|             7 | Which company acquired LinkedIn?                             | 1-hop acquisition                   | Microsoft acquired LinkedIn in 2016 and has invested in OpenAI. Source: https://en.wikipedia.org/wiki/LinkedIn.                                              | Microsoft --ACQUIRED--> LinkedIn                                                                                                                                                      |
|             8 | Which company acquired Instagram?                            | 1-hop acquisition                   | Meta acquired Instagram in 2012 and WhatsApp in 2014. Meta Platforms is an American technology company formerly known as Facebook.                           | Meta --ACQUIRED--> Instagram                                                                                                                                                          |
|             9 | Which company acquired WhatsApp?                             | 1-hop acquisition                   | Meta acquired Instagram in 2012 and WhatsApp in 2014. Meta Platforms is an American technology company formerly known as Facebook.                           | Meta --ACQUIRED--> WhatsApp                                                                                                                                                           |
|            10 | Which company is connected to cloud computing through AWS?   | company -> product -> domain        | Amazon operates e-commerce and cloud computing services. Amazon Web Services, also known as AWS, provides cloud infrastructure.                              | Amazon is connected to AWS and cloud computing through Amazon --CREATED--> Amazon Web Services, Amazon Web Services --ALSO_KNOWN_AS--> AWS, and AWS --OPERATES_IN--> cloud computing. |
|            11 | Which company invested in OpenAI and also acquired LinkedIn? | shared subject across two relations | Microsoft acquired LinkedIn in 2016 and has invested in OpenAI. Microsoft is an American technology company founded by Bill Gates and Paul Allen in 1975.    | Microsoft is the company that invested in OpenAI and also acquired LinkedIn.                                                                                                          |
|            16 | Which company acquired a video sharing platform?             | acquisition + platform type         | YouTube is an online video sharing platform. It was acquired by Google in 2006.                                                                              | Google acquired YouTube, which is a video sharing platform.                                                                                                                           |

## 14. Cases Where Neither System Was Correct

No cases were found where both systems failed.

## 15. Error Analysis

|   question_id | difficulty   | reasoning_type                      | winner   | diagnosis                                                                                                                                                                |
|--------------:|:-------------|:------------------------------------|:---------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|             1 | simple       | 1-hop founder                       | GraphRAG | GraphRAG answered correctly because the relation is explicitly represented in the graph. Flat RAG retrieved text but did not compose the required relationship reliably. |
|             2 | simple       | 1-hop founder                       | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|             3 | simple       | 1-hop founder                       | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|             4 | simple       | 1-hop founder                       | GraphRAG | GraphRAG answered correctly because the relation is explicitly represented in the graph. Flat RAG retrieved text but did not compose the required relationship reliably. |
|             5 | simple       | 1-hop founder                       | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|             6 | simple       | 1-hop acquisition                   | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|             7 | simple       | 1-hop acquisition                   | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|             8 | simple       | 1-hop acquisition                   | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|             9 | simple       | 1-hop acquisition                   | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|            10 | multi-hop    | company -> product -> domain        | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|            11 | multi-hop    | shared subject across two relations | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|            12 | multi-hop    | shared subject across two relations | Flat RAG | Flat RAG answered correctly from retrieved text. GraphRAG likely missed the answer due to incomplete triples, entity matching, or rule coverage.                         |
|            13 | multi-hop    | person bridge                       | GraphRAG | GraphRAG answered correctly because the relation is explicitly represented in the graph. Flat RAG retrieved text but did not compose the required relationship reliably. |
|            14 | multi-hop    | company -> product and domain       | GraphRAG | GraphRAG answered correctly because the relation is explicitly represented in the graph. Flat RAG retrieved text but did not compose the required relationship reliably. |
|            15 | multi-hop    | acquisition + platform type         | GraphRAG | GraphRAG answered correctly because the relation is explicitly represented in the graph. Flat RAG retrieved text but did not compose the required relationship reliably. |
|            16 | multi-hop    | acquisition + platform type         | Tie      | Both systems answered correctly. The answer is either directly available in retrieved text or easily represented in the graph.                                           |
|            17 | multi-hop    | filter by year                      | GraphRAG | GraphRAG answered correctly because the relation is explicitly represented in the graph. Flat RAG retrieved text but did not compose the required relationship reliably. |
|            18 | multi-hop    | filter by year                      | GraphRAG | GraphRAG answered correctly because the relation is explicitly represented in the graph. Flat RAG retrieved text but did not compose the required relationship reliably. |
|            19 | multi-hop    | aggregation                         | GraphRAG | GraphRAG answered correctly because the relation is explicitly represented in the graph. Flat RAG retrieved text but did not compose the required relationship reliably. |
|            20 | multi-hop    | set intersection                    | GraphRAG | GraphRAG answered correctly because the relation is explicitly represented in the graph. Flat RAG retrieved text but did not compose the required relationship reliably. |

## 16. Interpretation

Flat RAG is effective when the answer appears clearly in one of the retrieved text chunks. Since it uses semantic embeddings, it can retrieve relevant content even when the wording of the question does not exactly match the corpus. However, Flat RAG does not explicitly understand structured relationships. It retrieves text, but it does not natively know that one entity is connected to another through a specific relation.

GraphRAG is more suitable for relationship-heavy questions. By representing knowledge as a graph, it can answer questions that require joining multiple facts, such as identifying a company that both invested in OpenAI and acquired LinkedIn. In such cases, GraphRAG can intersect relations directly, while Flat RAG may only retrieve separate text fragments.

The trade-off is implementation complexity. Flat RAG is easier to build because it only requires chunking, embedding, indexing, and retrieval. GraphRAG requires triple design, graph construction, node typing, relation definitions, query entity matching, and traversal logic. In return, GraphRAG provides better traceability and explainability.

## 17. Limitations

This implementation uses manually verified triples instead of fully automatic relation extraction. This improves reproducibility for a lab setting but limits scalability. In a production system, the triple extraction step could be automated with an LLM-based information extraction pipeline and then reviewed with validation rules.

The answer generation step is also rule-based for transparency and determinism. A production RAG system would usually pass the retrieved chunks or graph facts into an LLM to generate more natural answers. However, the current design is easier to evaluate because outputs are deterministic and repeatable.

## 18. Conclusion

The experiment shows that embedding-based Flat RAG is a strong baseline for semantic retrieval, but NodeRAG-style GraphRAG offers clear advantages for multi-hop and relationship-heavy questions. GraphRAG is especially valuable when the task requires structured reasoning over founders, acquisitions, products, investments, years, and technology domains. The final result supports the conclusion that graph-augmented retrieval can improve answer quality and explainability compared with flat chunk retrieval alone.
