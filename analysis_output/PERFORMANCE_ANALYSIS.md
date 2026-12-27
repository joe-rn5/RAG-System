# Project Performance Analysis

_Generated 2026-12-27 22:29 by analyze_project.py — all numbers below are measured, not estimated._

## Archive

- **Total indexed chunks:** 121847
- **Total files:** 1884
- **Courses:** 34
- **Average chunk length:** 445 characters

![Chunks per course](chunks_per_course.png)

![Chunk length distribution](chunk_length_distribution.png)

## Latency

- **Average response time:** 13.38s
- **Fastest:** 7.36s
- **Slowest:** 21.13s
- **Queries tested:** 5

Note: these are end-to-end timings, including retrieval and answer generation. Ambiguous or follow-up questions may also use a query rewrite call; specific questions can skip it. Model warm-up and answer length also affect the result.

![Latency per query](latency_per_query.png)

## Model memory

- **qwen2.5-coder:7b:** 4.6 GB
- **all-minilm:latest:** 25 MB
- **qwen2.5:1.5b:** 1.1 GB

![Model memory](model_memory.png)
