# Project Performance Analysis

_Generated 2026-08-29 12:49 by analyze_project.py — all numbers below are measured, not estimated._

## Archive

- **Total indexed chunks:** 730
- **Total files:** 367
- **Courses:** 22
- **Average chunk length:** 909 characters

![Chunks per course](chunks_per_course.png)

![Chunk length distribution](chunk_length_distribution.png)

## Latency

- **Average response time:** 35.94s
- **Fastest:** 24.71s
- **Slowest:** 51.16s
- **Queries tested:** 4

Note: each request involves two LLM calls (query rewrite + answer generation), so this reflects that full round trip, not raw model inference speed alone.

![Latency per query](latency_per_query.png)

## Model memory

- **qwen2.5-coder:7b:** 4.9 GB
- **all-minilm:latest:** 25 MB
- **qwen2.5:1.5b:** 1.1 GB

![Model memory](model_memory.png)
