# Project Performance Analysis

_Generated 2026-09-03 13:48 by analyze_project.py — all numbers below are measured, not estimated._

## Archive

- **Total indexed chunks:** 99041
- **Total files:** 1464
- **Courses:** 32
- **Average chunk length:** 437 characters

![Chunks per course](chunks_per_course.png)

![Chunk length distribution](chunk_length_distribution.png)

## Latency

- **Average response time:** 44.86s
- **Fastest:** 38.74s
- **Slowest:** 53.69s
- **Queries tested:** 5

Note: each request involves two LLM calls (query rewrite + answer generation), so this reflects that full round trip, not raw model inference speed alone.

![Latency per query](latency_per_query.png)

## Model memory

- **qwen2.5-coder:7b:** 4.8 GB
- **all-minilm:latest:** 25 MB
- **qwen2.5:1.5b:** 1.1 GB

![Model memory](model_memory.png)
