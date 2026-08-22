# Project Performance Analysis

_Generated 2026-08-22 18:56 by analyze_project.py — all numbers below are measured, not estimated._

## Archive

- **Total indexed chunks:** 9331
- **Total files:** 619
- **Courses:** 23
- **Average chunk length:** 482 characters

![Chunks per course](chunks_per_course.png)

![Chunk length distribution](chunk_length_distribution.png)

## Latency

- **Average response time:** 35.83s
- **Fastest:** 18.94s
- **Slowest:** 49.83s
- **Queries tested:** 5

Note: each request involves two LLM calls (query rewrite + answer generation), so this reflects that full round trip, not raw model inference speed alone.

![Latency per query](latency_per_query.png)

## Model memory

- **qwen2.5-coder:7b:** 4.6 GB
- **all-minilm:latest:** 25 MB

![Model memory](model_memory.png)
