---
type: "query"
date: "2026-11-16T02:53:38.789712+00:00"
question: "Locate FineDance music-specificity and MLLM evaluation sources for paired paper tests"
contributor: "graphify"
outcome: "dead_end"
source_nodes: ["finedance_common", "musicality.py"]
---

# Q: Locate FineDance music-specificity and MLLM evaluation sources for paired paper tests

## Answer

Expanded from the graph vocabulary via finedance and music. The graph points to Expert-Motion training and musicality definitions, but does not cover the current Evaluation-Musicality evaluation scripts or stored statistics. Direct inspection located lock_models_finedance_10seed_rescaled_main.json, loud_models_10seed.json, and mllm_judge.csv. Follow-up analysis lives in Evaluation-Musicality/paired_paper_tests.py and results/paired_paper_tests.json; do not rely on the graph to recover these numerical results.

## Outcome

- Signal: dead_end

## Source Nodes

- finedance_common
- musicality.py