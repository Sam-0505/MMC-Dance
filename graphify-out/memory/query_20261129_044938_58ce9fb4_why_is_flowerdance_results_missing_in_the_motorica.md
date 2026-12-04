---
type: "query"
date: "2026-11-29T04:49:38.452602+00:00"
question: "Why is FlowerDance results missing in the Motorica table?"
contributor: "graphify"
outcome: "dead_end"
source_nodes: ["run_frz_motorica.sh", "run_baselines_finedance.sh"]
---

# Q: Why is FlowerDance results missing in the Motorica table?

## Answer

Expanded from graph vocabulary: [motorica, finedance, baseline]. Graph traversal has no FlowerDance node and cannot establish the cause. Direct source inspection shows motorica_main_table.py spec at lines 40-47 includes Real dance, Lodge, MEGA, MACE and Ours only. FlowerDance generation scripts target FineDance and wild songs; checked Motorica result JSON files have no FlowerDance entry. The Motorica evaluation pipeline has not incorporated this baseline.

## Outcome

- Signal: dead_end

## Source Nodes

- run_frz_motorica.sh
- run_baselines_finedance.sh