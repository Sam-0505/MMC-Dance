---
type: "query"
date: "2026-11-29T04:49:57.373168+00:00"
question: "Why is FlowerDance results missing in the Motorica table?"
contributor: "graphify"
outcome: "corrected"
correction: "FlowerDance Motorica evaluation exists in the sibling MACE-Dance checkout as uncommitted and untracked files. It is missing here because those additions are not in committed origin/evaluation history; do not infer that evaluation has not been run."
source_nodes: ["run_frz_motorica.sh"]
---

# Q: Why is FlowerDance results missing in the Motorica table?

## Answer

Expanded vocabulary: [motorica, finedance, baseline]. Graph lacks FlowerDance coverage. Current copy checkout has no FlowerDance row, but direct inspection of sibling /home/sam0505/Documents/Code/MACE-Dance finds uncommitted motorica_main_table.py and table outputs plus untracked flower_gen_motorica.py and five FlowerDance Motorica result JSONs. Its data/motorica/flower/joints.npy has shape (289, 3, 1020, 24, 3). Rebasing MACE-Dance-copy onto origin/evaluation transfers committed history, so these uncommitted and untracked additions were not included.

## Outcome

- Signal: corrected
- Correction: FlowerDance Motorica evaluation exists in the sibling MACE-Dance checkout as uncommitted and untracked files. It is missing here because those additions are not in committed origin/evaluation history; do not infer that evaluation has not been run.

## Source Nodes

- run_frz_motorica.sh