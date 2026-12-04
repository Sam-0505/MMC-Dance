# Graph Report - Expert-Motion  (2026-11-08)

## Corpus Check
- 65 files · ~22,321 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 456 nodes · 709 edges · 50 communities (21 shown, 29 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 15 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Community 17
- Geometric Motion Features
- Evaluation Metrics & Kinetics
- Model Architecture (Transformer/Mamba)
- Gaussian Diffusion Sampling
- README Concepts & Dependencies
- CLI Args & Dance Datasets
- Community 8
- CLS Dance Encoder
- Community 9
- Musicality Loss
- Community 14
- Community 11
- Long-Clip Run Scripts
- Community 12
- Community 16
- Community 16
- Community 17
- Community 18
- Community 19
- Community 20
- Community 21
- Community 22
- Community 23
- Training Launch Script
- Community 25
- Community 26
- Community 27
- Community 28
- Community 29
- Community 30
- Community 31
- Community 24
- Community 33
- Community 34
- Community 35
- Community 36
- Community 32
- Community 38
- Community 39
- Community 40
- Community 41
- Community 42
- Community 43
- Community 44
- Community 37
- Community 46
- Community 47
- Community 49

## God Nodes (most connected - your core abstractions)
1. `GaussianDiffusion` - 22 edges
2. `GeometricFeatures` - 13 edges
3. `EDGE` - 13 edges
4. `MinMaxScaler` - 10 edges
5. `SMPLSkeleton` - 10 edges
6. `AISTPPDataset` - 9 edges
7. `Motion Expert` - 9 edges
8. `Motion Expert requirements.txt` - 9 edges
9. `Normalizer` - 8 edges
10. `OrderedMusicDataset` - 7 edges

## Surprising Connections (you probably didn't know these)
- `Metric` --uses--> `SMPLSkeleton`  [INFERRED]
  model/metric.py → vis.py
- `Inference / Evaluation Pipeline (test.py)` --references--> `wandb 0.22.2`  [INFERRED]
  readme.md → requirements.txt
- `EDGE` --uses--> `GaussianDiffusion`  [INFERRED]
  EDGE.py → model/diffusion.py
- `AISTPPDataset` --uses--> `SMPLSkeleton`  [INFERRED]
  dataset/dance_dataset.py → vis.py
- `test()` --calls--> `EDGE`  [EXTRACTED]
  test.py → EDGE.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Motion Expert core design: diffusion + BiMamba-Transformer + GFT** — readme_motion_expert, readme_diffusion_model, readme_bimamba_transformer_hybrid, readme_guidance_free_training [EXTRACTED 1.00]
- **Mamba dependency chain (mamba-ssm, causal-conv1d, transformers<5)** — requirements_mamba_ssm, requirements_causal_conv1d, requirements_transformers, readme_bimamba_transformer_hybrid [INFERRED 0.85]

## Communities (50 total, 29 thin omitted)

### Community 0 - "Community 17"
Cohesion: 0.07
Nodes (11): Any, AISTPPDataset, OrderedMusicDataset, Dataset, Normalizer, ax_to_6v(), _handle_zeros_in_scale(), MinMaxScaler (+3 more)

### Community 1 - "Geometric Motion Features"
Cohesion: 0.08
Nodes (5): home_sam0505_documents_code_mace_dance_expert_motion_model_features_init_py, extract_geometric_features(), GeometricFeatures, extract_kinetic_features(), KineticFeatures

### Community 2 - "Evaluation Metrics & Kinetics"
Cohesion: 0.11
Nodes (21): json, geometric_features(), joints: (b, t, j, 3) torch.Tensor returns: (b, 32) torch.Tensor, kinetic_features(), joints: (b, t, j, 3) output: (b, 72), align_axis(), BA(), calc_fid() (+13 more)

### Community 3 - "Model Architecture (Transformer/Mamba)"
Cohesion: 0.12
Nodes (12): mamba_ssm, beat_phase_features(), CrossModalTransformer, DanceDecoder, DanceFiLMLayer, DenseFiLM, featurewise_affine(), IntraModalMamba (+4 more)

### Community 4 - "Gaussian Diffusion Sampling"
Cohesion: 0.14
Nodes (5): EMA, GaussianDiffusion, if self.predict_epsilon, model output is (scaled) noise; otherwise, model…, conditions : [ (time, state), ... ], no_grad

### Community 5 - "README Concepts & Dependencies"
Cohesion: 0.12
Nodes (24): Motion Expert README, Appearance Expert, --batch_size argument, BiMamba-Transformer Hybrid Architecture, Checkpoint runs/train/exp/weights/train-3750.pt, Processed Dataset Cache, Diffusion Model, --feature_type argument (+16 more)

### Community 6 - "CLI Args & Dance Datasets"
Cohesion: 0.10
Nodes (15): callable, math, Adan, exists(), add_lora(), LoRA, plain_state_dict(), LoRA adapters for the Motion Expert (2026-11-03): fine-tune low-rank updates W… (+7 more)

### Community 7 - "Community 8"
Cohesion: 0.13
Nodes (19): accent_overlap, audio_features, baseline_features(), main(), Long training clips for the long-clip musicality fine-tune (2026-11-03). One-…, EDGE data/audio_extraction/baseline_features.extract, on a wav file. (T + 1,…, All clips of one song: (song, [(start_slice, features (T, 35))], music signals…, song_clips() (+11 more)

### Community 8 - "CLS Dance Encoder"
Cohesion: 0.14
Nodes (9): logging, CLS, Dance_Encoder, DownSample, normalize(), TTransformer, torch_nn, types (+1 more)

### Community 9 - "Community 9"
Cohesion: 0.14
Nodes (8): argparse, parse_train_opt(), EDGE, maybe_wrap(), wrap(), test(), Train or fine-tune the Motion Expert. Fine-tuning from the released checkpoint…, train()

### Community 10 - "Musicality Loss"
Cohesion: 0.18
Nodes (16): body_energy(), gaussian_smooth(), lowpass_joints(), motion_energy(), musicality_terms(), pearson(), pose_to_joints(), Musicality loss (musicality_experiment_plan.md, Loss V1): 1 - Pearson r between… (+8 more)

### Community 11 - "Community 14"
Cohesion: 0.18
Nodes (14): beat_phase(), contrastive_locking(), locking(), locking_terms(), score(), Beat-locking loss (2026-11-05, draft for review): offset-free phase locking of…, Contrastive beat locking (2026-11-07): InfoNCE of own beats against the beats…, (B, T, J, 3) -> (B, T-1) smoothed mean joint speed. eps keeps the gradient of… (+6 more)

### Community 12 - "Community 11"
Cohesion: 0.15
Nodes (5): einops_layers_torch, LearnablePositionalEncoding, PositionalEncoding, x: (B, T, C) batch_first 格式, SinusoidalPosEmb

### Community 13 - "Long-Clip Run Scripts"
Cohesion: 0.14
Nodes (7): eval_long.sh script, order_ab.sh script, order_long.sh script, order_lora.sh script, run_ab_all.sh script, run_long_all.sh script, run_lora_all.sh script

### Community 14 - "Community 12"
Cohesion: 0.17
Nodes (7): copy, quat_slerp(), Performs spherical linear interpolation (SLERP) between x and y, with…, functools, p_tqdm, pytorch3d_transforms, time

### Community 15 - "Community 16"
Cohesion: 0.27
Nodes (7): einops, inspect, apply_learned_rotations(), apply_rotary_emb(), exists(), RotaryEmbedding, rotate_half()

### Community 16 - "Community 16"
Cohesion: 0.29
Nodes (7): vectorize_many(), glob, os, pathlib, random, re, torch

### Community 17 - "Community 17"
Cohesion: 0.24
Nodes (8): accelerate, accelerate_state, accelerate_utils, Long training clips assembled on the fly from the 8 s training slices…, numpy, torch_nn_functional, torch_utils_data, wandb

### Community 18 - "Community 18"
Cohesion: 0.27
Nodes (8): matplotlib, matplotlib_animation, matplotlib_colors, matplotlib_pyplot, plot_single_pose(), set_line_data_3d(), set_scatter_data_3d(), skeleton_render()

### Community 19 - "Community 19"
Cohesion: 0.38
Nodes (3): joint_indices_to_channel_indices(), lowerbody_mask(), upperbody_mask()

### Community 22 - "Community 22"
Cohesion: 0.50
Nodes (3): run(), order_lock2.sh script, run_lock2_all.sh script

## Knowledge Gaps
- **28 isolated node(s):** `--batch_size argument`, `Checkpoint runs/train/exp/weights/train-3750.pt`, `Processed Dataset Cache`, `ffmpeg`, `Music-to-3D Dance Motion Generation` (+23 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 199 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **29 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GaussianDiffusion` connect `Gaussian Diffusion Sampling` to `Community 17`, `Community 9`, `Community 12`?**
  _High betweenness centrality (0.070) - this node is a cross-community bridge._
- **Why does `GeometricFeatures` connect `Geometric Motion Features` to `Evaluation Metrics & Kinetics`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._
- **Why does `EDGE` connect `Community 9` to `Community 17`, `Gaussian Diffusion Sampling`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **What connects `--batch_size argument`, `Checkpoint runs/train/exp/weights/train-3750.pt`, `Processed Dataset Cache` to the rest of the system?**
  _28 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Community 17` be split into smaller, more focused modules?**
  _Cohesion score 0.0748663101604278 - nodes in this community are weakly interconnected._
- **Should `Geometric Motion Features` be split into smaller, more focused modules?**
  _Cohesion score 0.08021390374331551 - nodes in this community are weakly interconnected._
- **Should `Evaluation Metrics & Kinetics` be split into smaller, more focused modules?**
  _Cohesion score 0.11375661375661375 - nodes in this community are weakly interconnected._