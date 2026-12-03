# MMC-Dance: Music–Motion Coupling in 3D Dance Generation

**Beyond Beat Alignment: Measuring and Improving Music–Motion Coupling in 3D Dance Generation**
Samir Kumar Patro, Xin Li · Texas A&M University

[![arXiv](https://img.shields.io/badge/arXiv-2612.01167-green)](https://arxiv.org/abs/2612.01167)
[![Project Page](https://img.shields.io/badge/Project_Page-MMC--Dance-blue)](https://sam-0505.github.io/MMC-Dance/)

This repository is a fork of [AMAP-ML/MACE-Dance](https://github.com/AMAP-ML/MACE-Dance). It contains the code for **MMC-Dance**, which builds on the released MACE-Dance Motion Expert, and the code for two new music–motion metrics. Setup notes are [further below](#setup-notes-tested-on-a-single-rtx-4090-24-gb).

### What is in the paper

- **Beat-Phase Locking (BPL):** sustained, offset-invariant phase consistency between whole-body quantity of motion and the musical beat rate.
- **Intensity–Motion Coupling (IMC):** zero-lag correlation between smoothed movement speed and the audio RMS envelope.
- **MMC-Dance:** a training-free change to the MACE-Dance Motion Expert. A ±2 s local cross-attention mask plus guidance from a frozen beat-phase critic, with a root-rotation gradient mask, a motion-dependent gain and a foot-contact correction. The generator is not retrained.

On FineDance, MMC-Dance raises BPL from 0.304 to 0.392 and IMC from 0.055 to 0.223 over MACE-Dance. See the [project page](https://sam-0505.github.io/MMC-Dance/) for videos and full tables.

### Where things are

| Path | Contents |
|---|---|
| `Expert-Motion/` | MACE-Dance Motion Expert (model, training and test code) and the run scripts (`run_*.sh`) that chain generation and evaluation |
| `Evaluation-Musicality/` | BPL, IMC and BAS code, controls and validation, baselines, the guided sampler (`mace_sampler.py`), the critic (`critic4.py`), the generation script `gen_mace_test.py` and the result tables (`results/`). See its own `readme.md` |
| `project-page/` | Static project page; see `project-page/DEPLOY.md` for hosting |
| `NEGATIVE_RESULTS.md` | Approaches that were tried and removed, with where their results are kept |

### Building on this repository

This repository contains everything needed to reproduce and extend MMC-Dance: the metrics (BPL, IMC, BAS and their controls), the critic, the guided sampler, the baseline and evaluation scripts, and the result tables. You can work on the model directly from here.

MMC-Dance does not retrain the Motion Expert. It samples from the released MACE-Dance checkpoint. If you want to **train the Motion Expert yourself** (or the Appearance Expert), follow the original MACE-Dance repository, which is the reference for the experts, their data and their training setup: **[github.com/AMAP-ML/MACE-Dance](https://github.com/AMAP-ML/MACE-Dance)**. The released weights are on [Hugging Face](https://huggingface.co/GD-ML/MACE-Dance).

### Generating MMC-Dance samples

This uses the released MACE-Dance checkpoint (see the setup notes below) and a trained critic. From `Expert-Motion/`, with the Motion Expert environment active:

```bash
# 1. train the beat-phase critic (small, low-capacity v5)
python ../Evaluation-Musicality/critic4.py --lite --lr 1e-2 --seed 0 --out ../Evaluation-Musicality/data/critic/critic_v5.pt

# 2. generate the 84 FineDance test excerpts, 10 seeds
python ../Evaluation-Musicality/gen_mace_test.py --seeds 10 \
    --local_attn 2 --lock_guide 0.003 --lock_foot 10 --lock_freeze_root \
    --critic_guide --gain_ref 0.49 \
    --critic_ckpt ../Evaluation-Musicality/data/critic/critic_v5.pt \
    --out_dir ../Evaluation-Musicality/data/mace_test_mmc
```

`--local_attn 2` is the ±2 s mask, `--lock_guide` is the guidance scale (η), `--lock_foot` the number of foot-correction steps, `--lock_freeze_root` the root-rotation gradient mask, and `--gain_ref` the reference speed (m/s) of the motion-dependent gain. `data/` folders are git-ignored: the critic checkpoint and generated samples are not in the repository, and the critic has to be trained first. `Expert-Motion/run_critic_v5.sh` and `run_critic_v5_full.sh` show the full pipeline, including the evaluation scripts. The FineDance and Motorica data are downloaded from their own sources and are not included.

The paper's tables are produced by scripts in `Evaluation-Musicality/`, for example `finedance_main_table.py`, `ablation_table.py`, `mismatch_ranking.py` and `band_share_table.py`. Their outputs are checked in under `Evaluation-Musicality/results/`.

### Citation

```bibtex
@article{patro2026beyond,
  title         = {Beyond Beat Alignment: Measuring and Improving Music--Motion Coupling in 3D Dance Generation},
  author        = {Patro, Samir Kumar and Li, Xin},
  year          = {2026},
  eprint        = {2612.01167},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

MMC-Dance builds on MACE-Dance; its BibTeX is at the end of this file.

---

## Setup notes (tested on a single RTX 4090, 24 GB)

**Weights.** The MACE weights are not gated, but are packaged as `.7z` archives in
<https://huggingface.co/GD-ML/MACE-Dance> (`Expert-Appearance/Expert-Appearance.7z`,
`Expert-Motion/Expert-Motion.7z`). Extract them with `py7zr` (or `7z`):

- Appearance: the archive contains `model/train/{Adapter,LoRA}.safetensors`; place them in
  `Expert-Appearance/models/train/`. The Wan2.2-Animate-14B base model (~42 GB of the
  repo's 72 GB is needed) goes in `Expert-Appearance/models/Wan-AI/Wan2.2-Animate-14B/`.
- Motion: extract into `Expert-Motion/`. It provides `runs/train/exp/weights/train-3750.pt`,
  the `data/dataset_backups/` cache and test wavs under `data/test/wavs/`.

**Environments.** The two experts need separate environments (Appearance: recent torch;
Motion: torch 2.4.0). In both, `transformers` must be `<5`; `transformers` 5.x removed APIs
that `diffsynth` and `mamba-ssm` import. For the Motion Expert, install the prebuilt wheels
rather than compiling (CUDA 12, torch 2.4, Python 3.10):

```bash
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.3.post1/causal_conv1d-1.5.3.post1+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" \
            "https://github.com/state-spaces/mamba/releases/download/v2.2.6.post2/mamba_ssm-2.2.6.post2+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
pip install pytorch3d==0.7.8 --find-links https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt240/download.html
```

**GPU memory.** The Appearance Expert originally loaded the full 14B model onto the GPU,
which runs out of memory on 24 GB. `appearance_infer.py` now loads models on the CPU and
relies on `enable_vram_management()` to stream layers to the GPU. On a 4090 this used
~24 GB of VRAM and ~43 GB of system RAM, and took ~20 minutes for one 1280×720, 77-frame
clip. Larger GPUs should be faster; this was not measured.

**Scope of the Motion Expert.** `Expert-Motion/test.py` evaluates on the released test set
and writes SMPL motion to `eval/`. It does not take an arbitrary song, and it does not render
video. The Appearance Expert's pose/face control videos are provided only as samples in
`Expert-Appearance/data/`.

---

## Citing MACE-Dance

MMC-Dance builds on MACE-Dance. If you use its experts, please cite:

```bibtex
@inproceedings{yang2026macedance,
  title={MACE-Dance: Motion-Appearance Cascaded Experts for Music-Driven Dance Video Generation},
  author={Yang, Kaixing and Zhu, Jiashu and Tang, Xulong and Peng, Ziqiao and Zhang, Xiangyue and Wang, Puwei and Wu, Jiahong and Chu, Xiangxiang and Liu, Hongyan and He, Jun},
  booktitle={Proceedings of the ACM SIGGRAPH Conference},
  year={2026}
}
```
