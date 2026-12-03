# MMC-Dance: Music–Motion Coupling in 3D Dance Generation

**Beyond Beat Alignment: Measuring and Improving Music–Motion Coupling in 3D Dance Generation**
Samir Kumar Patro, Xin Li · Texas A&M University

[![arXiv](https://img.shields.io/badge/arXiv-2612.01167-green)](https://arxiv.org/abs/2612.01167)
[![Project Page](https://img.shields.io/badge/Project_Page-MMC--Dance-blue)](https://sam-0505.github.io/MMC-Dance/)

This repository is a fork of [AMAP-ML/MACE-Dance](https://github.com/AMAP-ML/MACE-Dance). It contains the code for **MMC-Dance**, which builds on the released MACE-Dance Motion Expert, and the code for two new music–motion metrics. The original MACE-Dance README follows [further below](#-mace-dance-upstream-readme).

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

### Generating MMC-Dance samples

This uses the released MACE-Dance checkpoint (see the local setup notes below) and a trained critic. From `Expert-Motion/`, with the Motion Expert environment active:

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

MMC-Dance builds on MACE-Dance; if you use the underlying Motion Expert, please also cite the MACE-Dance paper (BibTeX at the end of this file).

---

## 🔽 MACE-Dance (upstream README)

The text below is the original README of [AMAP-ML/MACE-Dance](https://github.com/AMAP-ML/MACE-Dance), kept for the experts, datasets and weights this work builds on.

---

<p align="center">
  <h1 align="center">🎵 MACE-Dance</h1>
  <h3 align="center">Motion-Appearance Cascaded Experts for Music-Driven Dance Video Generation</h3>
<p align="center">
    Kaixing Yang<sup>1</sup> ·
    Jiashu Zhu<sup>2,*</sup> ·
    Xulong Tang<sup>5</sup> ·
    Ziqiao Peng<sup>1</sup> ·
    Xiangyue Zhang<sup>4</sup>
    <br>
    Puwei Wang<sup>1,†</sup> ·
    Jiahong Wu<sup>2,†</sup> ·
    Xiangxiang Chu<sup>2</sup> ·
    Hongyan Liu<sup>3,†</sup> ·
    Jun He<sup>1</sup>
    <br><br>
    <sup>1</sup>Renmin University of China &nbsp;
    <sup>2</sup>AMap, Alibaba &nbsp;
    <sup>3</sup>Tsinghua University &nbsp;
    <sup>4</sup>Wuhan University &nbsp;
    <sup>5</sup>Malou Tech Inc
    <br><br>
    <sup>*</sup>Project Leader &nbsp;
    <sup>†</sup>Corresponding Authors
</p>

  <p align="center">
    <a href="https://arxiv.org/abs/2512.18181">
      <img src="https://img.shields.io/badge/arXiv-MACE--Dance-green" alt="Paper">
    </a>
    <a href="https://sun-happy-ykx.github.io/MACE-Dance/">
      <img src="https://img.shields.io/badge/Project_Page-MACE--Dance-blue" alt="Project Page">
    </a>
    <a href="#">
      <img src="https://img.shields.io/badge/Conference-SIGGRAPH%202026-orange" alt="Conference">
    </a>
  </p>
</p>

<p align="center">
  <img src="teaser.png" width="90%" alt="MACE-Dance teaser">
</p>

<p align="center">
  <em>
    MACE-Dance is a cascaded expert framework for music-driven dance video generation,
    explicitly decoupling motion generation and appearance synthesis to produce
    kinematically plausible, artistically expressive, and visually coherent dance videos.
  </em>
</p>

---

## ✨ Overview

**MACE-Dance** is the official PyTorch implementation of the SIGGRAPH 2026 paper:

> **MACE-Dance: Motion-Appearance Cascaded Experts for Music-Driven Dance Video Generation**

Music-driven dance video generation is challenging because it requires simultaneously modeling:

- **Motion quality**: kinematically plausible and artistically expressive dance motion
- **Appearance quality**: high-fidelity visual synthesis with strong spatiotemporal consistency

To address this, **MACE-Dance** decomposes the task into two cascaded experts:

- **🕺 Motion Expert**: generates music-aligned **3D dance motion**
- **🎨 Appearance Expert**: synthesizes the final **dance video** conditioned on motion and reference appearance

Instead of using 2D keypoints as the intermediate representation, MACE-Dance adopts **3D SMPL motion**, which provides better spatial fidelity, cleaner supervision, and stronger robustness for downstream video synthesis.

---

## 🧩 Repository Structure

```bash
MACE-Dance/
├── Expert-Motion/           # Motion Expert: music-to-3D dance motion
├── Expert-Appearance/       # Appearance Expert: motion-guided video synthesis
├── Evaluation-Motion/       # Motion-dimension evaluation
├── Evaluation-Appearance/   # Appearance-dimension evaluation
├── teaser.png
└── README.md
```
---

## 📚 MA-Data Dataset

We provide **MA-Data**, a large-scale dataset for music-driven dance video generation, containing **~70K video clips** spanning **116 hours** across **20+ dance genres**. Please refer to the [dataset page](https://huggingface.co/datasets/GD-ML/MACE-Dance) for more details.


---

## 🏋️ Model Weights

The source code for **MACE-Dance** is fully open-source. For the model weights of the Appearance Expert, please visit the link below to request access or download:

👉 **[Click here to access MACE-Dance Model Weights](https://huggingface.co/GD-ML/MACE-Dance)**

---

## 📏 Evaluation Protocol

We provide a motion–appearance evaluation protocol for music-driven dance video generation, including motion quality assessment based on ViTPose keypoints and appearance quality assessment based on VBench. Please refer to `Evaluation-Motion` and `Evaluation-Appearance` for details.

---

## 📌 Notes

- The repository is organized into **expert modules** and **evaluation modules**.
- Please check the subfolder READMEs for environment setup, inference, and evaluation details.
- Some released example files are for demonstration only; please replace them with your own predictions / ground-truth files during evaluation.

---

## 🛠️ Local Setup Notes (tested on a single RTX 4090, 24 GB)

These notes are specific to this fork and are not from the original authors.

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

## 📄 Citation

If you find this project useful, please consider citing our paper:

```bibtex
@inproceedings{yang2026macedance,
  title={MACE-Dance: Motion-Appearance Cascaded Experts for Music-Driven Dance Video Generation},
  author={Yang, Kaixing and Zhu, Jiashu and Tang, Xulong and Peng, Ziqiao and Zhang, Xiangyue and Wang, Puwei and Wu, Jiahong and Chu, Xiangxiang and Liu, Hongyan and He, Jun},
  booktitle={Proceedings of the ACM SIGGRAPH Conference},
  year={2026}
}
```

---

## 🙏 Acknowledgement

This work was supported in part by the National Nature Science Foundation of China under Grants **62436010**, **72572090**, **62572474**, and **62172421**, and in part by the Tsinghua University School of Economics and Management Research Grant.
