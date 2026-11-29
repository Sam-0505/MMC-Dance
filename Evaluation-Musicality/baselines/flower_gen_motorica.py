"""FlowerDance (FineDance checkpoint train-3700.pt) on the 289 Motorica analysis slices, 3 samples per slice (2026-11-23).

Same slices and order as data/motorica/{mega,lodge,mace_local2s_criticv5_...gain} (motorica_common.pool / slice_starts,
non-overlapping offsets o % 1020 == 0 = beat_suite.load_motorica order; checked against mega/slices.json). Sampling exactly as
flower_gen_finedance.py (21 Euler MeanFlow steps, its FK, Z-up like MACE). Music: the 35-d baseline features extracted from
each slice's own wav (audio_features.extract_baseline, as gen_mace_motorica.py), normalized with FlowerDance's training bounds.
Genre: MACE's style label of the take (motorica_common.STYLE_TO_MACE; all five are FlowerDance genres). Seed s, chunk starting
at slice c: torch.manual_seed(1000 * s + c). Out of domain for FlowerDance (trained on FineDance), as for every model.

    cd /home/sam0505/Documents/Code/dance_baselines/FlowerDance
    WANDB_MODE=offline /home/sam0505/Documents/Code/MACE-Dance/Expert-Motion/.venv/bin/python \
        /home/sam0505/Documents/Code/MACE-Dance/Evaluation-Musicality/baselines/flower_gen_motorica.py --seeds 3

Writes Evaluation-Musicality/data/motorica/flower/joints.npy (289, 3, 1020, 24, 3) float16 + slices.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

EVAL = '/home/sam0505/Documents/Code/MACE-Dance/Evaluation-Musicality'
sys.path.insert(0, os.path.join(EVAL, 'baselines'))
sys.path.insert(0, EVAL)
import audio_features as af  # noqa: E402
from motorica_common import ROOT, STYLE_TO_MACE, SLICE_LEN, pool, slice_starts, style, wav_path  # noqa: E402
from flower_gen_finedance import sample, CHUNK, inf  # noqa: E402  (chdirs into the FlowerDance repo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--clips', type=int, default=None, help='only the first N slices (quick test)')
    ap.add_argument('--checkpoint', default=os.path.join(os.getcwd(), 'ckpt', 'train-3700.pt'))
    a = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(ROOT), 'flower' if a.clips is None else 'flower_test')
    os.makedirs(out_dir, exist_ok=True)

    slices, feats = [], []
    for t in pool():
        y = af.load_audio(wav_path(t))
        for o in slice_starts(t):
            if o % 1020:
                continue
            f = af.extract_baseline(y[o * af.HOP_LENGTH:(o + SLICE_LEN + 1) * af.HOP_LENGTH])[:SLICE_LEN]
            assert len(f) == SLICE_LEN, (t, o, len(f))
            slices.append((t, o))
            feats.append(f)
    ref = [tuple(x) for x in json.load(open(os.path.join(os.path.dirname(ROOT), 'mega', 'slices.json')))['slices']]
    assert slices == ref, 'slice list differs from data/motorica/mega'
    if a.clips:
        slices, feats = slices[:a.clips], feats[:a.clips]
    raw = np.stack(feats).astype(np.float32)
    styles = [STYLE_TO_MACE[style(t)] for t, _ in slices]
    gid = [inf.GENRES.index(g) for g in styles]
    feats = inf.normalize_features(raw)
    print(len(slices), 'slices; features', raw.shape, 'normalized range', float(feats.min()), float(feats.max()), flush=True)

    model = inf.load_model(inf.resolve_checkpoint(a.checkpoint))
    out = np.zeros((len(slices), a.seeds, SLICE_LEN, 24, 3), dtype=np.float16)
    for s in range(a.seeds):
        for c in range(0, len(slices), CHUNK):
            j, _, _ = sample(model, feats[c:c + CHUNK], gid[c:c + CHUNK], 1000 * s + c)
            assert np.isfinite(j).all()
            out[c:c + len(j), s] = j[:, :SLICE_LEN]
        print('seed', s, 'done', flush=True)
    np.save(os.path.join(out_dir, 'joints.npy'), out)
    with open(os.path.join(out_dir, 'slices.json'), 'w') as f:
        json.dump({'slices': slices, 'styles': styles, 'note': 'FlowerDance train-3700.pt; slice i = take t from frame o '
                   '(30 fps), 34 s; order = beat_suite.load_motorica order (= mega/slices.json)'}, f)
    print('saved', out_dir, out.shape)


if __name__ == '__main__':
    main()
