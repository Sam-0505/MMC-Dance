"""Audio-only RMS proxy study on the existing FineDance music pool.

Primary: zero-lag within-window Pearson/Spearman at Gaussian sigma=15 frames.
Sensitivity: sigma=2 and no smoothing. All three features receive identical
smoothing after cropping to 34 s, as in the existing IMC analyses. Windows have
17 s stride; correlations are averaged within each distinct music piece first.
Bootstrap intervals resample pieces, never overlapping windows independently.

Pool fixed before extraction: 150 non-test pieces from finedance_release_loud.json
plus its 19 test songs. Duplicate non-test recordings are represented once. Song
130 is retained: its motion/audio length mismatch is irrelevant to audio-only
correlations. No Motorica, pulse clarity, tempo, centroid, or motion is analyzed.

Percussive RMS is energy of HPSS percussion, NOT onset-attack percussiveness.
Treble is positive spectral-magnitude change at 6.4--12.8 kHz. These match the
existing audio_features.py / accent_overlap.py extraction definitions.

Run from any directory with Expert-Motion/.venv/bin/python.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata

import audio_features as af

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
AUDIO = HERE / 'data/finedance/finedance/music_wav'
CACHE = HERE / 'data/rms_proxy_finedance'
STEM = 'rms_proxy_finedance'
SCALES = {'primary_s15': 15, 'fast_s2': 2, 'unsmoothed': 0}
PAIRS = {'percussive_rms': 'perc', 'treble_flux': 'treble'}
WINDOW, STRIDE = 1020, 510


def correlation(x, y):
    x, y = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(np.dot(x, y) / denominator, -1, 1)) if denominator > 0 else None


def extract(song):
    path = AUDIO / f'{song}.wav'
    stat = path.stat()
    cache = CACHE / f'{song}.npz'
    key = np.array([stat.st_size, stat.st_mtime_ns], dtype=np.int64)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if np.array_equal(saved['audio_key'], key):
                return {k: saved[k].copy() for k in ('loud', 'perc', 'treble')}
    y = af.load_audio(path)
    loud = af.rms_envelope(y)
    perc = librosa.feature.rms(y=librosa.effects.percussive(y), hop_length=af.HOP_LENGTH)[0]
    y48, _ = librosa.load(path, sr=48000)
    spectrum = np.abs(librosa.stft(y48, n_fft=4096, hop_length=1600))
    frequencies = librosa.fft_frequencies(sr=48000, n_fft=4096)
    change = np.diff(spectrum[(frequencies >= 6400) & (frequencies < 12800)], axis=1)
    treble = np.r_[0., np.maximum(change, 0).sum(axis=0)]
    length = min(len(loud), len(perc), len(treble), int(len(y) / af.SR * af.FPS))
    signals = {k: np.asarray(v[:length], dtype=np.float64)
               for k, v in [('loud', loud), ('perc', perc), ('treble', treble)]}
    assert all(np.isfinite(v).all() for v in signals.values()), song
    np.savez_compressed(cache, audio_key=key, **signals)
    return signals


def study_piece(job):
    song, subset, genre = job
    signals = extract(song)
    rows, skipped_silence, skipped_constant = [], 0, 0
    for offset in range(0, len(signals['loud']) - WINDOW + 1, STRIDE):
        raw = {k: v[offset:offset + WINDOW] for k, v in signals.items()}
        if np.mean(raw['loud'] < 1e-6) > 0.5:
            skipped_silence += 1
            continue
        for scale, sigma in SCALES.items():
            smooth = {k: gaussian_filter1d(v, sigma) if sigma else v for k, v in raw.items()}
            for pair, feature in PAIRS.items():
                x, y = smooth['loud'], smooth[feature]
                r = correlation(x, y)
                if r is None:
                    skipped_constant += 1
                    continue
                rho = correlation(rankdata(x), rankdata(y))
                assert rho is not None and np.isfinite(r) and np.isfinite(rho)
                rows.append({'piece': song, 'subset': subset, 'genre': genre,
                             'offset_frames': offset, 'scale': scale, 'pair': pair,
                             'pearson': r, 'spearman': rho})
    return {'piece': song, 'duration_s': len(signals['loud']) / af.FPS,
            'skipped_silent_windows': skipped_silence,
            'skipped_constant_comparisons': skipped_constant, 'rows': rows}


def bootstrap_summary(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(0)
    means = values[rng.integers(len(values), size=(10000, len(values)))].mean(axis=1)
    return {'n_pieces': len(values), 'mean': float(values.mean()),
            'mean_ci95': np.percentile(means, [2.5, 97.5]).tolist(),
            'median': float(np.median(values)), 'iqr': np.percentile(values, [25, 75]).tolist(),
            'fraction_ge_0_5': float(np.mean(values >= .5)),
            'fraction_ge_0_7': float(np.mean(values >= .7))}


def plot_results(rows, stem):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (pair, _) in zip(axes, PAIRS.items()):
        data = [[r[m] for r in rows if r['scale'] == 'primary_s15' and r['pair'] == pair]
                for m in ('pearson', 'spearman')]
        boxes = ax.boxplot(data, labels=['Pearson', 'Spearman'], patch_artist=True,
                           showfliers=False, widths=.4)
        rng = np.random.default_rng(0)
        for i, (values, color) in enumerate(zip(data, ['#326b9b', '#aa6c39']), 1):
            boxes['boxes'][i-1].set(facecolor=color, alpha=.22)
            ax.scatter(i + rng.uniform(-.12, .12, len(values)), values, s=9, alpha=.35,
                       color=color, edgecolors='none')
        ax.axhline(0, color='.6', lw=.7)
        ax.set_title('RMS vs ' + ('percussive energy' if pair == 'percussive_rms' else 'treble spectral flux'))
        ax.set_ylim(-1, 1)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Within-window correlation, averaged per song')
    fig.suptitle('FineDance: RMS feature overlap at the IMC timescale', fontsize=12)
    fig.text(.5, .015, 'Each point is one distinct music piece; identical Gaussian smoothing (sigma = 15 frames).',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .94))
    fig.savefig(RESULTS / f'{stem}.png', dpi=180)
    fig.savefig(RESULTS / f'{stem}.svg')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='Smoke run; uses separate output names.')
    args = parser.parse_args()
    started = time.perf_counter()
    assert np.isclose(correlation(np.arange(10.), np.arange(10.)), 1.)
    assert correlation(np.ones(10), np.arange(10.)) is None
    pool_path = RESULTS / 'finedance_release_loud.json'
    pool = json.loads(pool_path.read_text())
    test = pool['excluded']['test']
    assert len(pool['pieces']) == 150 and len(test) == 19
    assert not (set(pool['pieces']) & set(test))
    jobs = [(p, 'non_test', pool['genre'][p]) for p in pool['pieces']]
    for p in test:
        label = json.loads((AUDIO.parent / 'label_json' / f'{p}.json').read_text())
        jobs.append((p, 'test', label['style2']))
    jobs.sort()
    canonical = {s: p for p, members in pool['duplicate_groups_all_songs'].items() for s in members}
    assert len({canonical.get(p, p) for p, _, _ in jobs}) == len(jobs), 'Duplicate music in pool'
    if args.limit:
        jobs = jobs[:args.limit]
    CACHE.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f'{len(jobs)} unique audio pieces; {args.workers} workers; primary sigma=15, controls=2/0', flush=True)
    done = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(study_piece, job): job[0] for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            done.append(result)
            if len(done) == 1 or len(done) % 10 == 0 or len(done) == len(jobs):
                print(f'{len(done)}/{len(jobs)} finished, elapsed {time.perf_counter()-started:.1f}s', flush=True)
    windows = [r for piece in sorted(done, key=lambda p: p['piece']) for r in piece['rows']]
    per_piece = []
    for job in jobs:
        for scale in SCALES:
            for pair in PAIRS:
                rows = [r for r in windows if r['piece'] == job[0] and r['scale'] == scale and r['pair'] == pair]
                if rows:
                    per_piece.append({'piece': job[0], 'subset': job[1], 'genre': job[2],
                                      'scale': scale, 'pair': pair, 'n_windows': len(rows),
                                      **{m: float(np.mean([r[m] for r in rows])) for m in ('pearson', 'spearman')}})
    summary = {}
    for subset in ['all', 'test', 'non_test']:
        summary[subset] = {}
        for scale in SCALES:
            summary[subset][scale] = {}
            for pair in PAIRS:
                rows = [r for r in per_piece if r['scale'] == scale and r['pair'] == pair
                        and (subset == 'all' or r['subset'] == subset)]
                if rows:
                    summary[subset][scale][pair] = {m: bootstrap_summary([r[m] for r in rows])
                                                   for m in ('pearson', 'spearman')}
    stem = STEM + ('_smoke' if args.limit else '')
    out = {'created_utc': datetime.now(timezone.utc).isoformat(),
           'settings': {'sample_rate': af.SR, 'fps': af.FPS, 'rms_frame_length': 2048,
                       'flux_sample_rate': 48000, 'flux_n_fft': 4096, 'flux_hop': 1600,
                       'treble_hz': [6400, 12800], 'scales_sigma_frames': SCALES,
                       'window_frames': WINDOW, 'stride_frames': STRIDE, 'lag_frames': 0,
                       'aggregation': 'arithmetic mean windows per piece, then equal-weight pieces',
                       'bootstrap_unit': 'piece', 'bootstrap_n': 10000, 'seed': 0,
                       'silent_window_rule': 'exclude if >50% raw RMS frames <1e-6',
                       'pool_manifest': str(pool_path.relative_to(HERE)),
                       'pool_sha256': hashlib.sha256(pool_path.read_bytes()).hexdigest(),
                       'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       'versions': {'numpy': np.__version__, 'librosa': librosa.__version__}},
           'n_pieces': len(jobs), 'pieces': {j[0]: {'subset': j[1], 'genre': j[2]} for j in jobs},
           'quality': [{k: v for k, v in p.items() if k != 'rows'} for p in sorted(done,key=lambda p:p['piece'])],
           'summary': summary, 'per_piece': per_piece, 'per_window': windows,
           'elapsed_s': time.perf_counter() - started}
    (RESULTS / f'{stem}.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    with (RESULTS / f'{stem}_per_piece.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_piece[0]))
        writer.writeheader()
        writer.writerows(per_piece)
    lines = ['# FineDance audio-only RMS proxy study', '',
             f'{len(jobs)} distinct music pieces. Zero-lag correlations in 34-second windows, 17-second stride.',
             'Equal-weight pieces; overlapping windows are averaged within piece before bootstrap.', '',
             'Primary Gaussian sigma: 15 frames (0.5 s at 30 fps); all features smoothed identically.',
             'Percussive RMS measures HPSS percussion energy, not onset-attack sharpness.', '',
             '| Subset | Sigma | RMS vs | N pieces | Mean Pearson [95% CI] | Mean Spearman [95% CI] |',
             '|---|---:|---|---:|---|---|']
    for subset, scales in summary.items():
        for scale, pairs in scales.items():
            for pair, stats in pairs.items():
                a, b = stats['pearson'], stats['spearman']
                fmt = lambda s: f"{s['mean']:.3f} [{s['mean_ci95'][0]:.3f}, {s['mean_ci95'][1]:.3f}]"
                lines.append(f"| {subset} | {SCALES[scale]} | {pair} | {a['n_pieces']} | {fmt(a)} | {fmt(b)} |")
    lines += ['', 'The pool contains 150 eligible non-test pieces plus the 19 test songs; it is not all 207 release recordings.',
              'Non-test duplicate recordings are represented once using the existing frozen music groups.',
              'Test song 130 is included because this analysis uses no motion/audio alignment.',
              'Primary correlations quantify temporal feature overlap, not motion coupling or perceived musicality.',
              'Different timescales are reported in full; the primary scale was chosen before extraction.',
              'Bootstrap intervals describe between-piece uncertainty; frames/windows are not independent observations.',
              'A high correlation would support shared variation, not replacement of all information in a descriptor.',
              'Per-piece and per-window coefficients, quality exclusions, extraction parameters, and hashes are in the JSON.',
              '', f'![Primary within-song correlations]({stem}.png)']
    (RESULTS / f'{stem}.md').write_text('\n'.join(lines) + '\n')
    plot_results(per_piece, stem)
    print('\n'.join(lines[:15]), flush=True)
    print(f'Saved {RESULTS / stem}; elapsed {out["elapsed_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
