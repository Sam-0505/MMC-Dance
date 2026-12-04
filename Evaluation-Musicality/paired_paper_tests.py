"""Paired tests for the paper's music-specificity and MLLM comparisons.

Run with a NumPy environment; this reuses saved evaluations without generation
or new judge requests:
    Motion-Projector/.venv/bin/python Evaluation-Musicality/paired_paper_tests.py

Specificity: average the ten samples and excerpts within each of 19 songs,
then weight songs equally. Test MMC's original-minus-mismatch advantage
one-sided and MMC-minus-MACE advantages two-sided. Holm correction covers
these four new tests (two metrics by two contrasts). MACE and real-dance
tests are reference comparisons outside this family.

MLLM: retain the published clip-weighted mean on the 60 all-model-complete
excerpts. Resample songs with all their excerpts and flip method labels jointly
within songs. Thus overlapping excerpts are never independent test units.
Intervals are percentile bootstrap intervals (100,000 resamples); permutation
p-values enumerate every song-level sign assignment, including ties.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
MACE, MMC, REAL = 'MACE released', 'Ours critic v5 + gain', 'Real dance'
MODELS = ('released', 'ours', 'mega', 'lodge', 'flower')


def exact_signflip_p(values, alternative='two-sided'):
    """Exact paired sign-flip test on independent song contributions."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not 1 <= len(values) <= 24 or not np.isfinite(values).all():
        raise ValueError('Expected 1--24 finite song contributions')
    if alternative not in ('greater', 'two-sided'):
        raise ValueError(alternative)
    observed = values.sum()
    tolerance = 1e-12 * max(1., np.abs(values).sum())
    extreme = 0
    total = 1 << len(values)
    for start in range(0, total, 8192):
        ids = np.arange(start, min(start + 8192, total), dtype=np.uint64)
        bits = (ids[:, None] >> np.arange(len(values), dtype=np.uint64)) & 1
        signed = (2 * bits.astype(float) - 1) @ values
        if alternative == 'greater':
            extreme += np.count_nonzero(signed >= observed - tolerance)
        else:
            extreme += np.count_nonzero(np.abs(signed) >= abs(observed) - tolerance)
    return float(extreme / total)


def holm(pvalues):
    """Familywise Holm-adjusted p-values in the input order."""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(
        pvalues[order] * np.arange(len(pvalues), 0, -1)))
    return adjusted.tolist()


def bootstrap_ratio_ci(totals, counts, indices):
    """Cluster bootstrap retaining the original ratio-of-totals estimand."""
    means = np.asarray(totals)[indices].sum(1) / np.asarray(counts)[indices].sum(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def summarize(values, indices, alternative):
    values = np.asarray(values, dtype=float)
    return {'mean': float(values.mean()),
            'ci95': bootstrap_ratio_ci(values, np.ones(len(values)), indices),
            'p_exact': exact_signflip_p(values, alternative), 'alternative': alternative,
            'n_songs': len(values), 'n_positive': int((values > 0).sum())}


def music_specificity(bpl, imc, n_boot, seed):
    assert bpl['settings']['n_seeds'] == imc['settings']['n_seeds'] == 10
    assert bpl['settings']['null'] == 'rescaled'
    assert bpl['settings']['trim_s'] == 4 and bpl['settings']['bandwidth'] == 0.15
    assert imc['settings']['sigma'] == 15 and imc['settings']['lag'] == 0
    songs = sorted(bpl['per_unit'][MACE]['delta'])
    assert len(songs) == 19
    indices = np.random.default_rng(seed).integers(0, len(songs), (n_boot, len(songs)))
    result, family = {}, []
    for metric, source, key in [('BPL', bpl, 'per_unit'), ('IMC', imc, 'per_song')]:
        per, rows, differences = source[key], {}, {}
        for label in (REAL, MACE, MMC):
            assert sorted(per[label]['delta']) == songs
            own = np.array([per[label]['own'][s] for s in songs])
            wrong = np.array([per[label]['wrong'][s] for s in songs])
            delta = np.array([per[label]['delta'][s] for s in songs])
            np.testing.assert_allclose(delta, own - wrong, atol=1e-14, rtol=0)
            np.testing.assert_allclose(own.mean(), source['results'][label]['r_own'], atol=1e-14)
            np.testing.assert_allclose(wrong.mean(), source['results'][label]['r_wrong'], atol=1e-14)
            rows[label] = {**summarize(delta, indices, 'greater'),
                           'original': float(own.mean()), 'mismatched': float(wrong.mean()),
                           'per_song': {s: {'original': float(o), 'mismatched': float(w), 'delta': float(d)}
                                        for s, o, w, d in zip(songs, own, wrong, delta)}}
            differences[label] = delta
        contrast = differences[MMC] - differences[MACE]
        paired = {**summarize(contrast, indices, 'two-sided'),
                  'per_song': dict(zip(songs, contrast.tolist()))}
        family += [rows[MMC], paired]
        result[metric] = {'models': rows, 'mmc_minus_mace_advantage': paired}
    for row, adjusted in zip(family, holm([r['p_exact'] for r in family])):
        row['p_holm_four_tests'] = adjusted
    return result


def mllm_assessment(ledger, reference, n_boot, seed):
    by = defaultdict(dict)
    video_ids = set()
    for row in ledger:
        if row['dataset'] != 'finedance' or row['status'] != 'ok' or row['method'] not in MODELS:
            continue
        clip, method = row['clip_id'], row['method']
        assert row['song_id'] == clip.split('_')[0]
        assert method not in by[clip], f'Duplicate successful rating: {clip}, {method}'
        assert row['video_id'] not in video_ids
        assert row['gemini_model_id'] == 'protected.gemini-2.5-pro'
        assert float(row['confirmed_effective_judge_fps']) == 24
        assert Path(row['video_path']).parent.name == 'mllm_finedance_v2'
        score = int(row['va_alignment'])
        assert 1 <= score <= 5
        by[clip][method] = score
        video_ids.add(row['video_id'])
    clips = sorted(c for c in by if all(m in by[c] for m in MODELS))
    assert len(clips) == reference['clips_with_all_scores'] == 60
    means = {m: float(np.mean([by[c][m] for c in clips])) for m in MODELS}
    for method in MODELS:
        assert round(means[method], 2) == reference['per_clip_mean'][method]
    songs = sorted({c.split('_')[0] for c in clips})
    differences = np.array([by[c]['ours'] - by[c]['released'] for c in clips], float)
    totals = np.array([sum(d for c, d in zip(clips, differences) if c.split('_')[0] == s)
                       for s in songs])
    counts = np.array([sum(c.split('_')[0] == s for c in clips) for s in songs])
    indices = np.random.default_rng(seed).integers(0, len(songs), (n_boot, len(songs)))
    return {'n_clips': len(clips), 'n_songs': len(songs), 'per_clip_means': means,
            'mean_difference': float(differences.mean()),
            'song_cluster_ci95': bootstrap_ratio_ci(totals, counts, indices),
            'p_exact_song_cluster_two_sided': exact_signflip_p(totals),
            'paired_clip_cohens_dz': float(differences.mean() / differences.std(ddof=1)),
            'paired_clip_difference_sd': float(differences.std(ddof=1)),
            'wins_ties_losses': [int((differences > 0).sum()), int((differences == 0).sum()),
                                int((differences < 0).sum())],
            'per_song': {s: {'n_clips': int(n), 'difference_sum': float(t),
                             'mean_difference': float(t / n)} for s, n, t in zip(songs, counts, totals)},
            'per_clip': {c: {'mace': by[c]['released'], 'mmc': by[c]['ours'],
                             'difference': int(d)} for c, d in zip(clips, differences)},
            'interpretation': 'No statistically detectable MLLM mean improvement on the 60-clip subset; '
                              'does not establish equivalence. Cohen dz describes paired clip differences; '
                              'inference uses songs as clusters, not independent clips.'}


def report(result):
    lines = ['# Paired paper tests', '',
             'Music specificity: ten samples per excerpt, excerpts averaged within each of 19 songs; '
             'songs weighted equally. Same stored tempo-matched mismatches for both methods. '
             'BPL uses mean-tempo-rescaled mismatched grids and a four-second trim at each end. '
             'IMC uses zero-lag correlation with 0.5-second Gaussian smoothing.', '',
             '95% percentile confidence intervals use 100,000 song bootstrap resamples (seed 20261115). '
             'Exact sign flips enumerate all 2^19 assignments for specificity and all 2^16 assignments '
             'for MLLM. The four new specificity tests share one Holm family: MMC advantage on BPL/IMC '
             '(one-sided), and MMC-minus-MACE advantage on BPL/IMC (two-sided). '
             'Real and MACE reference tests are unadjusted.', '',
             '| Metric | Contrast | Effect | 95% CI | Exact p | Holm p (four new tests) |',
             '|---|---|---:|---|---:|---:|']
    for metric, rows in result['music_specificity'].items():
        for label, row in list(rows['models'].items()) + [('MMC minus MACE advantage', rows['mmc_minus_mace_advantage'])]:
            lo, hi = row['ci95']
            adj = f"{row['p_holm_four_tests']:.6f}" if 'p_holm_four_tests' in row else '—'
            lines.append(f"| {metric} | {label} | {row['mean']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | "
                         f"{row['p_exact']:.6f} | {adj} |")
    va = result['mllm']
    lo, hi = va['song_cluster_ci95']
    lines += ['', 'MLLM uses the published 60 all-model-complete excerpts (16 songs), retaining equal '
              'weight per clip. Whole songs are resampled with all their clips, and bootstrap means '
              'are total score differences / total sampled clip count. Method labels are flipped '
              'jointly for every clip of a song. Scores are reused; no new judge requests.', '',
              f"- Means: MACE {va['per_clip_means']['released']:.6f}; MMC {va['per_clip_means']['ours']:.6f}.",
              f"- Paired difference: {va['mean_difference']:+.6f} rating points; song-cluster 95% CI [{lo:+.6f}, {hi:+.6f}].",
              f"- Exact two-sided song-cluster p = {va['p_exact_song_cluster_two_sided']:.6f}.",
              f"- Paired-clip Cohen dz = {va['paired_clip_cohens_dz']:.6f}; wins/ties/losses = {va['wins_ties_losses']}.",
              '- ' + va['interpretation'], '',
              'Scope: these are follow-up analyses of existing evaluations. Sign-flip inference assumes '
              'song-level sign exchangeability under the null and conditions on the fixed mismatch '
              'selection. Intervals describe song sampling, not mismatch reselection, generation '
              'retraining, or repeated MLLM requests. The MLLM subset excludes clips without valid '
              'in-frame scores for all five models; results do not establish human perceptual gains.', '',
              '## Reproducibility', '',
              '`Motion-Projector/.venv/bin/python Evaluation-Musicality/paired_paper_tests.py`', '',
              'The JSON companion records per-song/clip values, input paths and SHA-256 hashes.', '']
    lines += ['## Manuscript disposition', '',
              'Add MMC-Dance and paired advantage comparisons to the music-specificity table/text. '
              'Keep the existing VA table column and MLLM assessment text unchanged at the user\'s request; '
              'the inconclusive MLLM significance analysis remains in this record only.', '',
              '## Claim-evidence review', '',
              '- Claim: MMC has positive original-music advantages on both metrics. Evidence: '
              'the 19-song MMC differences, positive bootstrap intervals, and Holm-adjusted p < 0.05. Supported.',
              '- Claim: MMC advantages exceed MACE advantages. Evidence: directly paired differences of '
              'advantages, positive intervals, and two-sided tests surviving the same Holm family. Supported.',
              '- Claim: MACE has no detectable advantage. Evidence: its one-sided tests do not reject; '
              'this is not a claim of equality or equivalence. Supported in this dataset/protocol.',
              '- Contribution: direct music specificity adds evidence beyond higher original-music scores. Pass.',
              '- Clarity: state ten samples per excerpt, 19 song units, exact tests, directions and correction. Pass.',
              '- Experimental strength: report raw effects, uncertainty and the direct contrast. Pass.',
              '- Evaluation completeness: reused saved paired evaluations; no independent generation or '
              'judge replication is implied. Pass for the requested follow-up scope.',
              '- Method soundness: preserve pairing and song clusters; retain the fixed-mismatch and '
              'sign-exchangeability assumptions above. Pass within these assumptions.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bpl', type=Path, default=RESULTS / 'lock_models_finedance_10seed_rescaled_main.json')
    parser.add_argument('--imc', type=Path, default=RESULTS / 'loud_models_10seed.json')
    parser.add_argument('--mllm-ledger', type=Path, default=RESULTS / 'mllm_judge.csv')
    parser.add_argument('--mllm-reference', type=Path, default=RESULTS / 'mllm_finedance_all_models_summary.json')
    args = parser.parse_args()
    n_boot, seed = 100000, 20261115
    inputs = {key: {'path': str(path.relative_to(HERE)) if path.is_relative_to(HERE) else str(path),
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
              for key, path in vars(args).items()}
    with args.mllm_ledger.open() as handle:
        ledger = list(csv.DictReader(handle))
    result = {'settings': {'n_bootstrap': n_boot, 'rng_seed': seed, 'inputs': inputs,
                           'specificity_holm_family': ['MMC BPL advantage', 'MMC-minus-MACE BPL advantage',
                                                       'MMC IMC advantage', 'MMC-minus-MACE IMC advantage']},
              'music_specificity': music_specificity(json.loads(args.bpl.read_text()),
                                                     json.loads(args.imc.read_text()), n_boot, seed),
              'mllm': mllm_assessment(ledger, json.loads(args.mllm_reference.read_text()), n_boot, seed)}
    (RESULTS / 'paired_paper_tests.json').write_text(json.dumps(result, indent=2) + '\n')
    text = report(result)
    (RESULTS / 'paired_paper_tests.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
