# Paired paper tests

Music specificity: ten samples per excerpt, excerpts averaged within each of 19 songs; songs weighted equally. Same stored tempo-matched mismatches for both methods. BPL uses mean-tempo-rescaled mismatched grids and a four-second trim at each end. IMC uses zero-lag correlation with 0.5-second Gaussian smoothing.

95% percentile confidence intervals use 100,000 song bootstrap resamples (seed 20261115). Exact sign flips enumerate all 2^19 assignments for specificity and all 2^16 assignments for MLLM. The four new specificity tests share one Holm family: MMC advantage on BPL/IMC (one-sided), and MMC-minus-MACE advantage on BPL/IMC (two-sided). Real and MACE reference tests are unadjusted.

| Metric | Contrast | Effect | 95% CI | Exact p | Holm p (four new tests) |
|---|---|---:|---|---:|---:|
| BPL | Real dance | +0.038970 | [+0.012510, +0.065019] | 0.005503 | — |
| BPL | MACE released | -0.001137 | [-0.005698, +0.004261] | 0.650919 | — |
| BPL | Ours critic v5 + gain | +0.025225 | [+0.012820, +0.039469] | 0.000257 | 0.000772 |
| BPL | MMC minus MACE advantage | +0.026363 | [+0.014387, +0.040126] | 0.000137 | 0.000549 |
| IMC | Real dance | +0.126627 | [+0.014637, +0.228499] | 0.019627 | — |
| IMC | MACE released | -0.001451 | [-0.040846, +0.035685] | 0.528048 | — |
| IMC | Ours critic v5 + gain | +0.120970 | [+0.015870, +0.227202] | 0.021740 | 0.030945 |
| IMC | MMC minus MACE advantage | +0.122422 | [+0.037157, +0.210466] | 0.015472 | 0.030945 |

MLLM uses the published 60 all-model-complete excerpts (16 songs), retaining equal weight per clip. Whole songs are resampled with all their clips, and bootstrap means are total score differences / total sampled clip count. Method labels are flipped jointly for every clip of a song. Scores are reused; no new judge requests.

- Means: MACE 2.983333; MMC 3.066667.
- Paired difference: +0.083333 rating points; song-cluster 95% CI [-0.365854, +0.442623].
- Exact two-sided song-cluster p = 0.749481.
- Paired-clip Cohen dz = 0.040117; wins/ties/losses = [23, 16, 21].
- No statistically detectable MLLM mean improvement on the 60-clip subset; does not establish equivalence. Cohen dz describes paired clip differences; inference uses songs as clusters, not independent clips.

Scope: these are follow-up analyses of existing evaluations. Sign-flip inference assumes song-level sign exchangeability under the null and conditions on the fixed mismatch selection. Intervals describe song sampling, not mismatch reselection, generation retraining, or repeated MLLM requests. The MLLM subset excludes clips without valid in-frame scores for all five models; results do not establish human perceptual gains.

## Reproducibility

`Motion-Projector/.venv/bin/python Evaluation-Musicality/paired_paper_tests.py`

The JSON companion records per-song/clip values, input paths and SHA-256 hashes.

## Manuscript disposition

Add MMC-Dance and paired advantage comparisons to the music-specificity table/text. Keep the existing VA table column and MLLM assessment text unchanged at the user's request; the inconclusive MLLM significance analysis remains in this record only.

## Claim-evidence review

- Claim: MMC has positive original-music advantages on both metrics. Evidence: the 19-song MMC differences, positive bootstrap intervals, and Holm-adjusted p < 0.05. Supported.
- Claim: MMC advantages exceed MACE advantages. Evidence: directly paired differences of advantages, positive intervals, and two-sided tests surviving the same Holm family. Supported.
- Claim: MACE has no detectable advantage. Evidence: its one-sided tests do not reject; this is not a claim of equality or equivalence. Supported in this dataset/protocol.
- Contribution: direct music specificity adds evidence beyond higher original-music scores. Pass.
- Clarity: state ten samples per excerpt, 19 song units, exact tests, directions and correction. Pass.
- Experimental strength: report raw effects, uncertainty and the direct contrast. Pass.
- Evaluation completeness: reused saved paired evaluations; no independent generation or judge replication is implied. Pass for the requested follow-up scope.
- Method soundness: preserve pairing and song clusters; retain the fixed-mismatch and sign-exchangeability assumptions above. Pass within these assumptions.
