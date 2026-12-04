# FineDance audio-only RMS proxy study

169 distinct music pieces. Zero-lag correlations in 34-second windows, 17-second stride.
Equal-weight pieces; overlapping windows are averaged within piece before bootstrap.

Primary Gaussian sigma: 15 frames (0.5 s at 30 fps); all features smoothed identically.
Percussive RMS measures HPSS percussion energy, not onset-attack sharpness.

| Subset | Sigma | RMS vs | N pieces | Mean Pearson [95% CI] | Mean Spearman [95% CI] |
|---|---:|---|---:|---|---|
| all | 15 | percussive_rms | 169 | 0.621 [0.586, 0.655] | 0.556 [0.518, 0.594] |
| all | 15 | treble_flux | 169 | 0.364 [0.322, 0.404] | 0.315 [0.275, 0.354] |
| all | 2 | percussive_rms | 169 | 0.629 [0.602, 0.656] | 0.627 [0.599, 0.654] |
| all | 2 | treble_flux | 169 | 0.202 [0.174, 0.229] | 0.254 [0.222, 0.285] |
| all | 0 | percussive_rms | 169 | 0.641 [0.614, 0.667] | 0.633 [0.607, 0.658] |
| all | 0 | treble_flux | 169 | 0.137 [0.119, 0.155] | 0.259 [0.235, 0.282] |
| test | 15 | percussive_rms | 19 | 0.638 [0.506, 0.753] | 0.571 [0.418, 0.705] |
| test | 15 | treble_flux | 19 | 0.375 [0.250, 0.498] | 0.314 [0.184, 0.439] |
| test | 2 | percussive_rms | 19 | 0.638 [0.533, 0.731] | 0.636 [0.523, 0.733] |
| test | 2 | treble_flux | 19 | 0.229 [0.150, 0.307] | 0.281 [0.194, 0.367] |
| test | 0 | percussive_rms | 19 | 0.664 [0.565, 0.752] | 0.646 [0.545, 0.734] |
| test | 0 | treble_flux | 19 | 0.162 [0.112, 0.211] | 0.279 [0.211, 0.348] |
| non_test | 15 | percussive_rms | 150 | 0.619 [0.583, 0.654] | 0.554 [0.516, 0.592] |
| non_test | 15 | treble_flux | 150 | 0.362 [0.319, 0.403] | 0.315 [0.274, 0.355] |
| non_test | 2 | percussive_rms | 150 | 0.628 [0.600, 0.655] | 0.626 [0.598, 0.653] |
| non_test | 2 | treble_flux | 150 | 0.199 [0.170, 0.227] | 0.251 [0.217, 0.284] |
| non_test | 0 | percussive_rms | 150 | 0.638 [0.610, 0.665] | 0.631 [0.604, 0.657] |
| non_test | 0 | treble_flux | 150 | 0.134 [0.116, 0.153] | 0.256 [0.232, 0.281] |

The pool contains 150 eligible non-test pieces plus the 19 test songs; it is not all 207 release recordings.
Non-test duplicate recordings are represented once using the existing frozen music groups.
Test song 130 is included because this analysis uses no motion/audio alignment.
Primary correlations quantify temporal feature overlap, not motion coupling or perceived musicality.
Different timescales are reported in full; the primary scale was chosen before extraction.
Bootstrap intervals describe between-piece uncertainty; frames/windows are not independent observations.
A high correlation would support shared variation, not replacement of all information in a descriptor.
Per-piece and per-window coefficients, quality exclusions, extraction parameters, and hashes are in the JSON.

![Primary within-song correlations](rms_proxy_finedance.png)
