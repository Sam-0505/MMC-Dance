# Real dance across three datasets

| Dataset | Original | Mismatched | Δ | 95% CI | p | Advantage detected? |
|---|---:|---:|---:|---:|---:|:---:|
| **Beat-Phase Locking (BPL)** | | | | | | |
| FineDance | 0.459 | 0.420 | +0.039 | [+0.013, +0.065] | 0.0063 | Yes |
| Motorica | 0.420 | 0.384 | +0.037 | [+0.018, +0.055] | 0.0002 | Yes |
| AIST++ | 0.759 | 0.751 | +0.009 | [+0.003, +0.015] | 0.0024 | Yes |
| **Intensity–Motion Coupling (IMC)** | | | | | | |
| FineDance | 0.219 | 0.092 | +0.127 | [+0.013, +0.229] | 0.0192 | Yes |
| Motorica | 0.180 | 0.011 | +0.169 | [+0.125, +0.214] | 0.0001 | Yes |
| AIST++ | 0.027 | 0.072 | -0.045 | [-0.114, +0.024] | 0.8926 | No |

Original = own music; Mismatched = mean over three tempo-matched other pieces; Δ = Original − Mismatched. p is the unadjusted one-sided sign-flip permutation value (10,000 permutations). Yes: p < 0.05; No: p ≥ 0.05, insufficient evidence of an advantage. BPL uses mean-tempo-rescaled mismatched grids. Units: 19 FineDance songs, 52 Motorica pieces, 70 AIST++ evaluation groups (60 basic and 10 advanced). BPL trims four seconds at each end except AIST++ basic dances, which use one second. AIST++ groups are defined by music piece and choreography subset.

# Real Dance vs. MACE-Dance on FineDance

| Motion source | Original | Mismatched | Δ | 95% CI | p | Advantage detected? |
|---|---:|---:|---:|---:|---:|:---:|
| **Beat-Phase Locking (BPL)** | | | | | | |
| Real Dance | 0.459 | 0.420 | +0.039 | [+0.013, +0.065] | 0.0063 | Yes |
| MACE-Dance | 0.304 | 0.305 | -0.001 | [-0.006, +0.004] | 0.6426 | No |
| **Intensity–Motion Coupling (IMC)** | | | | | | |
| Real Dance | 0.219 | 0.092 | +0.127 | [+0.013, +0.229] | 0.0192 | Yes |
| MACE-Dance | 0.055 | 0.057 | -0.001 | [-0.040, +0.037] | 0.5278 | No |

Original = own music; Mismatched = mean over three tempo-matched other pieces; Δ = Original − Mismatched. p is the unadjusted one-sided sign-flip permutation value (10,000 permutations). Yes: p < 0.05; No: p ≥ 0.05, insufficient evidence of an advantage. BPL uses mean-tempo-rescaled mismatched grids. FineDance only: 19 songs, Real Dance first, MACE-Dance second; ten generated samples per clip. BPL trims four seconds at each end.
