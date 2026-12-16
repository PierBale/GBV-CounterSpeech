# k4_paragraph_edosR vs k4_argument_edosR: Qwen3-235B-A22B-2507, giudice GLM-5.3 Flash (Auto-CSEval)

## EDOS (870 messaggi test, esclusi i 100 messaggi dell'ablation)

| Aspetto | k4_paragraph_edosR | k4_argument_edosR | Δ (k4_argument_edosR − k4_paragraph_edosR) | vince / pari / perde | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|---|---|
| Relevance (1–5) | 4.51 ± 0.65 | 4.50 ± 0.62 | -0.02 | 117 / 615 / 138 | 0.401 | 0.802 |
| Coherence (1–5) | 3.92 ± 0.30 | 3.93 ± 0.28 | +0.01 | 53 / 772 / 45 | 0.419 | 0.802 |
| Suitableness (1–3) | 2.91 ± 0.29 | 2.92 ± 0.27 | +0.01 | 46 / 789 / 35 | 0.190 | 0.571 |
| CS tokens | 43.6 | 44.1 | | | | |
| Evid. tokens | 835.4 | 319.9 | | | | |

## MTCo (460 messaggi dev+test, esclusi i 100 messaggi dell'ablation)

| Aspetto | k4_paragraph_edosR | k4_argument_edosR | Δ (k4_argument_edosR − k4_paragraph_edosR) | vince / pari / perde | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|---|---|
| Relevance (1–5) | 4.97 ± 0.22 | 4.96 ± 0.22 | -0.01 | 8 / 440 / 12 | 0.532 | 1.000 |
| Coherence (1–5) | 4.07 ± 0.27 | 4.09 ± 0.30 | +0.02 | 32 / 404 / 24 | 0.285 | 0.855 |
| Suitableness (1–3) | 3.00 ± 0.07 | 3.00 ± 0.07 | +0.00 | 2 / 456 / 2 | 1.000 | 1.000 |
| CS tokens | 46.5 | 47.3 | | | | |
| Evid. tokens | 831.4 | 344.6 | | | | |

Note: stessi messaggi per i due sistemi (un counterspeech per messaggio ciascuno). vince / pari / perde: messaggi in cui k4_argument_edosR ha un punteggio più alto / uguale / più basso di k4_paragraph_edosR. Wilcoxon signed-rank appaiato (differenze nulle escluse), Holm sui 3 aspetti del dataset.
