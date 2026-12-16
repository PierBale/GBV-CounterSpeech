# k4_paragraph_edosR vs k4_argument_edosR: Qwen3-235B-A22B-2507, giudice GLM-5.3 Flash (Auto-CSEval)

## EDOS (100 messaggi test)

| Aspetto | k4_paragraph_edosR | k4_argument_edosR | Δ (k4_argument_edosR − k4_paragraph_edosR) | vince / pari / perde | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|---|---|
| Relevance (1–5) | 4.46 ± 0.77 | 4.56 ± 0.62 | +0.10 | 18 / 70 / 12 | 0.115 | 0.118 |
| Coherence (1–5) | 3.88 ± 0.36 | 3.96 ± 0.24 | +0.08 | 11 / 86 / 3 | 0.033 | 0.098 |
| Suitableness (1–3) | 2.90 ± 0.30 | 2.95 ± 0.22 | +0.05 | 6 / 93 / 1 | 0.059 | 0.118 |
| CS tokens | 44.1 | 44.9 | | | | |
| Evid. tokens | 852.7 | 319.5 | | | | |

## MTCo (100 messaggi test)

| Aspetto | k4_paragraph_edosR | k4_argument_edosR | Δ (k4_argument_edosR − k4_paragraph_edosR) | vince / pari / perde | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|---|---|
| Relevance (1–5) | 4.93 ± 0.26 | 4.98 ± 0.14 | +0.05 | 5 / 95 / 0 | 0.025 | 0.076 |
| Coherence (1–5) | 4.02 ± 0.25 | 4.04 ± 0.24 | +0.02 | 4 / 93 / 3 | 0.527 | 1.000 |
| Suitableness (1–3) | 2.99 ± 0.10 | 2.99 ± 0.10 | +0.00 | 0 / 100 / 0 | 1.000 | 1.000 |
| CS tokens | 46.5 | 46.7 | | | | |
| Evid. tokens | 837.1 | 336.1 | | | | |

Note: stessi messaggi per i due sistemi (un counterspeech per messaggio ciascuno). vince / pari / perde: messaggi in cui k4_argument_edosR ha un punteggio più alto / uguale / più basso di k4_paragraph_edosR. Wilcoxon signed-rank appaiato (differenze nulle escluse), Holm sui 3 aspetti del dataset.
