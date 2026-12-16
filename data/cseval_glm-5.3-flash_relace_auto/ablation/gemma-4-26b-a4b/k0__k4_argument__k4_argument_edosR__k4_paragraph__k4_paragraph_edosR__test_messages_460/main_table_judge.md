# Gemma 4 26B-A4B: baseline, nostro sistema e ablation, giudice GLM-5.3 Flash (Auto-CSEval)

## EDOS (460 messaggi test)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.24 ± 0.65 * | <u>3.80 ± 0.42</u> | **2.85 ± 0.36** * | 34.7 | – |
|  | RAG (`k4_paragraph`) | 4.18 ± 0.82 * | 3.66 ± 0.51 * | 2.60 ± 0.52 * | 45.3 | 893.9 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | **4.41 ± 0.69** | **3.84 ± 0.41** | <u>2.75 ± 0.45</u> | 43.4 | 316.2 |
| Ablations | Ours − EDOS (`k4_argument`) | 4.35 ± 0.72 | 3.79 ± 0.43 | 2.72 ± 0.47 | 44.0 | 355.0 |
|  | Ours − card (`k4_paragraph_edosR`) | <u>4.36 ± 0.73</u> | 3.77 ± 0.45 * | 2.70 ± 0.48 | 44.9 | 837.9 |

## MTCo (460 messaggi test)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.85 ± 0.38 | 3.93 ± 0.25 | **2.98 ± 0.12** | 35.7 | – |
|  | RAG (`k4_paragraph`) | 4.84 ± 0.41 | 3.93 ± 0.27 | 2.95 ± 0.22 | 45.6 | 829.7 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | **4.90 ± 0.33** | **3.96 ± 0.21** | <u>2.97 ± 0.17</u> | 44.6 | 344.6 |
| Ablations | Ours − EDOS (`k4_argument`) | <u>4.87 ± 0.38</u> | <u>3.94 ± 0.26</u> | 2.96 ± 0.19 | 44.3 | 349.3 |
|  | Ours − card (`k4_paragraph_edosR`) | <u>4.87 ± 0.36</u> | <u>3.94 ± 0.26</u> | <u>2.97 ± 0.17</u> | 45.4 | 831.4 |

Note: media ± SD sui counterspeech (un sistema per riga, k fisso). * = diverso dal nostro sistema (Wilcoxon signed-rank appaiato sui messaggi, p < 0.05 dopo Holm su righe × aspetti del dataset). Token: tiktoken o200k_base. Grassetto = migliore per colonna, sottolineato = secondo migliore.
