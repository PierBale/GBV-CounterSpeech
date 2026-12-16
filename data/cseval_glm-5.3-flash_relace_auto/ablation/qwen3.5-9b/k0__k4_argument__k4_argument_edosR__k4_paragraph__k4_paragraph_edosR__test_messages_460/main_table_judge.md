# Qwen3.5-9B: baseline, nostro sistema e ablation, giudice GLM-5.3 Flash (Auto-CSEval)

## EDOS (460 messaggi test)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.24 ± 0.77 * | 3.77 ± 0.49 * | **2.75 ± 0.46** | 41.3 | – |
|  | RAG (`k4_paragraph`) | 4.11 ± 0.94 * | 3.71 ± 0.58 * | 2.47 ± 0.61 * | 65.5 | 893.9 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | **4.49 ± 0.77** | **3.88 ± 0.42** | **2.75 ± 0.48** | 61.8 | 316.2 |
| Ablations | Ours − EDOS (`k4_argument`) | 4.34 ± 0.81 * | 3.82 ± 0.47 * | <u>2.63 ± 0.54</u> * | 62.8 | 355.0 |
|  | Ours − card (`k4_paragraph_edosR`) | <u>4.40 ± 0.81</u> * | <u>3.83 ± 0.44</u> * | 2.55 ± 0.53 * | 62.8 | 837.9 |

## MTCo (460 messaggi test)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | **4.93 ± 0.26** | <u>4.02 ± 0.20</u> | **2.98 ± 0.14** | 43.5 | – |
|  | RAG (`k4_paragraph`) | 4.84 ± 0.47 * | 3.95 ± 0.34 * | 2.89 ± 0.31 * | 64.5 | 829.7 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | **4.93 ± 0.29** | **4.06 ± 0.35** | <u>2.97 ± 0.17</u> | 61.6 | 344.6 |
| Ablations | Ours − EDOS (`k4_argument`) | <u>4.90 ± 0.35</u> | 3.99 ± 0.31 * | 2.95 ± 0.24 | 61.5 | 349.3 |
|  | Ours − card (`k4_paragraph_edosR`) | 4.83 ± 0.45 * | 3.91 ± 0.35 * | 2.86 ± 0.35 * | 62.4 | 831.4 |

Note: media ± SD sui counterspeech (un sistema per riga, k fisso). * = diverso dal nostro sistema (Wilcoxon signed-rank appaiato sui messaggi, p < 0.05 dopo Holm su righe × aspetti del dataset). Token: tiktoken o200k_base. Grassetto = migliore per colonna, sottolineato = secondo migliore.
