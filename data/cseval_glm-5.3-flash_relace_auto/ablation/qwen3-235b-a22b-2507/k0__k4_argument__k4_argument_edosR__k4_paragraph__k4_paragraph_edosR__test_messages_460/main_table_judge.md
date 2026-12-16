# Qwen3-235B-A22B-2507: baseline, nostro sistema e ablation, giudice GLM-5.3 Flash (Auto-CSEval)

## EDOS (460 messaggi test)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.25 ± 0.67 * | 3.75 ± 0.43 * | 2.85 ± 0.36 * | 34.7 | – |
|  | RAG (`k4_paragraph`) | 4.37 ± 0.72 * | 3.86 ± 0.36 * | 2.87 ± 0.34 * | 44.6 | 893.9 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | <u>4.50 ± 0.62</u> | **3.95 ± 0.26** | **2.93 ± 0.25** | 44.2 | 316.2 |
| Ablations | Ours − EDOS (`k4_argument`) | <u>4.50 ± 0.63</u> | <u>3.93 ± 0.29</u> | 2.90 ± 0.31 | 44.8 | 355.0 |
|  | Ours − card (`k4_paragraph_edosR`) | **4.51 ± 0.64** | <u>3.93 ± 0.27</u> | <u>2.91 ± 0.29</u> | 43.6 | 837.9 |

## MTCo (460 messaggi test)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.92 ± 0.29 * | 3.97 ± 0.25 * | <u>2.99 ± 0.09</u> | 37.8 | – |
|  | RAG (`k4_paragraph`) | 4.94 ± 0.28 | 4.05 ± 0.26 | <u>2.99 ± 0.10</u> | 48.0 | 829.7 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | 4.96 ± 0.22 | **4.09 ± 0.30** | **3.00 ± 0.07** | 47.3 | 344.6 |
| Ablations | Ours − EDOS (`k4_argument`) | **4.98 ± 0.16** | <u>4.07 ± 0.27</u> | **3.00 ± 0.05** | 46.9 | 349.3 |
|  | Ours − card (`k4_paragraph_edosR`) | <u>4.97 ± 0.22</u> | <u>4.07 ± 0.27</u> | **3.00 ± 0.07** | 46.5 | 831.4 |

Note: media ± SD sui counterspeech (un sistema per riga, k fisso). * = diverso dal nostro sistema (Wilcoxon signed-rank appaiato sui messaggi, p < 0.05 dopo Holm su righe × aspetti del dataset). Token: tiktoken o200k_base. Grassetto = migliore per colonna, sottolineato = secondo migliore.
