# Qwen3.5-9B: baseline, nostro sistema e ablation, giudice GLM-5.3 Flash (Auto-CSEval)

## EDOS (100 messaggi dev)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.32 ± 0.80 | 3.75 ± 0.48 | **2.75 ± 0.50** | 42.4 | – |
|  | RAG (`k4_paragraph`) | 4.20 ± 0.86 * | 3.69 ± 0.61 | 2.40 ± 0.59 * | 65.4 | 891.6 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | **4.49 ± 0.75** | **3.85 ± 0.39** | <u>2.70 ± 0.50</u> | 61.7 | 319.5 |
| Ablations | Ours − EDOS (`k4_argument`) | <u>4.41 ± 0.78</u> | <u>3.78 ± 0.46</u> | 2.58 ± 0.54 | 63.0 | 356.8 |
|  | Ours − card (`k4_paragraph_edosR`) | 4.37 ± 0.86 | 3.76 ± 0.51 | 2.52 ± 0.54 | 63.5 | 852.7 |

## MTCo (100 messaggi dev)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.93 ± 0.26 | <u>4.01 ± 0.33</u> | **2.99 ± 0.10** | 42.6 | – |
|  | RAG (`k4_paragraph`) | 4.81 ± 0.46 * | 3.96 ± 0.35 * | 2.89 ± 0.31 | 64.6 | 790.1 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | **4.95 ± 0.22** | **4.08 ± 0.34** | <u>2.98 ± 0.14</u> | 62.8 | 336.1 |
| Ablations | Ours − EDOS (`k4_argument`) | <u>4.94 ± 0.24</u> | 3.99 ± 0.39 | 2.97 ± 0.17 | 60.9 | 355.2 |
|  | Ours − card (`k4_paragraph_edosR`) | 4.88 ± 0.38 | 3.94 ± 0.34 | 2.88 ± 0.33 * | 61.2 | 837.1 |

Note: media ± SD sui counterspeech (un sistema per riga, k fisso). * = diverso dal nostro sistema (Wilcoxon signed-rank appaiato sui messaggi, p < 0.05 dopo Holm su righe × aspetti del dataset). Token: tiktoken o200k_base. Grassetto = migliore per colonna, sottolineato = secondo migliore.
