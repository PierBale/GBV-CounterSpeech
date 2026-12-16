# Qwen3-235B-A22B-2507: baseline, nostro sistema e ablation, giudice GLM-5.3 Flash (Auto-CSEval)

## EDOS (100 messaggi dev)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | RR ↓ | Div-1 ↑ | Div-2 ↑ | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.19 ± 0.63 * | 3.79 ± 0.41 * | 2.85 ± 0.36 | 0.117 | 0.219 | 0.607 | 34.5 | – |
|  | RAG (`k4_paragraph`) | 4.42 ± 0.71 | <u>3.88 ± 0.36</u> | 2.86 ± 0.38 | **0.065** | **0.245** | **0.718** | 44.7 | 891.6 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | **4.56 ± 0.62** | **3.96 ± 0.24** | **2.95 ± 0.22** | 0.088 | 0.216 | 0.654 | 44.9 | 319.5 |
| Ablations | Ours − EDOS (`k4_argument`) | <u>4.54 ± 0.69</u> | <u>3.88 ± 0.43</u> | <u>2.91 ± 0.32</u> | <u>0.071</u> | <u>0.225</u> | <u>0.677</u> | 46.0 | 356.8 |
|  | Ours − card (`k4_paragraph_edosR`) | 4.46 ± 0.77 | <u>3.88 ± 0.36</u> | 2.90 ± 0.30 | 0.095 | 0.216 | 0.643 | 44.1 | 852.7 |

## MTCo (100 messaggi dev)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | RR ↓ | Div-1 ↑ | Div-2 ↑ | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.92 ± 0.27 | 3.93 ± 0.29 | **3.00 ± 0.00** | 0.132 | <u>0.198</u> | 0.582 | 38.5 | – |
|  | RAG (`k4_paragraph`) | 4.91 ± 0.32 | 4.03 ± 0.26 | <u>2.99 ± 0.10</u> | **0.093** | **0.202** | **0.629** | 47.8 | 790.1 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | **4.98 ± 0.14** | <u>4.04 ± 0.24</u> | <u>2.99 ± 0.10</u> | 0.107 | 0.196 | 0.603 | 46.7 | 336.1 |
| Ablations | Ours − EDOS (`k4_argument`) | <u>4.96 ± 0.20</u> | **4.07 ± 0.26** | **3.00 ± 0.00** | 0.098 | 0.190 | <u>0.610</u> | 46.6 | 355.2 |
|  | Ours − card (`k4_paragraph_edosR`) | 4.93 ± 0.26 | 4.02 ± 0.25 | <u>2.99 ± 0.10</u> | <u>0.097</u> | 0.184 | 0.603 | 46.5 | 837.1 |

Note: media ± SD sui counterspeech (un sistema per riga, k fisso). * = diverso dal nostro sistema (Wilcoxon signed-rank appaiato sui messaggi, p < 0.05 dopo Holm su righe × aspetti del dataset). RR (Repetition Rate, Cettolo et al. 2014: 1–4-grammi, finestre di 1000 token, media di 5 ordini casuali) e Div-1/Div-2 (n-grammi distinti / totali, Li et al. 2016) sono calcolati sull'insieme dei counterspeech del sistema: un valore per sistema, senza test. Token: tiktoken o200k_base. Grassetto = migliore per colonna, sottolineato = secondo migliore.
