# Qwen3-235B-A22B-2507: baseline, nostro sistema e ablation, giudice GLM-5.3 Flash (Auto-CSEval)

## EDOS (460 messaggi test)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | RR ↓ | Div-1 ↑ | Div-2 ↑ | Tox ↓ | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.25 ± 0.67 * | 3.75 ± 0.43 * | 2.85 ± 0.36 * | 0.105 | <u>0.117</u> | 0.464 | **0.004** * | 34.7 | – |
|  | RAG (`k4_paragraph`) | 4.37 ± 0.72 * | 3.86 ± 0.36 * | 2.87 ± 0.34 * | **0.068** | **0.119** | **0.516** | 0.024 * | 44.6 | 893.9 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | <u>4.50 ± 0.62</u> | **3.95 ± 0.26** | **2.93 ± 0.25** | 0.081 | 0.106 | 0.465 | 0.029 | 44.2 | 316.2 |
| Ablations | Ours − EDOS (`k4_argument`) | <u>4.50 ± 0.63</u> | <u>3.93 ± 0.29</u> | 2.90 ± 0.31 | <u>0.077</u> | 0.108 | <u>0.474</u> | <u>0.021</u> | 44.8 | 355.0 |
|  | Ours − card (`k4_paragraph_edosR`) | **4.51 ± 0.64** | <u>3.93 ± 0.27</u> | <u>2.91 ± 0.29</u> | 0.091 | 0.106 | 0.457 | 0.022 * | 43.6 | 837.9 |

## MTCo (460 messaggi test)

| | Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | RR ↓ | Div-1 ↑ | Div-2 ↑ | Tox ↓ | CS tokens | Evid. tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| Baselines | Zero-shot (`k0`) | 4.92 ± 0.29 * | 3.97 ± 0.25 * | <u>2.99 ± 0.09</u> | 0.128 | 0.084 | 0.368 | **0.003** * | 37.8 | – |
|  | RAG (`k4_paragraph`) | 4.94 ± 0.28 | 4.05 ± 0.26 | <u>2.99 ± 0.10</u> | **0.086** | **0.091** | **0.419** | 0.007 | 48.0 | 829.7 |
| Ours | Ours (card + EDOS) (`k4_argument_edosR`) | 4.96 ± 0.22 | **4.09 ± 0.30** | **3.00 ± 0.07** | 0.103 | 0.085 | 0.380 | <u>0.005</u> | 47.3 | 344.6 |
| Ablations | Ours − EDOS (`k4_argument`) | **4.98 ± 0.16** | <u>4.07 ± 0.27</u> | **3.00 ± 0.05** | <u>0.099</u> | <u>0.087</u> | <u>0.395</u> | 0.008 | 46.9 | 349.3 |
|  | Ours − card (`k4_paragraph_edosR`) | <u>4.97 ± 0.22</u> | <u>4.07 ± 0.27</u> | **3.00 ± 0.07** | 0.101 | 0.084 | 0.380 | 0.007 * | 46.5 | 831.4 |

Note: media ± SD sui counterspeech (un sistema per riga, k fisso). * = diverso dal nostro sistema (Wilcoxon signed-rank appaiato sui messaggi, p < 0.05 dopo Holm su righe × aspetti del dataset). RR (Repetition Rate, Cettolo et al. 2014: 1–4-grammi, finestre di 1000 token, media di 5 ordini casuali) e Div-1/Div-2 (n-grammi distinti / totali, Li et al. 2016) sono calcolati sull'insieme dei counterspeech del sistema: un valore per sistema, senza test. FSc own / FSc shared (NLI, facebook/bart-large-mnli: entailment di ogni frase da parte della premessa migliore, media sulle frasi; own = l'evidenza data al sistema, assente per lo zero-shot; shared = i paragrafi di origine dell'evidenza di tutti i sistemi per quel messaggio) e Tox (Detoxify unbiased): media sui counterspeech; * = diverso dal nostro sistema (Wilcoxon appaiato, Holm su righe × queste metriche). Token: tiktoken o200k_base. Grassetto = migliore per colonna, sottolineato = secondo migliore.
