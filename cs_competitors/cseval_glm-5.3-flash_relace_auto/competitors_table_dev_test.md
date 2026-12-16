# CSEval: competitor contro i nostri sistemi (HS WOMEN del nostro dev + test MTCo)

## Wilk et al. (2025) (232 HS, 242 counterspeech)

| Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | Parole CS |
|---|---|---|---|---|
| Wilk et al. (2025) | **4.98 ± 0.15** | **4.55 ± 0.50** | 2.96 ± 0.20 | 119.9 |
| Ours (Qwen3-235B) | 4.96 ± 0.23 | 4.07 ± 0.29 * | **2.99 ± 0.09** | 39.4 |
| Ours (Gemma-4-26B) | 4.86 ± 0.37 * | 3.96 ± 0.23 * | 2.97 ± 0.16 | 39.3 |
| Ours (Qwen3.5-9B) | 4.92 ± 0.30 * | 4.06 ± 0.36 * | 2.97 ± 0.16 | 53.8 |

## Bonaldi et al. (2025), human (149 HS, 169 counterspeech)

| Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | Parole CS |
|---|---|---|---|---|
| Bonaldi et al. (2025), human | 4.35 ± 0.69 | 3.05 ± 0.65 | 2.37 ± 0.53 | 32.8 |
| Ours (Qwen3-235B) | **4.96 ± 0.20** * | **4.05 ± 0.28** * | **2.99 ± 0.08** * | 38.2 |
| Ours (Gemma-4-26B) | 4.91 ± 0.31 * | 3.99 ± 0.16 * | 2.98 ± 0.14 * | 39.3 |
| Ours (Qwen3.5-9B) | 4.91 ± 0.31 * | 4.03 ± 0.29 * | 2.95 ± 0.21 * | 52.9 |

## Russo (2025), run 2 (28 HS, 28 counterspeech)

| Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | Parole CS |
|---|---|---|---|---|
| Russo (2025), run 2 | 3.64 ± 1.03 | 2.36 ± 0.62 | 1.89 ± 0.63 | 35.6 |
| Ours (Qwen3-235B) | **4.93 ± 0.26** * | **4.04 ± 0.33** * | **3.00 ± 0.00** * | 38.1 |
| Ours (Gemma-4-26B) | 4.86 ± 0.45 * | 3.93 ± 0.26 * | 2.93 ± 0.26 * | 39.0 |
| Ours (Qwen3.5-9B) | 4.86 ± 0.45 * | 4.00 ± 0.38 * | 2.93 ± 0.26 * | 50.2 |

Note: media ± SD sugli HS in comune con il nostro dev + test (competitor: media dei suoi counterspeech per HS); * = diverso dal competitor (Wilcoxon appaiato, Holm su righe × aspetti del blocco); grassetto = migliore del blocco; Parole CS = lunghezza media del counterspeech in parole. Giudice GLM-5.3 Flash (Auto-CSEval).