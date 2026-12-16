# CSEval: competitor contro i nostri sistemi (HS WOMEN del nostro test MTCo)

## Wilk et al. (2025) (187 HS, 194 counterspeech)

| Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | Parole CS |
|---|---|---|---|---|
| Wilk et al. (2025) | **4.98 ± 0.15** | **4.55 ± 0.50** | 2.95 ± 0.21 | 120.2 |
| Ours (Qwen3-235B) | 4.96 ± 0.24 | 4.07 ± 0.28 * | **2.99 ± 0.07** * | 39.5 |
| Ours (Gemma-4-26B) | 4.86 ± 0.38 * | 3.96 ± 0.23 * | 2.97 ± 0.16 | 39.4 |
| Ours (Qwen3.5-9B) | 4.91 ± 0.32 * | 4.05 ± 0.36 * | 2.97 ± 0.16 | 53.5 |

## Bonaldi et al. (2025), human (123 HS, 139 counterspeech)

| Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | Parole CS |
|---|---|---|---|---|
| Bonaldi et al. (2025), human | 4.36 ± 0.69 | 3.04 ± 0.63 | 2.36 ± 0.53 | 33.7 |
| Ours (Qwen3-235B) | **4.95 ± 0.22** * | **4.07 ± 0.31** * | **2.99 ± 0.09** * | 38.3 |
| Ours (Gemma-4-26B) | 4.91 ± 0.31 * | 3.99 ± 0.16 * | 2.98 ± 0.15 * | 39.4 |
| Ours (Qwen3.5-9B) | 4.90 ± 0.32 * | 4.04 ± 0.32 * | 2.95 ± 0.22 * | 53.0 |

## Russo (2025), run 2 (22 HS, 22 counterspeech)

| Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | Parole CS |
|---|---|---|---|---|
| Russo (2025), run 2 | 3.55 ± 1.06 | 2.27 ± 0.63 | 1.86 ± 0.64 | 36.4 |
| Ours (Qwen3-235B) | **4.91 ± 0.29** * | **4.05 ± 0.38** * | **3.00 ± 0.00** * | 38.5 |
| Ours (Gemma-4-26B) | 4.82 ± 0.50 * | 3.91 ± 0.29 * | 2.91 ± 0.29 * | 38.9 |
| Ours (Qwen3.5-9B) | 4.82 ± 0.50 * | 4.00 ± 0.44 * | 2.91 ± 0.29 * | 50.6 |

Note: media ± SD sugli HS in comune con il nostro test (competitor: media dei suoi counterspeech per HS); * = diverso dal competitor (Wilcoxon appaiato, Holm su righe × aspetti del blocco); grassetto = migliore del blocco; Parole CS = lunghezza media del counterspeech in parole. Giudice GLM-5.3 Flash (Auto-CSEval).