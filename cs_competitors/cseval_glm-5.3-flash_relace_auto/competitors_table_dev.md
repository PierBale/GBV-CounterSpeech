# CSEval: competitor contro i nostri sistemi (HS WOMEN del nostro dev MTCo)

## Wilk et al. (2025) (45 HS, 48 counterspeech)

| Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | Parole CS |
|---|---|---|---|---|
| Wilk et al. (2025) | **4.98 ± 0.15** | **4.58 ± 0.50** | **2.98 ± 0.15** | 118.4 |
| Ours (Qwen3-235B) | 4.96 ± 0.21 | 4.04 ± 0.30 * | **2.98 ± 0.15** | 39.1 |
| Ours (Gemma-4-26B) | 4.87 ± 0.34 | 3.98 ± 0.26 * | **2.98 ± 0.15** | 38.9 |
| Ours (Qwen3.5-9B) | 4.96 ± 0.21 | 4.11 ± 0.32 * | **2.98 ± 0.15** | 54.9 |

## Bonaldi et al. (2025), human (26 HS, 30 counterspeech)

| Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | Parole CS |
|---|---|---|---|---|
| Bonaldi et al. (2025), human | 4.31 ± 0.66 | 3.10 ± 0.72 | 2.42 ± 0.52 | 28.5 |
| Ours (Qwen3-235B) | **5.00 ± 0.00** * | **4.00 ± 0.00** * | **3.00 ± 0.00** * | 37.6 |
| Ours (Gemma-4-26B) | 4.92 ± 0.27 * | 3.96 ± 0.20 * | **3.00 ± 0.00** * | 39.0 |
| Ours (Qwen3.5-9B) | 4.96 ± 0.20 * | **4.00 ± 0.00** * | 2.96 ± 0.20 * | 52.1 |

## Russo (2025), run 2 (6 HS, 6 counterspeech)

| Sistema | Relevance (1–5) | Coherence (1–5) | Suitableness (1–3) | Parole CS |
|---|---|---|---|---|
| Russo (2025), run 2 | 4.00 ± 0.89 | 2.67 ± 0.52 | 2.00 ± 0.63 | 32.8 |
| Ours (Qwen3-235B) | **5.00 ± 0.00** | **4.00 ± 0.00** | **3.00 ± 0.00** | 36.5 |
| Ours (Gemma-4-26B) | **5.00 ± 0.00** | **4.00 ± 0.00** | **3.00 ± 0.00** | 39.7 |
| Ours (Qwen3.5-9B) | **5.00 ± 0.00** | **4.00 ± 0.00** | **3.00 ± 0.00** | 48.8 |

Note: media ± SD sugli HS in comune con il nostro dev (competitor: media dei suoi counterspeech per HS); * = diverso dal competitor (Wilcoxon appaiato, Holm su righe × aspetti del blocco); grassetto = migliore del blocco; Parole CS = lunghezza media del counterspeech in parole. Giudice GLM-5.3 Flash (Auto-CSEval).