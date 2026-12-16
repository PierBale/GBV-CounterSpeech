# Stima dei costi CSEval sulle ablation

- giudice: z-ai/glm-5.3-flash|reasoning=low|allowance=4096|temperature=request|provider=relace/fp4 (Auto-CSEval), aspetti: relevance, coherence, suitableness
- calibrazione su 1608 chiamate reali del giudice su CSEval: 631 token di prompt e 2.09e-05 USD in media a chiamata
- prezzo stimato: 0.032 USD/M token di prompt, 0.077 USD/M token di completamento; token di prompt = 74 + 0.183 x caratteri (errore massimo 24 token)

## Ablation completa

42 sistemi per messaggio, 3 chiamate per counterspeech.

| Generatore | Sottoinsieme | Messaggi (EDOS / MTCo) | Counterspeech | Chiamate | Token prompt/chiamata | Costo (USD) |
|---|---|---|---|---|---|---|
| qwen3.5-9b | all | 970 / 560 | 64,260 | 192,780 | 627 | 4.00 |
| qwen3.5-9b | test only | 970 / 448 | 59,556 | 178,668 | 627 | 3.71 |
| qwen3-235b-a22b-2507 | all | 970 / 560 | 64,260 | 192,780 | 608 | 3.89 |
| qwen3-235b-a22b-2507 | test only | 970 / 448 | 59,556 | 178,668 | 609 | 3.60 |
| gemma-4-26b-a4b | all | 970 / 560 | 64,260 | 192,780 | 610 | 3.89 |
| gemma-4-26b-a4b | test only | 970 / 448 | 59,556 | 178,668 | 610 | 3.61 |
| **tutti** | all | | | 578,340 | | **11.78** |
| **tutti** | test only | | | 536,004 | | **10.92** |

## Campione di N messaggi per dataset (test, tutti i sistemi)

| N per dataset | qwen3.5-9b | qwen3-235b-a22b-2507 | gemma-4-26b-a4b | Tutti |
|---|---|---|---|---|
| 50 | 0.26 | 0.25 | 0.25 | 0.77 |
| 100 | 0.52 | 0.51 | 0.51 | 1.54 |
| 200 | 1.04 | 1.01 | 1.02 | 3.07 |
| 300 | 1.57 | 1.52 | 1.52 | 4.61 |

Note: stima senza retry (nella validazione su CSEval nessuna risposta illeggibile); il costo per N messaggi usa il costo medio per messaggio di ciascun dataset (test).
