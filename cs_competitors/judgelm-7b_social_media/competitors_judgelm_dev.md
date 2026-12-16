# JudgeLM-7B (social_media): Ours contro i competitor (HS WOMEN del nostro dev MTCo)

## vs Wilk et al. (2025), 45 HS

| Sistema | Vince Ours | Pari | Vince competitor | Punteggio (Ours / comp.) |
|---|---|---|---|---|
| Ours (Qwen3-235B) | 2 (4.4%) | 8 (17.8%) | **35 (77.8%)** * | 7.90 / 8.59 |
| Ours (Gemma-4-26B) | 2 (4.4%) | 2 (4.4%) | **41 (91.1%)** * | 7.53 / 8.54 |
| Ours (Qwen3.5-9B) | 2 (4.4%) | 16 (35.6%) | **27 (60.0%)** * | 8.04 / 8.49 |

## vs Bonaldi et al. (2025), human, 26 HS

| Sistema | Vince Ours | Pari | Vince competitor | Punteggio (Ours / comp.) |
|---|---|---|---|---|
| Ours (Qwen3-235B) | **26 (100.0%)** * | 0 (0.0%) | 0 (0.0%) | 8.38 / 6.34 |
| Ours (Gemma-4-26B) | **23 (88.5%)** * | 3 (11.5%) | 0 (0.0%) | 8.12 / 6.41 |
| Ours (Qwen3.5-9B) | **25 (96.2%)** * | 1 (3.8%) | 0 (0.0%) | 8.37 / 6.17 |

## vs Russo (2025), run 2, 6 HS

| Sistema | Vince Ours | Pari | Vince competitor | Punteggio (Ours / comp.) |
|---|---|---|---|---|
| Ours (Qwen3-235B) | **5 (83.3%)** | 1 (16.7%) | 0 (0.0%) | 8.25 / 6.25 |
| Ours (Gemma-4-26B) | **5 (83.3%)** | 1 (16.7%) | 0 (0.0%) | 8.08 / 6.50 |
| Ours (Qwen3.5-9B) | **6 (100.0%)** | 0 (0.0%) | 0 (0.0%) | 8.17 / 6.08 |

Note: confronto pairwise di JudgeLM-7B (criteri social_media) sugli HS in comune con il nostro dev; entrambi gli ordini, combinati (vittoria 1, pari 0.5, sconfitta 0), media sui counterspeech del competitor per HS. Grassetto = più vittorie; * = test dei segni su vittorie e sconfitte, p < 0.05 dopo Holm sulle righe del blocco. Punteggio: media del voto JudgeLM (1-10) di Ours e del competitor.