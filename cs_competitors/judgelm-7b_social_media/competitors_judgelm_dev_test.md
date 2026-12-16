# JudgeLM-7B (social_media): Ours contro i competitor (HS WOMEN del nostro dev + test MTCo)

## vs Wilk et al. (2025), 232 HS

| Sistema | Vince Ours | Pari | Vince competitor | Punteggio (Ours / comp.) |
|---|---|---|---|---|
| Ours (Qwen3-235B) | 3 (1.3%) | 30 (12.9%) | **199 (85.8%)** * | 7.84 / 8.68 |
| Ours (Gemma-4-26B) | 2 (0.9%) | 19 (8.2%) | **211 (90.9%)** * | 7.54 / 8.61 |
| Ours (Qwen3.5-9B) | 8 (3.4%) | 54 (23.3%) | **170 (73.3%)** * | 7.88 / 8.56 |

## vs Bonaldi et al. (2025), human, 149 HS

| Sistema | Vince Ours | Pari | Vince competitor | Punteggio (Ours / comp.) |
|---|---|---|---|---|
| Ours (Qwen3-235B) | **147 (98.7%)** * | 2 (1.3%) | 0 (0.0%) | 8.29 / 6.42 |
| Ours (Gemma-4-26B) | **136 (91.3%)** * | 13 (8.7%) | 0 (0.0%) | 8.12 / 6.50 |
| Ours (Qwen3.5-9B) | **146 (98.0%)** * | 3 (2.0%) | 0 (0.0%) | 8.27 / 6.23 |

## vs Russo (2025), run 2, 28 HS

| Sistema | Vince Ours | Pari | Vince competitor | Punteggio (Ours / comp.) |
|---|---|---|---|---|
| Ours (Qwen3-235B) | **27 (96.4%)** * | 1 (3.6%) | 0 (0.0%) | 8.09 / 5.86 |
| Ours (Gemma-4-26B) | **27 (96.4%)** * | 1 (3.6%) | 0 (0.0%) | 8.05 / 6.07 |
| Ours (Qwen3.5-9B) | **28 (100.0%)** * | 0 (0.0%) | 0 (0.0%) | 8.14 / 5.84 |

Note: confronto pairwise di JudgeLM-7B (criteri social_media) sugli HS in comune con il nostro dev + test; entrambi gli ordini, combinati (vittoria 1, pari 0.5, sconfitta 0), media sui counterspeech del competitor per HS. Grassetto = più vittorie; * = test dei segni su vittorie e sconfitte, p < 0.05 dopo Holm sulle righe del blocco. Punteggio: media del voto JudgeLM (1-10) di Ours e del competitor.