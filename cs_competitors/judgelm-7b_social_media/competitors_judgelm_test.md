# JudgeLM-7B (social_media): Ours contro i competitor (HS WOMEN del nostro test MTCo)

## vs Wilk et al. (2025), 187 HS

| Sistema | Vince Ours | Pari | Vince competitor | Punteggio (Ours / comp.) |
|---|---|---|---|---|
| Ours (Qwen3-235B) | 1 (0.5%) | 22 (11.8%) | **164 (87.7%)** * | 7.82 / 8.70 |
| Ours (Gemma-4-26B) | 0 (0.0%) | 17 (9.1%) | **170 (90.9%)** * | 7.55 / 8.63 |
| Ours (Qwen3.5-9B) | 6 (3.2%) | 38 (20.3%) | **143 (76.5%)** * | 7.84 / 8.58 |

## vs Bonaldi et al. (2025), human, 123 HS

| Sistema | Vince Ours | Pari | Vince competitor | Punteggio (Ours / comp.) |
|---|---|---|---|---|
| Ours (Qwen3-235B) | **121 (98.4%)** * | 2 (1.6%) | 0 (0.0%) | 8.28 / 6.43 |
| Ours (Gemma-4-26B) | **113 (91.9%)** * | 10 (8.1%) | 0 (0.0%) | 8.12 / 6.52 |
| Ours (Qwen3.5-9B) | **121 (98.4%)** * | 2 (1.6%) | 0 (0.0%) | 8.25 / 6.24 |

## vs Russo (2025), run 2, 22 HS

| Sistema | Vince Ours | Pari | Vince competitor | Punteggio (Ours / comp.) |
|---|---|---|---|---|
| Ours (Qwen3-235B) | **22 (100.0%)** * | 0 (0.0%) | 0 (0.0%) | 8.05 / 5.75 |
| Ours (Gemma-4-26B) | **22 (100.0%)** * | 0 (0.0%) | 0 (0.0%) | 8.05 / 5.95 |
| Ours (Qwen3.5-9B) | **22 (100.0%)** * | 0 (0.0%) | 0 (0.0%) | 8.14 / 5.77 |

Note: confronto pairwise di JudgeLM-7B (criteri social_media) sugli HS in comune con il nostro test; entrambi gli ordini, combinati (vittoria 1, pari 0.5, sconfitta 0), media sui counterspeech del competitor per HS. Grassetto = più vittorie; * = test dei segni su vittorie e sconfitte, p < 0.05 dopo Holm sulle righe del blocco. Punteggio: media del voto JudgeLM (1-10) di Ours e del competitor.