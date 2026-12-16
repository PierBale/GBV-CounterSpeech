# Context relevance: valutazione umana (paragraph vs card)

- annotazioni: C:\Users\micha\OneDrive\Desktop\Università\Progetti\GBV-CounterSpeech\data\context_relevance\human_eval\annotations
- annotatori: A01 (26 coppie), A02 (24 coppie), A03 (24 coppie), A04 (26 coppie), A05 (26 coppie), A06 (23 coppie), A07 (24 coppie), A08 (26 coppie), A09 (26 coppie), A10 (26 coppie), A11 (26 coppie), A12 (26 coppie), A13 (24 coppie), A14 (17 coppie), A15 (26 coppie), A16 (24 coppie), A17 (24 coppie), A18 (26 coppie), A19 (50 coppie), A20 (24 coppie), A21 (26 coppie), A22 (24 coppie), A23 (24 coppie)
- coppie valutate: 100/100

## Agreement tra annotatori

| Sottoinsieme | Coppie valutate da ≥2 | Annotatori | α ordinale | Accordo esatto | ρ medio a coppie | τ-b medio a coppie | Coppie di annotatori |
|---|---|---|---|---|---|---|---|
| Totale | 100 | 23 | 0.295 | 0.441 | 0.306 | 0.278 | 61 |
| batch 1 | 26 | 6 | 0.311 | 0.456 | 0.345 | 0.315 | 15 |
| batch 2 | 26 | 7 | 0.301 | 0.446 | 0.323 | 0.292 | 21 |
| batch 3 | 24 | 5 | 0.361 | 0.492 | 0.373 | 0.342 | 10 |
| batch 4 | 24 | 6 | 0.156 | 0.378 | 0.2 | 0.18 | 15 |
| EDOS | 50 | 23 | 0.293 | 0.465 | 0.305 | 0.281 | 61 |
| MTCo | 50 | 23 | 0.252 | 0.418 | 0.246 | 0.224 | 61 |
| Paragraph | 50 | 23 | 0.284 | 0.452 | 0.282 | 0.259 | 61 |
| Argument (card) | 50 | 23 | 0.238 | 0.43 | 0.268 | 0.245 | 61 |

## Accordo di ogni annotatore con gli altri del batch (leave-one-out, tutti gli annotatori)

| Batch | Annotatore | Righe | α intervallo vs media degli altri | ρ vs media | τ-b vs media | Accordo esatto vs altri | Rating medio |
|---|---|---|---|---|---|---|---|
| 1 | A18 | 26 | 0.64 | 0.648 | 0.566 | 0.5 | 1.308 |
| 1 | A08 | 26 | 0.58 | 0.632 | 0.548 | 0.5 | 1.192 |
| 1 | A05 | 26 | 0.517 | 0.662 | 0.54 | 0.477 | 1.346 |
| 1 | A12 | 26 | 0.382 | 0.392 | 0.318 | 0.408 | 1.0 |
| 1 | A15 | 26 | 0.299 | 0.256 | 0.202 | 0.438 | 1.038 |
| 1 | A09 | 26 | 0.255 | 0.294 | 0.235 | 0.415 | 0.885 |
| 2 | A10 | 26 | 0.593 | 0.66 | 0.547 | 0.519 | 0.808 |
| 2 | A19 | 26 | 0.577 | 0.639 | 0.528 | 0.506 | 0.808 |
| 2 | A23 | 24 | 0.532 | 0.568 | 0.476 | 0.417 | 1.0 |
| 2 | A11 | 26 | 0.5 | 0.617 | 0.53 | 0.506 | 0.692 |
| 2 | A21 | 26 | 0.444 | 0.445 | 0.358 | 0.422 | 0.962 |
| 2 | A01 | 26 | 0.332 | 0.364 | 0.301 | 0.396 | 0.769 |
| 2 | A04 | 26 | -0.041 | 0.238 | 0.202 | 0.351 | 1.5 |
| 3 | A16 | 24 | 0.574 | 0.543 | 0.468 | 0.537 | 0.792 |
| 3 | A19 | 24 | 0.574 | 0.508 | 0.443 | 0.526 | 0.833 |
| 3 | A22 | 24 | 0.568 | 0.559 | 0.483 | 0.516 | 0.625 |
| 3 | A06 | 23 | 0.382 | 0.324 | 0.254 | 0.467 | 0.609 |
| 3 | A13 | 24 | 0.352 | 0.376 | 0.312 | 0.411 | 0.958 |
| 4 | A03 | 24 | 0.355 | 0.43 | 0.351 | 0.363 | 0.875 |
| 4 | A17 | 24 | 0.307 | 0.46 | 0.384 | 0.451 | 1.333 |
| 4 | A02 | 24 | 0.286 | 0.468 | 0.36 | 0.372 | 0.708 |
| 4 | A07 | 24 | 0.279 | 0.471 | 0.401 | 0.389 | 1.375 |
| 4 | A20 | 24 | 0.138 | 0.28 | 0.232 | 0.372 | 1.333 |
| 4 | A14 | 17 | -0.36 | 0.027 | 0.023 | 0.306 | 0.294 |

## Score medi umani (0–2, media degli annotatori per coppia)

| Dataset | Knowledge base | Coppie | Media ± SD | Rating 0 / 1 / 2 |
|---|---|---|---|---|
| EDOS | Paragraph | 25 | 0.65 ± 0.46 | 74 / 51 / 22 |
| EDOS | Argument (card) | 25 | 1.00 ± 0.49 | 46 / 55 / 46 |
| EDOS | *card − paragraph* | 25 unità | 0.355 | card meglio 17, paragraph meglio 6, Wilcoxon p = 0.009 |
| MTCo | Paragraph | 25 | 0.91 ± 0.52 | 55 / 48 / 46 |
| MTCo | Argument (card) | 25 | 1.31 ± 0.45 | 30 / 45 / 74 |
| MTCo | *card − paragraph* | 25 unità | 0.402 | card meglio 17, paragraph meglio 8, Wilcoxon p = 0.008 |
| Totale | Paragraph | 50 | 0.78 ± 0.50 | 129 / 99 / 68 |
| Totale | Argument (card) | 50 | 1.16 ± 0.49 | 76 / 100 / 120 |
| Totale | *card − paragraph* | 50 unità | 0.378 | card meglio 34, paragraph meglio 14, Wilcoxon p = <0.001 |

## Giudice (anthropic/claude-haiku-5.5) contro la media umana

| Versione | Batch | Coppie | α intervallo | Spearman ρ (p) | Kendall τ-b | Accordo esatto (arrotondato) | Media giudice paragraph / card |
|---|---|---|---|---|---|---|---|
| custom | all | 38 | 0.398 | 0.401 (0.0126) | 0.322 | 0.432 | 0.95 / 1.21 |
| custom | dev | 22 | 0.357 | 0.319 (0.148) | 0.248 | 0.393 | 1.00 / 1.27 |
| custom | test | 16 | 0.459 | 0.494 (0.052) | 0.423 | 0.5 | 0.88 / 1.12 |

Note: α di Krippendorff (libreria krippendorff) con rating mancanti ammessi; accordo esatto = media sulle coppie di annotatori che hanno valutato la stessa riga; Wilcoxon appaiato sulle unità (stesso messaggio e stesso rank); giudice = score × 2, batch dev/test come nella chiave.
