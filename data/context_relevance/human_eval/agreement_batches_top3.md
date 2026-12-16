# Context relevance: valutazione umana (paragraph vs card), solo i 3 annotatori più concordi per batch

- annotazioni: C:\Users\micha\OneDrive\Desktop\Università\Progetti\GBV-CounterSpeech\data\context_relevance\human_eval\annotations
- annotatori: A02 (24 coppie), A03 (24 coppie), A05 (26 coppie), A08 (26 coppie), A10 (26 coppie), A16 (24 coppie), A17 (24 coppie), A18 (26 coppie), A19 (50 coppie), A22 (24 coppie), A23 (24 coppie)
- coppie valutate: 100/100

## Agreement tra annotatori

| Sottoinsieme | Coppie valutate da ≥2 | Annotatori | α ordinale | Accordo esatto | ρ medio a coppie | τ-b medio a coppie | Coppie di annotatori |
|---|---|---|---|---|---|---|---|
| Totale | 100 | 11 | 0.491 | 0.53 | 0.484 | 0.445 | 12 |
| batch 1 | 26 | 3 | 0.567 | 0.577 | 0.577 | 0.531 | 3 |
| batch 2 | 26 | 3 | 0.491 | 0.514 | 0.464 | 0.418 | 3 |
| batch 3 | 24 | 3 | 0.569 | 0.639 | 0.581 | 0.545 | 3 |
| batch 4 | 24 | 3 | 0.242 | 0.389 | 0.316 | 0.286 | 3 |
| EDOS | 50 | 11 | 0.454 | 0.514 | 0.411 | 0.378 | 12 |
| MTCo | 50 | 11 | 0.489 | 0.547 | 0.491 | 0.464 | 12 |
| Paragraph | 50 | 11 | 0.534 | 0.596 | 0.506 | 0.478 | 12 |
| Argument (card) | 50 | 11 | 0.372 | 0.467 | 0.393 | 0.36 | 12 |

## Accordo di ogni annotatore con gli altri del batch (leave-one-out, tutti gli annotatori)

| Batch | Annotatore | Righe | α intervallo vs media degli altri | ρ vs media | τ-b vs media | Accordo esatto vs altri | Rating medio | Selezionato |
|---|---|---|---|---|---|---|---|---|
| 1 | A18 | 26 | 0.64 | 0.648 | 0.566 | 0.5 | 1.308 | sì |
| 1 | A08 | 26 | 0.58 | 0.632 | 0.548 | 0.5 | 1.192 | sì |
| 1 | A05 | 26 | 0.517 | 0.662 | 0.54 | 0.477 | 1.346 | sì |
| 1 | A12 | 26 | 0.382 | 0.392 | 0.318 | 0.408 | 1.0 | |
| 1 | A15 | 26 | 0.299 | 0.256 | 0.202 | 0.438 | 1.038 | |
| 1 | A09 | 26 | 0.255 | 0.294 | 0.235 | 0.415 | 0.885 | |
| 2 | A10 | 26 | 0.593 | 0.66 | 0.547 | 0.519 | 0.808 | sì |
| 2 | A19 | 26 | 0.577 | 0.639 | 0.528 | 0.506 | 0.808 | sì |
| 2 | A23 | 24 | 0.532 | 0.568 | 0.476 | 0.417 | 1.0 | sì |
| 2 | A11 | 26 | 0.5 | 0.617 | 0.53 | 0.506 | 0.692 | |
| 2 | A21 | 26 | 0.444 | 0.445 | 0.358 | 0.422 | 0.962 | |
| 2 | A01 | 26 | 0.332 | 0.364 | 0.301 | 0.396 | 0.769 | |
| 2 | A04 | 26 | -0.041 | 0.238 | 0.202 | 0.351 | 1.5 | |
| 3 | A16 | 24 | 0.574 | 0.543 | 0.468 | 0.537 | 0.792 | sì |
| 3 | A19 | 24 | 0.574 | 0.508 | 0.443 | 0.526 | 0.833 | sì |
| 3 | A22 | 24 | 0.568 | 0.559 | 0.483 | 0.516 | 0.625 | sì |
| 3 | A06 | 23 | 0.382 | 0.324 | 0.254 | 0.467 | 0.609 | |
| 3 | A13 | 24 | 0.352 | 0.376 | 0.312 | 0.411 | 0.958 | |
| 4 | A03 | 24 | 0.355 | 0.43 | 0.351 | 0.363 | 0.875 | sì |
| 4 | A17 | 24 | 0.307 | 0.46 | 0.384 | 0.451 | 1.333 | sì |
| 4 | A02 | 24 | 0.286 | 0.468 | 0.36 | 0.372 | 0.708 | sì |
| 4 | A07 | 24 | 0.279 | 0.471 | 0.401 | 0.389 | 1.375 | |
| 4 | A20 | 24 | 0.138 | 0.28 | 0.232 | 0.372 | 1.333 | |
| 4 | A14 | 17 | -0.36 | 0.027 | 0.023 | 0.306 | 0.294 | |

Selezione: per ogni batch i 3 annotatori con α più alto contro la media degli altri. L'α tra i selezionati è ottimista per costruzione: contano soprattutto gli score.

## Score medi umani (0–2, media degli annotatori per coppia)

| Dataset | Knowledge base | Coppie | Media ± SD | Rating 0 / 1 / 2 |
|---|---|---|---|---|
| EDOS | Paragraph | 25 | 0.60 ± 0.60 | 38 / 25 / 10 |
| EDOS | Argument (card) | 25 | 1.00 ± 0.59 | 23 / 29 / 23 |
| EDOS | *card − paragraph* | 25 unità | 0.4 | card meglio 14, paragraph meglio 5, Wilcoxon p = 0.017 |
| MTCo | Paragraph | 25 | 0.91 ± 0.66 | 27 / 28 / 20 |
| MTCo | Argument (card) | 25 | 1.36 ± 0.57 | 12 / 24 / 39 |
| MTCo | *card − paragraph* | 25 unità | 0.453 | card meglio 15, paragraph meglio 7, Wilcoxon p = 0.025 |
| Totale | Paragraph | 50 | 0.75 ± 0.65 | 65 / 53 / 30 |
| Totale | Argument (card) | 50 | 1.18 ± 0.60 | 35 / 53 / 62 |
| Totale | *card − paragraph* | 50 unità | 0.427 | card meglio 29, paragraph meglio 12, Wilcoxon p = 0.001 |

## Giudice (anthropic/claude-haiku-5.5) contro la media umana

| Versione | Batch | Coppie | α intervallo | Spearman ρ (p) | Kendall τ-b | Accordo esatto (arrotondato) | Media giudice paragraph / card |
|---|---|---|---|---|---|---|---|
| custom | all | 38 | 0.244 | 0.233 (0.16) | 0.199 | 0.42 | 0.95 / 1.21 |
| custom | dev | 22 | 0.237 | 0.191 (0.394) | 0.163 | 0.422 | 1.00 / 1.27 |
| custom | test | 16 | 0.24 | 0.221 (0.41) | 0.19 | 0.417 | 0.88 / 1.12 |

Note: α di Krippendorff (libreria krippendorff) con rating mancanti ammessi; accordo esatto = media sulle coppie di annotatori che hanno valutato la stessa riga; Wilcoxon appaiato sulle unità (stesso messaggio e stesso rank); giudice = score × 2, batch dev/test come nella chiave.
