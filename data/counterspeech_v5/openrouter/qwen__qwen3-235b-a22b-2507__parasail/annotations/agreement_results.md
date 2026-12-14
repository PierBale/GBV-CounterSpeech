# Human Evaluation RAG vs Card-RAG

- generator: Qwen3-235B-A22B-2507

## Risultati per confronto

| Dataset | Confronto | n | Davide: RAG / Card-RAG / Tie / Neither | Erhan: RAG / Card-RAG / Tie / Neither | Karim: RAG / Card-RAG / Tie / Neither | Valerio: RAG / Card-RAG / Tie / Neither | Concordi | Accordo | α | κ |
|---|---|---|---|---|---|---|---|---|---|---|
| EDOS | `rag` vs `card_rag` | 25 | 14 / 9 / 0 / 2 (p = 0.40) | 11 / 5 / 1 / 8 (p = 0.21) | 3 / 17 / 4 / 1 (p = 0.00) | 6 / 8 / 4 / 7 (p = 0.79) | 0 / 0 / 0 / 0 | 0.27 | −0.04 | −0.01 |
| EDOS | `rag_label_query` vs `card_rag_label` | 25 | 12 / 10 / 1 / 2 (p = 0.83) | 7 / 12 / 2 / 4 (p = 0.36) | 10 / 6 / 8 / 1 (p = 0.45) | 8 / 9 / 3 / 5 (p = 1.00) | 1 / 0 / 0 / 0 | 0.35 | +0.08 | +0.08 |
| EDOS | `rag_label_query_gen` vs `card_rag_label_gen` | 24 | 10 / 12 / 2 / 0 (p = 0.83) | 4 / 11 / 5 / 4 (p = 0.12) | 5 / 9 / 9 / 1 (p = 0.42) | 7 / 9 / 4 / 4 (p = 0.80) | 0 / 1 / 0 / 0 | 0.33 | +0.05 | +0.05 |
| MTCo | `rag` vs `card_rag` | 25 | 8 / 15 / 1 / 1 (p = 0.21) | 7 / 12 / 3 / 3 (p = 0.36) | 5 / 10 / 9 / 1 (p = 0.30) | 11 / 8 / 4 / 2 (p = 0.65) | 0 / 1 / 0 / 0 | 0.35 | +0.04 | +0.04 |
| MTCo | `rag_label_query` vs `card_rag_label` | 25 | 7 / 17 / 1 / 0 (p = 0.06) | 8 / 11 / 2 / 4 (p = 0.65) | 15 / 3 / 7 / 0 (p = 0.01) | 8 / 11 / 5 / 1 (p = 0.65) | 0 / 0 / 0 / 0 | 0.37 | +0.05 | +0.07 |
| MTCo | `rag_label_query_gen` vs `card_rag_label_gen` | 25 | 14 / 10 / 0 / 1 (p = 0.54) | 7 / 9 / 5 / 4 (p = 0.80) | 9 / 7 / 9 / 0 (p = 0.80) | 9 / 9 / 6 / 1 (p = 1.00) | 1 / 1 / 0 / 0 | 0.38 | +0.10 | +0.10 |
| **EDOS** | tutti e tre i confronti | 74 | 36 / 31 / 3 / 4 (p = 0.63) | 22 / 28 / 8 / 16 (p = 0.48) | 18 / 32 / 21 / 3 (p = 0.06) | 21 / 26 / 11 / 16 (p = 0.56) | 1 / 1 / 0 / 0 | 0.32 | +0.03 | +0.04 |
| **MTCo** | tutti e tre i confronti | 75 | 29 / 42 / 2 / 2 (p = 0.15) | 22 / 32 / 10 / 11 (p = 0.22) | 29 / 20 / 25 / 1 (p = 0.25) | 28 / 28 / 15 / 4 (p = 1.00) | 1 / 2 / 0 / 0 | 0.37 | +0.06 | +0.07 |
| **Totale** | tutti i confronti | 149 | 65 / 73 / 5 / 6 (p = 0.55) | 44 / 60 / 18 / 27 (p = 0.14) | 47 / 52 / 46 / 4 (p = 0.69) | 49 / 54 / 26 / 20 (p = 0.69) | 2 / 3 / 0 / 0 | 0.34 | +0.05 | +0.05 |

## Aggregazione per maggioranza

| Dataset | Confronto | n | Maggioranza (> 2 su 4): RAG / Card-RAG / Tie / Neither / nessuna | Pluralità: RAG / Card-RAG / Tie / Neither / nessuna |
|---|---|---|---|---|
| EDOS | `rag` vs `card_rag` | 25 | 1 / 3 / 0 / 0 / 21 (p = 0.62) | 9 / 7 / 1 / 0 / 8 (p = 0.80) |
| EDOS | `rag_label_query` vs `card_rag_label` | 25 | 5 / 5 / 1 / 0 / 14 (p = 1.00) | 7 / 8 / 2 / 3 / 5 (p = 1.00) |
| EDOS | `rag_label_query_gen` vs `card_rag_label_gen` | 24 | 1 / 6 / 2 / 0 / 15 (p = 0.12) | 4 / 11 / 6 / 0 / 3 (p = 0.12) |
| MTCo | `rag` vs `card_rag` | 25 | 4 / 5 / 0 / 1 / 15 (p = 1.00) | 5 / 13 / 1 / 1 / 5 (p = 0.10) |
| MTCo | `rag_label_query` vs `card_rag_label` | 25 | 4 / 9 / 1 / 0 / 11 (p = 0.27) | 9 / 11 / 2 / 0 / 3 (p = 0.82) |
| MTCo | `rag_label_query_gen` vs `card_rag_label_gen` | 25 | 6 / 3 / 1 / 1 / 14 (p = 0.51) | 9 / 8 / 3 / 1 / 4 (p = 1.00) |
| **EDOS** | tutti e tre i confronti | 74 | 7 / 14 / 3 / 0 / 50 (p = 0.19) | 20 / 26 / 9 / 3 / 16 (p = 0.46) |
| **MTCo** | tutti e tre i confronti | 75 | 14 / 17 / 2 / 2 / 40 (p = 0.72) | 23 / 32 / 6 / 2 / 12 (p = 0.28) |
| **Totale** | tutti i confronti | 149 | 21 / 31 / 5 / 2 / 90 (p = 0.21) | 43 / 58 / 15 / 5 / 28 (p = 0.16) |

Note:
- alpha nominale
- sign test
- maggioranza: risposta data da più della metà degli annotatori; pluralità: risposta più frequente senza pareggi al primo posto; nessuna = item senza maggioranza (escluso dal sign test, come Tie e Neither)
