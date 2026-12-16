# Human Evaluation RAG vs Card-RAG

- generator: Qwen3-235B-A22B-2507

## Risultati per confronto

| Dataset | Confronto | n | Antonio: RAG / Card-RAG / Tie / Neither | Davide: RAG / Card-RAG / Tie / Neither | Erhan: RAG / Card-RAG / Tie / Neither | Karim: RAG / Card-RAG / Tie / Neither | Valerio: RAG / Card-RAG / Tie / Neither | Concordi | Accordo | α | κ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EDOS | `rag` vs `card_rag` | 25 | 6 / 8 / 2 / 9 (p = 0.79) | 14 / 9 / 0 / 2 (p = 0.40) | 11 / 5 / 1 / 8 (p = 0.21) | 3 / 17 / 4 / 1 (p = 0.00) | 6 / 8 / 4 / 7 (p = 0.79) | 0 / 0 / 0 / 0 | 0.28 | −0.01 | +0.01 |
| EDOS | `rag_label_query` vs `card_rag_label` | 24 | 7 / 8 / 6 / 3 (p = 1.00) | 11 / 10 / 1 / 2 (p = 1.00) | 7 / 11 / 2 / 4 (p = 0.48) | 10 / 5 / 8 / 1 (p = 0.30) | 7 / 9 / 3 / 5 (p = 0.80) | 1 / 0 / 0 / 0 | 0.34 | +0.07 | +0.08 |
| EDOS | `rag_label_query_gen` vs `card_rag_label_gen` | 24 | 5 / 4 / 5 / 10 (p = 1.00) | 10 / 12 / 2 / 0 (p = 0.83) | 4 / 11 / 5 / 4 (p = 0.12) | 5 / 9 / 9 / 1 (p = 0.42) | 7 / 9 / 4 / 4 (p = 0.80) | 0 / 1 / 0 / 0 | 0.33 | +0.08 | +0.08 |
| MTCo | `rag` vs `card_rag` | 25 | 7 / 8 / 9 / 1 (p = 1.00) | 8 / 15 / 1 / 1 (p = 0.21) | 7 / 12 / 3 / 3 (p = 0.36) | 5 / 10 / 9 / 1 (p = 0.30) | 11 / 8 / 4 / 2 (p = 0.65) | 0 / 1 / 0 / 0 | 0.35 | +0.05 | +0.05 |
| MTCo | `rag_label_query` vs `card_rag_label` | 25 | 10 / 3 / 9 / 3 (p = 0.09) | 7 / 17 / 1 / 0 (p = 0.06) | 8 / 11 / 2 / 4 (p = 0.65) | 15 / 3 / 7 / 0 (p = 0.01) | 8 / 11 / 5 / 1 (p = 0.65) | 0 / 0 / 0 / 0 | 0.37 | +0.08 | +0.10 |
| MTCo | `rag_label_query_gen` vs `card_rag_label_gen` | 25 | 6 / 5 / 13 / 1 (p = 1.00) | 14 / 10 / 0 / 1 (p = 0.54) | 7 / 9 / 5 / 4 (p = 0.80) | 9 / 7 / 9 / 0 (p = 0.80) | 9 / 9 / 6 / 1 (p = 1.00) | 1 / 0 / 0 / 0 | 0.38 | +0.12 | +0.12 |
| **EDOS** | tutti e tre i confronti | 73 | 18 / 20 / 13 / 22 (p = 0.87) | 35 / 31 / 3 / 4 (p = 0.71) | 22 / 27 / 8 / 16 (p = 0.57) | 18 / 31 / 21 / 3 (p = 0.09) | 20 / 26 / 11 / 16 (p = 0.46) | 1 / 1 / 0 / 0 | 0.32 | +0.05 | +0.05 |
| **MTCo** | tutti e tre i confronti | 75 | 23 / 16 / 31 / 5 (p = 0.34) | 29 / 42 / 2 / 2 (p = 0.15) | 22 / 32 / 10 / 11 (p = 0.22) | 29 / 20 / 25 / 1 (p = 0.25) | 28 / 28 / 15 / 4 (p = 1.00) | 1 / 1 / 0 / 0 | 0.37 | +0.08 | +0.09 |
| **Totale** | tutti i confronti | 148 | 41 / 36 / 44 / 27 (p = 0.65) | 64 / 73 / 5 / 6 (p = 0.49) | 44 / 59 / 18 / 27 (p = 0.17) | 47 / 51 / 46 / 4 (p = 0.76) | 48 / 54 / 26 / 20 (p = 0.62) | 2 / 2 / 0 / 0 | 0.34 | +0.07 | +0.07 |

## Aggregazione per maggioranza

| Dataset | Confronto | n | Maggioranza (> 2 su 5): RAG / Card-RAG / Tie / Neither / nessuna | Pluralità: RAG / Card-RAG / Tie / Neither / nessuna |
|---|---|---|---|---|
| EDOS | `rag` vs `card_rag` | 25 | 4 / 6 / 0 / 2 / 13 (p = 0.75) | 6 / 6 / 1 / 2 / 10 (p = 1.00) |
| EDOS | `rag_label_query` vs `card_rag_label` | 24 | 7 / 6 / 1 / 0 / 10 (p = 1.00) | 8 / 6 / 1 / 0 / 9 (p = 0.79) |
| EDOS | `rag_label_query_gen` vs `card_rag_label_gen` | 24 | 2 / 7 / 3 / 1 / 11 (p = 0.18) | 3 / 7 / 4 / 1 / 9 (p = 0.34) |
| MTCo | `rag` vs `card_rag` | 25 | 5 / 7 / 2 / 1 / 10 (p = 0.77) | 5 / 7 / 2 / 1 / 10 (p = 0.77) |
| MTCo | `rag_label_query` vs `card_rag_label` | 25 | 8 / 9 / 1 / 1 / 6 (p = 1.00) | 8 / 9 / 1 / 1 / 6 (p = 1.00) |
| MTCo | `rag_label_query_gen` vs `card_rag_label_gen` | 25 | 10 / 6 / 3 / 1 / 5 (p = 0.45) | 10 / 6 / 3 / 1 / 5 (p = 0.45) |
| **EDOS** | tutti e tre i confronti | 73 | 13 / 19 / 4 / 3 / 34 (p = 0.38) | 17 / 19 / 6 / 3 / 28 (p = 0.87) |
| **MTCo** | tutti e tre i confronti | 75 | 23 / 22 / 6 / 3 / 21 (p = 1.00) | 23 / 22 / 6 / 3 / 21 (p = 1.00) |
| **Totale** | tutti i confronti | 148 | 36 / 41 / 10 / 6 / 55 (p = 0.65) | 40 / 41 / 12 / 6 / 49 (p = 1.00) |

Note:
- alpha nominale
- sign test
- maggioranza: risposta data da più della metà degli annotatori; pluralità: risposta più frequente senza pareggi al primo posto; nessuna = item senza maggioranza (escluso dal sign test, come Tie e Neither)
