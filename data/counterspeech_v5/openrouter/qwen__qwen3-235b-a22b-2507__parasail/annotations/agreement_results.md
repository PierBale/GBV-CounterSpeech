# Human Evaluation RAG vs Card-RAG

- generator: Qwen3-235B-A22B-2507

## Risultati per confronto

| Dataset | Confronto | n | Davide: RAG / Card-RAG / Tie / Neither | Valerio: RAG / Card-RAG / Tie / Neither | Concordi | Accordo | α | κ |
|---|---|---|---|---|---|---|---|---|
| EDOS | `rag` vs `card_rag` | 25 | 14 / 9 / 0 / 2 (p = 0.40) | 6 / 8 / 4 / 7 (p = 0.79) | 4 / 4 / 0 / 1 | 0.36 | +0.09 | +0.12 |
| EDOS | `rag_label_query` vs `card_rag_label` | 25 | 12 / 10 / 1 / 2 (p = 0.83) | 8 / 9 / 3 / 5 (p = 1.00) | 5 / 4 / 0 / 0 | 0.36 | +0.06 | +0.06 |
| EDOS | `rag_label_query_gen` vs `card_rag_label_gen` | 24 | 10 / 12 / 2 / 0 (p = 0.83) | 7 / 9 / 4 / 4 (p = 0.80) | 1 / 2 / 0 / 0 | 0.12 | −0.30 | −0.29 |
| MTCo | `rag` vs `card_rag` | 25 | 8 / 15 / 1 / 1 (p = 0.21) | 11 / 8 / 4 / 2 (p = 0.65) | 3 / 5 / 0 / 1 | 0.36 | +0.01 | +0.03 |
| MTCo | `rag_label_query` vs `card_rag_label` | 25 | 7 / 17 / 1 / 0 (p = 0.06) | 8 / 11 / 5 / 1 (p = 0.65) | 1 / 9 / 0 / 0 | 0.40 | −0.01 | +0.01 |
| MTCo | `rag_label_query_gen` vs `card_rag_label_gen` | 25 | 14 / 10 / 0 / 1 (p = 0.54) | 9 / 9 / 6 / 1 (p = 1.00) | 6 / 4 / 0 / 1 | 0.44 | +0.13 | +0.14 |
| **EDOS** | tutti e tre i confronti | 74 | 36 / 31 / 3 / 4 (p = 0.63) | 21 / 26 / 11 / 16 (p = 0.56) | 10 / 10 / 0 / 1 | 0.28 | −0.05 | −0.03 |
| **MTCo** | tutti e tre i confronti | 75 | 29 / 42 / 2 / 2 (p = 0.15) | 28 / 28 / 15 / 4 (p = 1.00) | 10 / 18 / 0 / 2 | 0.40 | +0.04 | +0.06 |
| **Totale** | tutti i confronti | 149 | 65 / 73 / 5 / 6 (p = 0.55) | 49 / 54 / 26 / 20 (p = 0.69) | 20 / 28 / 0 / 3 | 0.34 | −0.00 | +0.01 |

Note:
- alpha nominale
- sign test
