# Competitor hate speech vs our MTCo dev / test

Our MTCo (WOMEN): dev 100 messages (ablation), test 460. Match on the normalized hate-speech text (Bonaldi and Russo through MTCONAN_ID, so every language counts).

| Competitor | Split | Items | Distinct HS | HS in our dev | HS in our test | Items on our dev HS | Items on our test HS |
|---|---|---|---|---|---|---|---|
| Bonaldi | train | 1584 | 325 | 15 | 78 | 76 | 376 |
| Bonaldi | all splits | 2384 | 525 | 26 | 123 | 120 | 556 |
| Bonaldi | dev | 400 | 100 | 5 | 23 | 20 | 92 |
| Bonaldi | test | 400 | 100 | 6 | 22 | 24 | 88 |
| Russo (run1) | test | 400 | 100 | 6 | 22 | 24 | 88 |
| Russo (run1) | all splits | 400 | 100 | 6 | 22 | 24 | 88 |
| Russo (run2) | test | 400 | 100 | 6 | 22 | 24 | 88 |
| Russo (run2) | all splits | 400 | 100 | 6 | 22 | 24 | 88 |
| Russo (run3) | test | 400 | 100 | 6 | 22 | 24 | 88 |
| Russo (run3) | all splits | 400 | 100 | 6 | 22 | 24 | 88 |
| Wilk | all | 1880 | 1695 | 45 | 187 | 48 | 194 |
