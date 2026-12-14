# CSEval judges: robustness (400 items, 95 hate speeches)

Mean over relevance, coherence, suitableness (Spearman).

| Judge | Sample | Sample, common HS | Sample, constant = 0 | Dataset |
|---|---|---|---|---|
| GPT-6 Luna (G-EVAL) | 0.319 | 0.400 | 0.283 | 0.362 |
| GPT-6 Luna (Auto-CSEval) | 0.416 | 0.415 | 0.341 | 0.391 |
| Claude Haiku 5.5 (G-EVAL) | 0.251 | 0.274 | 0.216 | 0.319 |
| Claude Haiku 5.5 (Auto-CSEval) | 0.280 | 0.308 | 0.221 | 0.333 |
| DeepSeek v4.1 Flash (G-EVAL) | 0.308 | 0.339 | 0.281 | 0.371 |
| DeepSeek v4.1 Flash (Auto-CSEval) | 0.329 | 0.365 | 0.295 | 0.384 |
| GLM-5.3 Flash (G-EVAL) | 0.275 | 0.327 | 0.238 | 0.357 |
| GLM-5.3 Flash (Auto-CSEval) | 0.309 | 0.380 | 0.281 | 0.385 |

Hate speeches per aspect: common to all judges relevance 35, coherence 41, suitableness 25; eligible (constant = 0) relevance 56, coherence 57, suitableness 53.

## Difference from GPT-6 Luna (Auto-CSEval) (cluster bootstrap, 95% CI)

| Judge | Sample, constant = 0 | Dataset |
|---|---|---|
| GPT-6 Luna (G-EVAL) | -0.058 [-0.131, +0.012] | -0.029 [-0.065, +0.009] |
| Claude Haiku 5.5 (G-EVAL) | -0.125 [-0.191, -0.061] | -0.071 [-0.111, -0.031] |
| Claude Haiku 5.5 (Auto-CSEval) | -0.120 [-0.191, -0.054] | -0.057 [-0.100, -0.013] |
| DeepSeek v4.1 Flash (G-EVAL) | -0.060 [-0.137, +0.015] | -0.020 [-0.066, +0.028] |
| DeepSeek v4.1 Flash (Auto-CSEval) | -0.046 [-0.113, +0.017] | -0.006 [-0.045, +0.035] |
| GLM-5.3 Flash (G-EVAL) | -0.103 [-0.175, -0.033] | -0.034 [-0.075, +0.010] |
| GLM-5.3 Flash (Auto-CSEval) | -0.060 [-0.132, +0.013] | -0.006 [-0.046, +0.037] |
