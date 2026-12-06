| model (cuda) | ms per window (batched) | ms single window | windows per second |
|---|---|---|---|
| DeepLOB | 0.062 | 10.020 | 16187.393 |
| MLP (flattened window) | 0.000 | 0.251 | 2313689.268 |
| Plain LSTM | 0.003 | 0.383 | 390341.294 |
| CNN only (no inception, no LSTM) | 0.046 | 1.890 | 21923.774 |
