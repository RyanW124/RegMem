## Answer accuracy at each query's issue point (MemConflict protocol)

Pooled over questions; 95% CI from resampling users.

| budget | arm | users | static | conditional | dynamic | all | static conflict recognition |
|---|---|---|---|---|---|---|---|
| 2K | (a+) append-only + condition facts | 30 | 0.140 [0.118, 0.165] | 0.230 [0.190, 0.270] | 0.311 [0.298, 0.325] | 0.285 [0.273, 0.297] | 0.044 |
| 2K | (b) unverified consolidation | 30 | 0.136 [0.108, 0.164] | 0.158 [0.125, 0.192] | 0.306 [0.296, 0.316] | 0.272 [0.263, 0.282] | 0.044 |
| 2K | (c) RegMem | 30 | 0.181 [0.143, 0.219] | 0.331 [0.287, 0.379] | 0.270 [0.249, 0.290] | 0.268 [0.251, 0.287] | 0.047 |
| 2K | (d) transition-local check | 30 | 0.083 [0.067, 0.101] | 0.081 [0.050, 0.116] | 0.051 [0.034, 0.070] | 0.058 [0.043, 0.075] | 0.164 |

## Paired differences at 2K (same questions; 95% CI from resampling users)

| comparison | static | conditional | dynamic |
|---|---|---|---|
| (c) RegMem minus (a+) append-only + condition facts | +0.040 [+0.007, +0.074] | +0.101 [+0.057, +0.143] | -0.042 [-0.061, -0.024] |
| (c) RegMem minus (b) unverified consolidation | +0.044 [+0.007, +0.081] | +0.173 [+0.126, +0.223] | -0.036 [-0.060, -0.015] |
| (c) RegMem minus (d) transition-local check | +0.097 [+0.058, +0.138] | +0.250 [+0.208, +0.296] | +0.218 [+0.191, +0.244] |

## Cycle outcomes at 2K

The suite is never shown to the answering model, so its size is reported apart from memory.

| arm | users | cycles | outcomes | eval errors | final memory tokens | final suite size | final probe pass rate |
|---|---|---|---|---|---|---|---|
| (a+) append-only + condition facts | 30 | 1579 | appended 1579 | 0 | 1991 | 0.0 | 0.139 |
| (b) unverified consolidation | 30 | 1579 | accepted 1567, over_budget 12 | 0 | 1876 | 0.0 | 0.138 |
| (c) RegMem | 30 | 1579 | new_facts_only 819, accepted 382, rejected 378 | 0 | 1984 | 40.0 | 0.159 |
| (d) transition-local check | 30 | 1579 | rejected 1517, accepted 41, new_facts_only 21 | 0 | 532 | 0.0 | 0.044 |

