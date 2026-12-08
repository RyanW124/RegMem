## Answer accuracy at each query's issue point (MemConflict protocol)

Pooled over questions; 95% CI from resampling users.

| budget | arm | users | static | conditional | dynamic | all | static conflict recognition |
|---|---|---|---|---|---|---|---|
| 2K | (a+) append-only + condition facts | 10 | 0.133 [0.096, 0.167] | 0.217 [0.147, 0.274] | 0.306 [0.283, 0.331] | 0.278 [0.257, 0.297] | 0.050 |
| 2K | (b) unverified consolidation | 10 | 0.125 [0.083, 0.175] | 0.146 [0.099, 0.191] | 0.304 [0.289, 0.322] | 0.267 [0.250, 0.286] | 0.033 |
| 2K | (c) RegMem | 10 | 0.167 [0.096, 0.237] | 0.325 [0.259, 0.385] | 0.300 [0.277, 0.326] | 0.290 [0.265, 0.316] | 0.025 |
| 2K | (d) transition-local check | 10 | 0.062 [0.042, 0.083] | 0.083 [0.014, 0.149] | 0.033 [0.012, 0.056] | 0.042 [0.021, 0.063] | 0.167 |

## Paired differences at 2K (same questions; 95% CI from resampling users)

| comparison | static | conditional | dynamic |
|---|---|---|---|
| (c) RegMem minus (a+) append-only + condition facts | +0.033 [-0.021, +0.092] | +0.108 [+0.054, +0.164] | -0.006 [-0.024, +0.012] |
| (c) RegMem minus (b) unverified consolidation | +0.042 [-0.013, +0.108] | +0.178 [+0.121, +0.244] | -0.005 [-0.024, +0.014] |
| (c) RegMem minus (d) transition-local check | +0.104 [+0.033, +0.179] | +0.242 [+0.173, +0.324] | +0.267 [+0.235, +0.296] |

## Cycle outcomes at 2K

The suite is never shown to the answering model, so its size is reported apart from memory.

| arm | users | cycles | outcomes | eval errors | final memory tokens | final suite size | final probe pass rate |
|---|---|---|---|---|---|---|---|
| (a+) append-only + condition facts | 10 | 522 | appended 522 | 0 | 1991 | 0.0 | 0.158 |
| (b) unverified consolidation | 10 | 522 | accepted 516, over_budget 6 | 0 | 1853 | 0.0 | 0.155 |
| (c) RegMem | 10 | 522 | new_facts_only 328, accepted 131, rejected 63 | 0 | 1988 | 40.0 | 0.166 |
| (d) transition-local check | 10 | 522 | rejected 503, accepted 14, new_facts_only 5 | 0 | 542 | 0.0 | 0.035 |

