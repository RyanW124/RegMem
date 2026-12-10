# HaluMem analysis

QA scores use word overlap and normalized exact match. Official semantic, extraction, and update scores require the HaluMem evaluator.

Word-overlap F1 is averaged over questions. Intervals resample users.

| Budget | Arm | Users | Questions | QA word-overlap F1 (95% CI) | Exact matches |
|---|---|---:|---:|---|---:|
| 2K | extract | 20 | 3467 | 0.129 [0.121, 0.136] | 1 |
| 2K | extract-exc | 20 | 3467 | 0.126 [0.120, 0.134] | 3 |
| 2K | summarize | 20 | 3467 | 0.135 [0.125, 0.145] | 1 |
| 2K | regmem | 20 | 3467 | 0.162 [0.154, 0.171] | 3 |
| 2K | trustmem | 20 | 3467 | 0.125 [0.119, 0.132] | 1 |

## Paired QA differences at 2K

| Comparison | Paired word-overlap F1 difference (95% CI) |
|---|---|
| regmem minus extract | +0.033 [+0.025, +0.042] |
| regmem minus extract-exc | +0.036 [+0.027, +0.045] |
| regmem minus summarize | +0.027 [+0.018, +0.036] |
| regmem minus trustmem | +0.037 [+0.030, +0.044] |

## Cycle outcomes at 2K

| Arm | Sessions | Outcomes | QA errors | Final memory tokens | Final suite size | Final probe pass rate |
|---|---:|---|---:|---:|---:|---:|
| extract | 1387 | appended 1387 | 0 | 1994 | 0.0 | 0.320 |
| extract-exc | 1387 | appended 1387 | 0 | 1992 | 0.0 | 0.267 |
| summarize | 1387 | accepted 1387 | 0 | 1878 | 0.0 | 0.304 |
| regmem | 1387 | accepted 381, new_facts_only 474, rejected 532 | 0 | 1983 | 40.0 | 0.348 |
| trustmem | 1387 | accepted 43, rejected 1285, new_facts_only 59 | 0 | 1035 | 0.0 | 0.190 |

The review sample has a blank human verdict column. The QA failure sheet lists exact-match misses for manual review, including possible paraphrases.
