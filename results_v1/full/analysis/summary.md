## Answer accuracy at each query's issue point (MemConflict protocol)

| arm | static (n) | static conflict recognition | dynamic (n) | conditional (n) |
|---|---|---|---|---|
| (a) no consolidation | 0.260 (48) | 0.021 | 0.312 (392) | 0.426 (61) |
| (b) consolidation only | 0.208 (48) | 0.042 | 0.287 (392) | 0.230 (61) |
| (c) RegMem, append on reject | 0.208 (48) | 0.042 | 0.312 (392) | 0.361 (61) |

## Cycle outcomes

| arm | instances | cycles | outcomes | eval errors | final memory tokens | final probe pass rate |
|---|---|---|---|---|---|---|
| (a) no consolidation | 4 | 208 | appended 202, error 6 | 0 | 6978 | 0.531 |
| (b) consolidation only | 4 | 208 | applied 194, error 14 | 0 | 4726 | 0.292 |
| (c) RegMem, append on reject | 4 | 208 | appended 114, accepted 93, error 1 | 0 | 7013 | 0.617 |

## Paired static-accuracy deltas (same queries; bootstrap 95% CI over queries)

| comparison | mean delta | 95% CI | n |
|---|---|---|---|
| (b) consolidation only minus (a) no consolidation | -0.052 | [-0.177, +0.073] | 48 |
| (c) RegMem, append on reject minus (a) no consolidation | -0.052 | [-0.135, +0.031] | 48 |
| (c) RegMem, append on reject minus (b) consolidation only | +0.000 | [-0.115, +0.125] | 48 |

