## Answer accuracy at each query's issue point (MemConflict protocol)

| arm | static (n) | static conflict recognition | dynamic (n) | conditional (n) |
|---|---|---|---|---|
| (a) no consolidation | 0.214 (7) | 0.000 | 0.250 (50) | 0.000 (3) |
| (b) consolidation only | 0.286 (7) | 0.286 | 0.290 (50) | 0.000 (3) |
| (c) RegMem, append on reject | 0.071 (7) | 0.000 | 0.260 (50) | 0.000 (3) |

## Cycle outcomes

| arm | instances | cycles | outcomes | eval errors | final memory tokens | final probe pass rate |
|---|---|---|---|---|---|---|
| (a) no consolidation | 1 | 33 | appended 31, error 2 | 0 | 4142 | 0.655 |
| (b) consolidation only | 1 | 33 | applied 20, error 13 | 0 | 2984 | 0.309 |
| (c) RegMem, append on reject | 1 | 33 | appended 22, accepted 10, error 1 | 0 | 3932 | 0.691 |

## Paired static-accuracy deltas (same queries; bootstrap 95% CI over queries)

| comparison | mean delta | 95% CI | n |
|---|---|---|---|
| (b) consolidation only minus (a) no consolidation | +0.071 | [-0.143, +0.286] | 7 |
| (c) RegMem, append on reject minus (a) no consolidation | -0.143 | [-0.429, +0.000] | 7 |
| (c) RegMem, append on reject minus (b) consolidation only | -0.214 | [-0.429, -0.071] | 7 |

