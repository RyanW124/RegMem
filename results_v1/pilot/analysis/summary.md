## Answer accuracy at each query's issue point (MemConflict protocol)

| arm | static (n) | static conflict recognition | dynamic (n) | conditional (n) |
|---|---|---|---|---|
| (a) no consolidation | 0.333 (3) | 0.000 | 0.464 (14) | 0.000 (1) |
| (b) consolidation only | 0.000 (3) | 0.000 | 0.357 (14) | 0.000 (1) |
| (c) RegMem, append on reject | 0.000 (3) | 0.000 | 0.393 (14) | 1.000 (1) |
| (c) RegMem, retire on reject | 0.000 (3) | 0.000 | 0.393 (14) | 0.000 (1) |

## Cycle outcomes

| arm | instances | cycles | outcomes | eval errors | final memory tokens | final probe pass rate |
|---|---|---|---|---|---|---|
| (a) no consolidation | 1 | 15 | appended 15 | 0 | 4804 | 0.511 |
| (b) consolidation only | 1 | 15 | applied 15 | 0 | 801 | 0.089 |
| (c) RegMem, append on reject | 1 | 15 | error 11, accepted 2, appended 2 | 0 | 5311 | 0.578 |
| (c) RegMem, retire on reject | 1 | 15 | error 11, retired 2, accepted 2 | 0 | 3754 | 0.644 |

## Paired static-accuracy deltas (same queries; bootstrap 95% CI over queries)

| comparison | mean delta | 95% CI | n |
|---|---|---|---|
| (b) consolidation only minus (a) no consolidation | -0.333 | [-1.000, +0.000] | 3 |
| (c) RegMem, append on reject minus (a) no consolidation | -0.333 | [-1.000, +0.000] | 3 |
| (c) RegMem, append on reject minus (b) consolidation only | +0.000 | [+0.000, +0.000] | 3 |
| (c) RegMem, retire on reject minus (a) no consolidation | -0.333 | [-1.000, +0.000] | 3 |
| (c) RegMem, retire on reject minus (b) consolidation only | +0.000 | [+0.000, +0.000] | 3 |
| (c) RegMem, retire on reject minus (c) RegMem, append on reject | +0.000 | [+0.000, +0.000] | 3 |

