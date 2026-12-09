## Answer accuracy at each query's issue point (MemConflict protocol)

| arm | static (n) | static conflict recognition | dynamic (n) | conditional (n) |
|---|---|---|---|---|
| (a) no consolidation | 0.357 (7) | 0.000 | 0.400 (50) | 0.333 (3) |
| (b) consolidation only | 0.143 (7) | 0.143 | 0.170 (50) | 0.333 (3) |
| (c) RegMem, append on reject | 0.214 (7) | 0.000 | 0.340 (50) | 0.333 (3) |
| (c) RegMem, retire on reject | 0.214 (7) | 0.143 | 0.150 (50) | 0.000 (3) |

## Cycle outcomes

| arm | instances | cycles | outcomes | eval errors | final memory tokens | final probe pass rate |
|---|---|---|---|---|---|---|
| (a) no consolidation | 1 | 33 | appended 32, error 1 | 0 | 5180 | 0.434 |
| (b) consolidation only | 1 | 33 | applied 31, error 2 | 0 | 534 | 0.091 |
| (c) RegMem, append on reject | 1 | 33 | appended 32, error 1 | 0 | 5090 | 0.394 |
| (c) RegMem, retire on reject | 1 | 33 | retired 32, accepted 1 | 0 | 319 | 0.111 |

## Paired static-accuracy deltas (same queries; bootstrap 95% CI over queries)

| comparison | mean delta | 95% CI | n |
|---|---|---|---|
| (b) consolidation only minus (a) no consolidation | -0.214 | [-0.643, +0.214] | 7 |
| (c) RegMem, append on reject minus (a) no consolidation | -0.143 | [-0.286, +0.000] | 7 |
| (c) RegMem, append on reject minus (b) consolidation only | +0.071 | [-0.286, +0.429] | 7 |
| (c) RegMem, retire on reject minus (a) no consolidation | -0.143 | [-0.500, +0.214] | 7 |
| (c) RegMem, retire on reject minus (b) consolidation only | +0.071 | [+0.000, +0.214] | 7 |
| (c) RegMem, retire on reject minus (c) RegMem, append on reject | +0.000 | [-0.357, +0.286] | 7 |

