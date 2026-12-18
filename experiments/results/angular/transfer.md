# V8.3 · Qwen2.5-0.5B · up projection, 7 IDs at 32 bits

| Method | Mode | Mean minimum squared distance | W3 bytes | W4 bytes |
|---|---|---:|---:|---:|
| plane | start | 0.306801 | 3814295 | 4359063 |
| plane | spread | 1.267881 | 3814295 | 4359063 |
| givens | start | 0.068637 | 3814295 | 4359063 |
| givens | spread | 0.220119 | 3814295 | 4359063 |

| Comparison | Bits | Wins | Median held-out MSE reduction |
|---|---|---:|---:|
| plane start vs givens start | 3 | 3/6 | +0.270% |
| plane start vs givens start | 4 | 5/6 | +0.254% |
| plane start vs givens start | both | 8/12 | +0.254% |
| plane spread vs plane start | 3 | 3/6 | -0.103% |
| plane spread vs plane start | 4 | 2/6 | -0.200% |
| plane spread vs plane start | both | 5/12 | -0.200% |
| givens spread vs givens start | 3 | 4/6 | +0.324% |
| givens spread vs givens start | 4 | 3/6 | +0.189% |
| givens spread vs givens start | both | 7/12 | +0.324% |
| plane spread vs givens spread | 3 | 2/6 | -0.389% |
| plane spread vs givens spread | 4 | 3/6 | -0.101% |
| plane spread vs givens spread | both | 5/12 | -0.230% |

Layers and bit widths share one checkpoint and one held-out token window.
