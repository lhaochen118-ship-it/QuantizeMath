# V8 · Stored measurements

Algebra 384 checks, largest discrepancy 9.344e-16, K=64 counterexample gap 0.15426.

## Same logical index length

Strict win tolerance 1e-13. Medians are normalized excess.

| Proxy | Bits | Plane | V7 pivot | Refined Givens | Wins vs pivot | Wins vs refined | Ties vs refined |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 32 | 1.34032e-07 | 0.000125771 | 1.13809e-05 | 128/128 | 126/128 | 0/128 |
| oracle | 44 | 5.63943e-10 | 5.53328e-07 | 7.35844e-07 | 128/128 | 128/128 | 0/128 |
| oracle | 56 | 2.01361e-12 | 2.04945e-09 | 5.4765e-08 | 128/128 | 128/128 | 0/128 |
| oracle | 68 | 6.77236e-15 | 8.37108e-12 | 3.54862e-09 | 127/128 | 128/128 | 0/128 |
| sample | 32 | 0.00746304 | 0.00749137 | 0.00731978 | 78/128 | 66/128 | 0/128 |
| sample | 44 | 0.00748755 | 0.00750697 | 0.00751242 | 59/128 | 60/128 | 0/128 |
| sample | 56 | 0.00748632 | 0.00748383 | 0.00748822 | 62/128 | 68/128 | 0/128 |
| sample | 68 | 0.00748633 | 0.00748626 | 0.00748508 | 65/128 | 64/128 | 0/128 |

## Decoded weights

Positive percentages mean lower relative MSE. Layers 0, 5, 11, 17, 23, 29. Each median is computed on paired reductions.

| Mode | Bits | Bytes | Wins vs pivot | Median vs pivot | Wins vs refined | Median vs refined |
|---|---:|---:|---:|---:|---:|---:|
| plane dither | 3 | 774743 | 5/6 | +1.000% | 4/6 | +0.778% |
| plane dither | 4 | 885335 | 1/6 | -0.517% | 1/6 | -0.971% |
| plane tight | 3 | 774743 | 3/6 | -0.040% | 5/6 | +0.472% |
| plane tight | 4 | 885335 | 4/6 | +0.333% | 4/6 | +0.915% |
| plane absmax | 3 | 774743 | 3/6 | +0.146% | 2/6 | -1.131% |
| plane absmax | 4 | 885335 | 3/6 | +0.515% | 4/6 | +0.633% |
| selected absmax | 3 | 774743 | 6/6 | +2.605% | 6/6 | +2.140% |
| selected absmax | 4 | 885335 | 6/6 | +3.858% | 6/6 | +3.346% |

Guarded trace 24/24 within 5 SE. Maximum ratio 3.253.

## V8.1 · seven finite candidates on six other layers

| Method | Average distinct IDs | Bits | Plane wins | Median reduction of plane vs method |
|---|---:|---|---:|---:|
| plane | 7.000 | both | reference | — |
| givens | 5.743 | 3 | 3/6 | -0.186% |
| givens | 5.743 | 4 | 4/6 | +1.230% |
| givens | 5.743 | both | 7/12 | +0.153% |
| haar | 7.000 | 3 | 6/6 | +3.489% |
| haar | 7.000 | 4 | 6/6 | +3.200% |
| haar | 7.000 | both | 12/12 | +3.200% |

## V8.2 · distinct indices and full calibration objective

Non-increasing objective in 24/24. Changed 2253/3456 group choices.

| Method | Baseline | Bits | Wins | Median reduction |
|---|---|---:|---:|---:|
| plane mse | plane start | 3 | 2/6 | -0.693% |
| plane mse | plane start | 4 | 2/6 | -0.692% |
| plane mse | plane start | both | 4/12 | -0.693% |
| givens mse | givens start | 3 | 2/6 | -0.539% |
| givens mse | givens start | 4 | 3/6 | -0.015% |
| givens mse | givens start | both | 5/12 | -0.206% |
| plane start | givens start | 3 | 3/6 | -0.109% |
| plane start | givens start | 4 | 5/6 | +0.561% |
| plane start | givens start | both | 8/12 | +0.354% |
| plane mse | givens mse | 3 | 1/6 | -0.589% |
| plane mse | givens mse | 4 | 3/6 | +0.043% |
| plane mse | givens mse | both | 4/12 | -0.387% |
