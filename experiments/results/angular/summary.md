# V6–V7 · audit

## Angular simulation

4096 draws, n=2048, d=4. Numerical pilot fallbacks 0.

| Partition | predicted | observed | SE | within tolerance |
|---|---:|---:|---:|---|
| [4] | 3.375000 | 3.402030 | 0.025040 | True |
| [1, 2, 1] | 2.136889 | 2.169430 | 0.018983 | True |
| [1, 1, 1, 1] | 1.668778 | 1.700681 | 0.016449 | True |
| score second moment | 0.333333 | 0.333356 | 0.000149 | True |

Direct GPTQ matches 24 symmetric and 30 asymmetric checks. Maximum G32 feedback discrepancy 1.43e-13. Maximum synthetic single-block NLL discrepancy 1.42e-14.

## V7 · grid distortion

| K | log2 slope for bits 6–10 | primary |
|---|---:|---|
| 1.01 | -2.2100 | False |
| 4 | -2.1911 | True |
| 16 | -2.0804 | True |
| 256 | -2.2297 | True |
| 10000 | -2.0614 | False |
| 1e+08 | -2.3919 | False |

Pair trials p=3, K=16, 1024 replicates per n.

| n | total bits | mean | median | 95th percentile | oracle grid |
|---:|---:|---:|---:|---:|---:|
| 3 | 0 | 0.827350 | 0.715231 | 1.551379 | 0.481565 |
| 3 | 4 | 0.521012 | 0.402417 | 1.524392 | 0.075212 |
| 3 | 11 | 0.710190 | 0.517675 | 1.991023 | 0.011240 |
| 3 | 18 | 0.704546 | 0.508433 | 2.068393 | 0.000286 |
| 27 | 0 | 0.605522 | 0.540146 | 0.981453 | 0.481565 |
| 27 | 4 | 0.236385 | 0.167990 | 0.601718 | 0.075212 |
| 27 | 11 | 0.214865 | 0.163049 | 0.571890 | 0.011240 |
| 27 | 18 | 0.210755 | 0.160968 | 0.586124 | 0.000286 |
| 243 | 0 | 0.492394 | 0.486971 | 0.523523 | 0.481565 |
| 243 | 4 | 0.085687 | 0.081815 | 0.105508 | 0.075212 |
| 243 | 11 | 0.033909 | 0.029601 | 0.073132 | 0.011240 |
| 243 | 18 | 0.022190 | 0.019239 | 0.051729 | 0.000286 |
| 2187 | 0 | 0.482735 | 0.482154 | 0.486018 | 0.481565 |
| 2187 | 4 | 0.076306 | 0.076006 | 0.078485 | 0.075212 |
| 2187 | 11 | 0.016017 | 0.014339 | 0.025475 | 0.011240 |
| 2187 | 18 | 0.003106 | 0.002695 | 0.007616 | 0.000286 |

## V7.1 · public index

| partition | K | s | address overhead (bits) | slope per extra bit/pivot | maximum algebra error |
|---|---:|---:|---:|---:|---:|
| [3] | 1.01 | 2 | 11 | -2.0432 | 6.7e-16 |
| [3] | 2.0 | 2 | 11 | -2.0039 | 6.7e-16 |
| [3] | 4.0 | 2 | 11 | -2.0140 | 1.8e-15 |
| [4] | 1.01 | 3 | 23 | -2.0266 | 8.9e-16 |
| [4] | 2.0 | 3 | 23 | -2.0852 | 1.1e-15 |
| [4] | 4.0 | 3 | 23 | -2.0423 | 1.3e-15 |
| [2, 1, 3] | 1.01 | 3 | 14 | -2.0887 | 6.7e-16 |
| [2, 1, 3] | 2.0 | 3 | 14 | -2.0526 | 8.9e-16 |
| [2, 1, 3] | 4.0 | 3 | 14 | -2.0157 | 1.8e-15 |
| [1, 1, 1] | 1.01 | 0 | 0 | — | 2.2e-16 |
| [1, 1, 1] | 2.0 | 0 | 0 | — | 4.4e-16 |
| [1, 1, 1] | 4.0 | 0 | 0 | — | 8.9e-16 |

Slope in target range for 9/9. Range -2.0887 to -2.0039.

## V7.2 · equal rotation-index bits, median excess and paired wins

| knowledge | bits | pivot | Givens | refined | pivot beats Givens | pivot beats refined |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 32 | 0.000125771 | 0.000130345 | 1.13809e-05 | 68/128 | 13/128 |
| oracle | 44 | 5.53328e-07 | 7.50773e-06 | 7.35844e-07 | 116/128 | 71/128 |
| oracle | 56 | 2.04945e-09 | 5.46127e-07 | 5.4765e-08 | 127/128 | 120/128 |
| oracle | 68 | 8.37108e-12 | 3.2453e-08 | 3.54862e-09 | 128/128 | 127/128 |
| sample | 32 | 0.00749137 | 0.00789708 | 0.00731978 | 63/128 | 60/128 |
| sample | 44 | 0.00750697 | 0.00753563 | 0.00751242 | 69/128 | 62/128 |
| sample | 56 | 0.00748383 | 0.00746359 | 0.00748822 | 59/128 | 67/128 |
| sample | 68 | 0.00748626 | 0.00747942 | 0.00748508 | 66/128 | 64/128 |

## V7.3 · packed rotations and finite weights

Trace within five estimated SE for 24/24. Largest ratio 1.378. No out-of-range codes for either guarded mode.

| bits | bytes/matrix | mode | median pivot MSE | median Givens MSE | pivot wins |
|---|---:|---|---:|---:|---:|
| 3 | 774743 | dither | 0.127068 | 0.126893 | 3/6 |
| 3 | 774743 | fixed | 0.122445 | 0.122684 | 3/6 |
| 3 | 774743 | absmax | 0.015667 | 0.015442 | 1/6 |
| 4 | 885335 | dither | 0.009417 | 0.009457 | 1/6 |
| 4 | 885335 | fixed | 0.009327 | 0.009283 | 2/6 |
| 4 | 885335 | absmax | 0.002838 | 0.002855 | 2/6 |

Guarded dither costs more MSE than absmax on 24/24, median ratio 5.384.

## V7.4 · coordinate bound

Trace within five estimated SE for 24/24, maximum ratio 1.801.

| bits | lower than original guard | median reduction | median ratio to absmax |
|---|---:|---:|---:|
| 3 | 12/12 | 82.981% | 1.3927 |
| 4 | 12/12 | 60.552% | 1.3019 |
| both | 24/24 | 71.455% | 1.3271 |

## real · smol · group 128

| method | bits | bytes | tiny | wiki |
|---|---:|---:|---:|---:|
| fp | FP | — | 43.5630 | 54.3730 |
| Tyler2 | 3 | 41612040 | 415.8588 | 1001.8657 |
| raw01 | 3 | 41612040 | 2967.5663 | 4941.7266 |
| raw10 | 3 | 41612040 | 603.1271 | 1230.6453 |
| raw100 | 3 | 41612040 | 766.9633 | 1286.0459 |
| signCov | 3 | 41612040 | 519.3064 | 1258.4196 |
| spike | 3 | 41612040 | 719.4398 | 1070.4183 |
| sqrtCov | 3 | 41612040 | 472.6775 | 983.9153 |
| Tyler2 | 4 | 54883080 | 58.2523 | 79.4848 |
| raw01 | 4 | 54883080 | 67.7793 | 96.9317 |
| raw10 | 4 | 54883080 | 63.1337 | 86.7150 |
| raw100 | 4 | 54883080 | 65.9557 | 87.9789 |
| signCov | 4 | 54883080 | 56.7657 | 80.0887 |
| sqrtCov | 4 | 54883080 | 56.5010 | 84.6552 |

## smol · smol · group 32

| method | bits | bytes | alice | frank | wiki |
|---|---:|---:|---:|---:|---:|
| fp | FP | — | 14.9185 | 30.4155 | — |
| Tyler2 | 3 | 49768200 | 20.6282 | 47.4238 | 56.3336 |
| raw01 | 3 | 49768200 | 25.5188 | 55.3952 | — |
| raw10 | 3 | 49768200 | 23.5596 | 50.1363 | 66.3200 |
| raw100 | 3 | 49768200 | 23.9285 | 53.1415 | — |
| signCov | 3 | 49768200 | 22.2112 | 45.1896 | 56.7285 |
| sqrtCov | 3 | 49768200 | 22.2664 | 45.8819 | — |
| Tyler2 | 4 | 63039240 | 16.9222 | 34.3518 | — |
| raw10 | 4 | 63039240 | 17.1370 | 35.2562 | — |
| raw100 | 4 | 63039240 | 17.2808 | 35.2265 | — |
| sqrtCov | 4 | 63039240 | 17.1950 | 34.6082 | — |

## qwen · qwen · group 32

| method | bits | bytes | alice | frank | wiki |
|---|---:|---:|---:|---:|---:|
| fp | FP | — | 22.1075 | 38.6037 | — |
| Tyler2 | 3 | 167732640 | 29.8090 | 48.7531 | 43.3086 |
| raw01 | 3 | 167732640 | 34.6752 | 52.7767 | — |
| raw10 | 3 | 167732640 | 29.6337 | 50.9218 | 42.7334 |
| raw100 | 3 | 167732640 | 30.4490 | 48.8967 | — |
| signCov | 3 | 167732640 | 31.3227 | 50.8913 | 43.8317 |

## Paired differences

Negative ΔNLL favors the first method. Positive reduction favors it. LOO counts negative means after leaving out one sequence at a time. No independence or population confidence claim.

| run | corpus | bits | method | control | ΔNLL | PPL reduction | sequences won | LOO |
|---|---|---:|---|---|---:|---:|---:|---:|
| Smol-G128 | tiny | 3 | Tyler2 | raw10 | -0.371782 | +31.05% | 8/8 | 8/8 |
| Smol-G128 | wiki | 3 | Tyler2 | raw10 | -0.205675 | +18.59% | 6/8 | 8/8 |
| Smol-G128 | tiny | 4 | Tyler2 | raw10 | -0.080470 | +7.73% | 8/8 | 8/8 |
| Smol-G128 | wiki | 4 | Tyler2 | raw10 | -0.087060 | +8.34% | 7/8 | 8/8 |
| Smol-G128 | tiny | 3 | Tyler2 | raw100 | -0.612093 | +45.78% | 8/8 | 8/8 |
| Smol-G128 | wiki | 3 | Tyler2 | raw100 | -0.249708 | +22.10% | 7/8 | 8/8 |
| Smol-G128 | tiny | 4 | Tyler2 | raw100 | -0.124199 | +11.68% | 7/8 | 8/8 |
| Smol-G128 | wiki | 4 | Tyler2 | raw100 | -0.101531 | +9.65% | 7/8 | 8/8 |
| Smol-G128 | tiny | 3 | Tyler2 | raw01 | -1.965152 | +85.99% | 8/8 | 8/8 |
| Smol-G128 | wiki | 3 | Tyler2 | raw01 | -1.595851 | +79.73% | 8/8 | 8/8 |
| Smol-G128 | tiny | 4 | Tyler2 | raw01 | -0.151472 | +14.06% | 8/8 | 8/8 |
| Smol-G128 | wiki | 4 | Tyler2 | raw01 | -0.198440 | +18.00% | 8/8 | 8/8 |
| Smol-G128 | tiny | 3 | Tyler2 | signCov | -0.222148 | +19.92% | 6/8 | 8/8 |
| Smol-G128 | wiki | 3 | Tyler2 | signCov | -0.227993 | +20.39% | 7/8 | 8/8 |
| Smol-G128 | tiny | 4 | Tyler2 | signCov | +0.025852 | -2.62% | 2/8 | 0/8 |
| Smol-G128 | wiki | 4 | Tyler2 | signCov | -0.007568 | +0.75% | 4/8 | 7/8 |
| Smol-G128 | tiny | 3 | Tyler2 | sqrtCov | -0.128068 | +12.02% | 7/8 | 8/8 |
| Smol-G128 | wiki | 3 | Tyler2 | sqrtCov | +0.018079 | -1.82% | 3/8 | 4/8 |
| Smol-G128 | tiny | 4 | Tyler2 | sqrtCov | +0.030526 | -3.10% | 2/8 | 0/8 |
| Smol-G128 | wiki | 4 | Tyler2 | sqrtCov | -0.063020 | +6.11% | 7/8 | 8/8 |
| Smol-G128 | tiny | 3 | Tyler2 | spike | -0.548127 | +42.20% | 8/8 | 8/8 |
| Smol-G128 | wiki | 3 | Tyler2 | spike | -0.066186 | +6.40% | 6/8 | 8/8 |
| smol | alice | 3 | Tyler2 | raw10 | -0.132876 | +12.44% | 7/8 | 8/8 |
| smol | frank | 3 | Tyler2 | raw10 | -0.055622 | +5.41% | 5/8 | 8/8 |
| qwen | alice | 3 | Tyler2 | raw10 | +0.005898 | -0.59% | 4/8 | 3/8 |
| qwen | frank | 3 | Tyler2 | raw10 | -0.043522 | +4.26% | 6/8 | 8/8 |
| smol | alice | 3 | Tyler2 | raw100 | -0.148410 | +13.79% | 8/8 | 8/8 |
| smol | frank | 3 | Tyler2 | raw100 | -0.113833 | +10.76% | 7/8 | 8/8 |
| qwen | alice | 3 | Tyler2 | raw100 | -0.021242 | +2.10% | 5/8 | 8/8 |
| qwen | frank | 3 | Tyler2 | raw100 | -0.002941 | +0.29% | 4/8 | 5/8 |
| smol | alice | 3 | Tyler2 | raw01 | -0.212758 | +19.16% | 8/8 | 8/8 |
| smol | frank | 3 | Tyler2 | raw01 | -0.155368 | +14.39% | 8/8 | 8/8 |
| qwen | alice | 3 | Tyler2 | raw01 | -0.151213 | +14.03% | 8/8 | 8/8 |
| qwen | frank | 3 | Tyler2 | raw01 | -0.079300 | +7.62% | 7/8 | 8/8 |
| smol | alice | 3 | Tyler2 | signCov | -0.073938 | +7.13% | 7/8 | 8/8 |
| smol | frank | 3 | Tyler2 | signCov | +0.048256 | -4.94% | 1/8 | 0/8 |
| qwen | alice | 3 | Tyler2 | signCov | -0.049532 | +4.83% | 7/8 | 8/8 |
| qwen | frank | 3 | Tyler2 | signCov | -0.042923 | +4.20% | 6/8 | 8/8 |
| smol | alice | 4 | Tyler2 | raw10 | -0.012610 | +1.25% | 6/8 | 8/8 |
| smol | frank | 4 | Tyler2 | raw10 | -0.025985 | +2.57% | 6/8 | 8/8 |
| smol | alice | 4 | Tyler2 | raw100 | -0.020971 | +2.08% | 4/8 | 8/8 |
| smol | frank | 4 | Tyler2 | raw100 | -0.025143 | +2.48% | 6/8 | 8/8 |
| smol | alice | 4 | Tyler2 | sqrtCov | -0.015991 | +1.59% | 6/8 | 8/8 |
| smol | frank | 4 | Tyler2 | sqrtCov | -0.007436 | +0.74% | 5/8 | 8/8 |
| smol | wiki | 3 | Tyler2 | raw10 | -0.163200 | +15.06% | 8/8 | 8/8 |
| qwen | wiki | 3 | Tyler2 | raw10 | +0.013371 | -1.35% | 4/8 | 0/8 |
| smol | wiki | 3 | Tyler2 | signCov | -0.006985 | +0.70% | 5/8 | 5/8 |
| qwen | wiki | 3 | Tyler2 | signCov | -0.012007 | +1.19% | 5/8 | 7/8 |
| smol | alice | 3 | signCov | raw10 | -0.058938 | +5.72% | 6/8 | 8/8 |
| smol | frank | 3 | signCov | raw10 | -0.103878 | +9.87% | 6/8 | 8/8 |
| smol | wiki | 3 | signCov | raw10 | -0.156215 | +14.46% | 8/8 | 8/8 |
| qwen | alice | 3 | signCov | raw10 | +0.055430 | -5.70% | 1/8 | 0/8 |
| qwen | frank | 3 | signCov | raw10 | -0.000599 | +0.06% | 5/8 | 4/8 |
| qwen | wiki | 3 | signCov | raw10 | +0.025378 | -2.57% | 5/8 | 1/8 |

## Wins and within-model mean ΔNLL

- Tyler2 vs raw10, tiny,wiki, W3/4 · 4/4 · Smol-G128 -0.186247
- Tyler2 vs raw100, tiny,wiki, W3/4 · 4/4 · Smol-G128 -0.271883
- Tyler2 vs raw01, tiny,wiki, W3/4 · 4/4 · Smol-G128 -0.977729
- Tyler2 vs signCov, tiny,wiki, W3/4 · 3/4 · Smol-G128 -0.107964
- Tyler2 vs sqrtCov, tiny,wiki, W3/4 · 2/4 · Smol-G128 -0.035621
- Tyler2 vs spike, tiny,wiki, W3 · 2/2 · Smol-G128 -0.307156
- Tyler2 vs raw10, alice,frank, W3 · 3/4 · smol -0.094249, qwen -0.018812
- Tyler2 vs raw100, alice,frank, W3 · 4/4 · smol -0.131122, qwen -0.012092
- Tyler2 vs raw01, alice,frank, W3 · 4/4 · smol -0.184063, qwen -0.115256
- Tyler2 vs signCov, alice,frank, W3 · 3/4 · smol -0.012841, qwen -0.046227
- Tyler2 vs raw10, alice,frank, W4 · 2/2 · smol -0.019298
- Tyler2 vs raw100, alice,frank, W4 · 2/2 · smol -0.023057
- Tyler2 vs sqrtCov, alice,frank, W4 · 2/2 · smol -0.011713
- Tyler2 vs raw10, wiki, W3 · 1/2 · smol -0.163200, qwen +0.013371
- Tyler2 vs signCov, wiki, W3 · 2/2 · smol -0.006985, qwen -0.012007
- signCov vs raw10, alice,frank,wiki, W3 · 4/6 · smol -0.106344, qwen +0.026736
