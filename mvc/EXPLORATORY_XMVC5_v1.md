# X-mvc-5: start noise and relax by network, training length and guidance (Dev-S100, exploratory)

Computed 18 Dec 2026, 06:03 by `mvc/analysis/analyze_xmvc5.py`. Dev only, exploratory, decided after the test results were known. Estimates with 95 % intervals; no test, no decision, no adjustment for the number of comparisons, and no setting is chosen from them.

Run names are network, settings and variant. p60: the pilot network after its 60k steps; m20 to m200: mvc_v1's network after 20k to 200k steps. The two differ in size, training data, batch, learning-rate schedule and the distribution of the flow time, which these runs cannot tell apart. v1: mvc_v1's settings (CFG 1.0, SNG 1.0, relax 0.15 twice); pl: the pilot's (CFG 0.7, no SNG, no relax). t0 to t1: temperature 0 to 1; t0_norelax: without relax; n1 to n32: Euler steps (16 elsewhere); nospk: the speaker vectors set to zero; mean2 to mean8: the average of so many samples at temperature 1, before relax and decoding. m200_v1_t0 is mvc_v1.

## Runs that repeat an earlier Dev run

| run | earlier run | identical audio | smallest SNR of the others (dB) | largest difference in UTMOS | in SIM | in SIM_src | pairs with another WER |
|---|---|---|---|---|---|---|---|
| m200_v1_t0 | r2_1/r2_1_c1_w1 | 100 of 100 | – | 0.0000 | 0.0000 | 0.0000 | 0 |
| m100_v1_t0 | e4/r1k100_w1_ns1.0 | 100 of 100 | – | 0.0000 | 0.0000 | 0.0000 | 0 |
| m150_v1_t0 | e5/r1k150_w1_ns1.0 | 100 of 100 | – | 0.0000 | 0.0000 | 0.0000 | 0 |
| p60_pl_t1 | p6sweep/V_base | 100 of 100 | – | 0.0000 | 0.0000 | 0.0000 | 0 |
| p60_pl_t0 | p8/T0_w0.7 | 100 of 100 | – | 0.0000 | 0.0000 | 0.0000 | 0 |

Averages of one sample against the plain runs: p60_pl_mean1 100 of 100 identical; p60_pl_first_t0 100 of 100 identical; m200_v1_mean1 100 of 100 identical; m200_v1_first_t0 100 of 100 identical.

## Levels

| run | WER (points) | SIM | UTMOS | DNSMOS overall | DNSMOS P.808 | ECAPA SIM | NL same gender | NL cross gender | HNR (dB) | Level over the source (dB) |
|---|---|---|---|---|---|---|---|---|---|---|
| p60_v1_t0 | 7.02 | 0.837 | 3.491 | 3.213 | 3.688 | 0.407 | -0.102 | -0.116 | 10.9 | -1.1 |
| p60_v1_t1 | 5.85 | 0.830 | 2.432 | 2.599 | 3.353 | 0.384 | -0.073 | -0.090 | 5.6 | 4.3 |
| p60_v1_t0_norelax | 6.14 | 0.838 | 3.307 | 3.130 | 3.685 | 0.417 | -0.097 | -0.116 | 9.9 | -1.2 |
| m20_v1_t0 | 3.51 | 0.891 | 3.507 | 3.345 | 3.871 | 0.332 | 0.018 | 0.013 | 10.8 | -7.7 |
| m20_v1_t1 | 23.39 | 0.790 | 1.531 | 2.169 | 3.061 | 0.206 | -0.036 | 0.005 | 3.7 | -0.9 |
| m20_v1_t0_norelax | 4.68 | 0.893 | 3.356 | 3.304 | 3.843 | 0.340 | 0.021 | 0.018 | 9.7 | -7.6 |
| m60_v1_t0 | 2.63 | 0.900 | 3.616 | 3.295 | 3.797 | 0.487 | -0.029 | -0.017 | 11.2 | -5.4 |
| m60_v1_t1 | 4.39 | 0.902 | 3.192 | 3.024 | 3.680 | 0.497 | -0.009 | 0.001 | 9.7 | 2.6 |
| m60_v1_t0_norelax | 3.22 | 0.900 | 3.551 | 3.277 | 3.809 | 0.495 | -0.031 | -0.014 | 10.6 | -5.3 |
| m100_v1_t0 | 2.63 | 0.903 | 3.638 | 3.294 | 3.801 | 0.489 | -0.024 | -0.007 | 11.3 | -6.5 |
| m100_v1_t1 | 2.63 | 0.906 | 3.294 | 3.103 | 3.711 | 0.504 | -0.008 | 0.009 | 10.3 | 3.0 |
| m100_v1_t0_norelax | 2.05 | 0.902 | 3.616 | 3.290 | 3.810 | 0.497 | -0.024 | -0.008 | 10.9 | -6.4 |
| m150_v1_t0 | 2.34 | 0.908 | 3.792 | 3.322 | 3.820 | 0.495 | -0.010 | 0.002 | 12.0 | -7.0 |
| m150_v1_t1 | 2.05 | 0.907 | 3.494 | 3.152 | 3.721 | 0.510 | 0.002 | 0.016 | 11.1 | 3.2 |
| m150_v1_t0_norelax | 1.46 | 0.909 | 3.791 | 3.324 | 3.836 | 0.501 | -0.010 | 0.001 | 11.5 | -6.9 |
| m200_v1_t0 | 1.46 | 0.909 | 3.887 | 3.327 | 3.830 | 0.488 | -0.003 | 0.019 | 12.3 | -7.2 |
| m200_v1_t1 | 1.75 | 0.908 | 3.631 | 3.172 | 3.745 | 0.507 | 0.004 | 0.019 | 11.6 | 3.5 |
| m200_v1_t0_norelax | 1.75 | 0.909 | 3.888 | 3.334 | 3.850 | 0.495 | -0.003 | 0.018 | 11.8 | -7.2 |
| p60_pl_t0 | 5.26 | 0.852 | 3.521 | 3.193 | 3.730 | 0.380 | -0.021 | -0.014 | 9.9 | -2.5 |
| p60_pl_t1 | 4.39 | 0.837 | 2.485 | 2.558 | 3.309 | 0.352 | 0.005 | 0.014 | 5.0 | 3.2 |
| m60_pl_t0 | 2.92 | 0.906 | 3.607 | 3.309 | 3.814 | 0.462 | 0.049 | 0.060 | 10.5 | -7.4 |
| m60_pl_t1 | 3.51 | 0.904 | 3.251 | 3.071 | 3.681 | 0.462 | 0.064 | 0.089 | 9.6 | 1.7 |
| m200_pl_t0 | 1.46 | 0.901 | 3.783 | 3.339 | 3.855 | 0.430 | 0.061 | 0.082 | 11.3 | -9.5 |
| m200_pl_t1 | 1.75 | 0.897 | 3.691 | 3.207 | 3.750 | 0.456 | 0.071 | 0.093 | 11.6 | 2.5 |
| m200_v1_t02 | 3.80 | 0.908 | 3.978 | 3.308 | 3.817 | 0.501 | -0.008 | 0.018 | 12.9 | -5.6 |
| m200_v1_t04 | 2.34 | 0.909 | 3.975 | 3.293 | 3.811 | 0.511 | -0.003 | 0.013 | 13.2 | -3.2 |
| m200_v1_t06 | 1.75 | 0.909 | 3.938 | 3.265 | 3.786 | 0.515 | -0.005 | 0.011 | 13.0 | -0.8 |
| m200_v1_t08 | 2.05 | 0.910 | 3.835 | 3.226 | 3.770 | 0.513 | -0.002 | 0.017 | 12.5 | 1.4 |
| m200_v1_n1 | 2.92 | 0.886 | 2.380 | 2.807 | 3.101 | 0.334 | -0.013 | 0.042 | 9.0 | 1.9 |
| m200_v1_n2 | 2.92 | 0.899 | 3.575 | 3.263 | 3.724 | 0.454 | -0.004 | 0.020 | 10.1 | -1.9 |
| m200_v1_n4 | 2.34 | 0.903 | 3.687 | 3.305 | 3.806 | 0.469 | -0.008 | 0.016 | 10.6 | -6.3 |
| m200_v1_n8 | 2.05 | 0.906 | 3.770 | 3.320 | 3.829 | 0.480 | -0.006 | 0.022 | 11.6 | -7.3 |
| m200_v1_n32 | 2.05 | 0.910 | 3.926 | 3.327 | 3.832 | 0.493 | -0.004 | 0.019 | 12.7 | -7.1 |
| m200_v1_nospk | 1.46 | 0.900 | 3.897 | 3.329 | 3.835 | 0.445 | 0.007 | 0.013 | 12.4 | -8.0 |
| p60_pl_mean2 | 4.09 | 0.850 | 2.752 | 2.747 | 3.487 | 0.373 | -0.002 | 0.007 | 4.7 | 2.6 |
| p60_pl_mean4 | 4.68 | 0.853 | 3.021 | 2.951 | 3.589 | 0.369 | -0.020 | -0.011 | 5.2 | 2.2 |
| p60_pl_mean8 | 4.09 | 0.855 | 3.139 | 3.063 | 3.647 | 0.379 | -0.017 | -0.012 | 6.0 | 2.1 |
| m200_v1_mean2 | 2.05 | 0.907 | 3.514 | 3.195 | 3.757 | 0.479 | -0.008 | 0.015 | 9.9 | 2.6 |
| m200_v1_mean4 | 2.63 | 0.901 | 3.623 | 3.250 | 3.744 | 0.461 | -0.020 | 0.000 | 9.7 | 2.3 |
| m200_v1_mean8 | 2.05 | 0.894 | 3.628 | 3.270 | 3.727 | 0.454 | -0.019 | 0.001 | 9.6 | 2.1 |

## Temperature 0 minus temperature 1

| id | difference | UTMOS | DNSMOS overall | DNSMOS P.808 | WER (points) | SIM | ECAPA SIM |
|---|---|---|---|---|---|---|---|
| `temp.p60_v1` | p60_v1_t0 − p60_v1_t1 | +1.059 [+0.951, +1.173] | +0.614 [+0.527, +0.709] | +0.335 [+0.249, +0.423] | +1.17 [-4.23, +7.51] | +0.007 [-0.018, +0.036] | +0.023 [-0.009, +0.057] |
| `temp.m20_v1` | m20_v1_t0 − m20_v1_t1 | +1.976 [+1.878, +2.077] | +1.176 [+1.105, +1.252] | +0.810 [+0.760, +0.864] | -19.88 [-33.93, -7.66] | +0.102 [+0.064, +0.141] | +0.126 [+0.077, +0.171] |
| `temp.m60_v1` | m60_v1_t0 − m60_v1_t1 | +0.425 [+0.301, +0.540] | +0.271 [+0.205, +0.334] | +0.118 [+0.065, +0.173] | -1.75 [-6.42, +0.99] | -0.002 [-0.016, +0.014] | -0.010 [-0.030, +0.012] |
| `temp.m100_v1` | m100_v1_t0 − m100_v1_t1 | +0.344 [+0.234, +0.442] | +0.191 [+0.147, +0.231] | +0.090 [+0.042, +0.144] | +0.00 [-4.31, +3.32] | -0.003 [-0.014, +0.010] | -0.015 [-0.036, +0.007] |
| `temp.m150_v1` | m150_v1_t0 − m150_v1_t1 | +0.298 [+0.216, +0.374] | +0.170 [+0.108, +0.227] | +0.099 [+0.044, +0.152] | +0.29 [-2.34, +2.92] | +0.001 [-0.009, +0.011] | -0.015 [-0.040, +0.012] |
| `temp.m200_v1` | m200_v1_t0 − m200_v1_t1 | +0.256 [+0.159, +0.346] | +0.155 [+0.103, +0.207] | +0.085 [+0.036, +0.132] | -0.29 [-3.96, +3.02] | +0.001 [-0.009, +0.012] | -0.019 [-0.043, +0.005] |
| `temp.p60_pl` | p60_pl_t0 − p60_pl_t1 | +1.035 [+0.900, +1.157] | +0.636 [+0.528, +0.738] | +0.421 [+0.349, +0.489] | +0.88 [-3.23, +7.45] | +0.015 [-0.005, +0.040] | +0.028 [-0.007, +0.063] |
| `temp.m60_pl` | m60_pl_t0 − m60_pl_t1 | +0.357 [+0.269, +0.447] | +0.238 [+0.181, +0.293] | +0.133 [+0.077, +0.194] | -0.58 [-4.08, +2.88] | +0.002 [-0.010, +0.012] | +0.000 [-0.028, +0.029] |
| `temp.m200_pl` | m200_pl_t0 − m200_pl_t1 | +0.091 [-0.007, +0.183] | +0.132 [+0.082, +0.179] | +0.105 [+0.054, +0.160] | -0.29 [-2.86, +1.96] | +0.004 [-0.006, +0.014] | -0.026 [-0.056, +0.003] |

The same comparison with mvc_v1's network and settings on the test sets (X-mvc-2, sign turned): vctk2k: UTMOS +0.148 [+0.081, +0.211], DNSMOS overall +0.144 [+0.128, +0.160]; ltc2k: UTMOS +0.328 [+0.291, +0.365], DNSMOS overall +0.147 [+0.129, +0.165].

## Relax minus none

| id | difference | UTMOS | DNSMOS overall | DNSMOS P.808 | WER (points) | SIM | ECAPA SIM |
|---|---|---|---|---|---|---|---|
| `relax.p60_v1` | p60_v1_t0 − p60_v1_t0_norelax | +0.185 [+0.145, +0.221] | +0.083 [+0.057, +0.117] | +0.003 [-0.021, +0.031] | +0.88 [-1.33, +5.49] | -0.002 [-0.008, +0.003] | -0.010 [-0.016, -0.003] |
| `relax.m20_v1` | m20_v1_t0 − m20_v1_t0_norelax | +0.151 [+0.108, +0.191] | +0.041 [+0.019, +0.063] | +0.028 [-0.001, +0.058] | -1.17 [-5.09, +0.00] | -0.002 [-0.009, +0.003] | -0.008 [-0.019, +0.001] |
| `relax.m60_v1` | m60_v1_t0 − m60_v1_t0_norelax | +0.065 [+0.034, +0.100] | +0.018 [+0.004, +0.032] | -0.011 [-0.025, +0.002] | -0.58 [-3.19, +0.00] | -0.000 [-0.002, +0.002] | -0.008 [-0.014, -0.002] |
| `relax.m100_v1` | m100_v1_t0 − m100_v1_t0_norelax | +0.022 [+0.001, +0.042] | +0.004 [-0.010, +0.019] | -0.009 [-0.025, +0.008] | +0.58 [+0.00, +2.14] | +0.001 [-0.001, +0.003] | -0.008 [-0.014, -0.003] |
| `relax.m150_v1` | m150_v1_t0 − m150_v1_t0_norelax | +0.001 [-0.019, +0.024] | -0.002 [-0.013, +0.009] | -0.016 [-0.032, -0.001] | +0.88 [+0.00, +2.74] | -0.001 [-0.003, +0.002] | -0.006 [-0.012, -0.002] |
| `relax.m200_v1` | m200_v1_t0 − m200_v1_t0_norelax | -0.001 [-0.025, +0.023] | -0.007 [-0.018, +0.002] | -0.020 [-0.035, -0.006] | -0.29 [-1.90, +0.00] | +0.000 [-0.002, +0.002] | -0.008 [-0.012, -0.003] |

On the test sets (X-mvc-2, sign turned): vctk2k: UTMOS +0.000 [-0.011, +0.012], DNSMOS overall -0.008 [-0.011, -0.004]; ltc2k: UTMOS +0.004 [-0.005, +0.013], DNSMOS overall -0.005 [-0.009, -0.002].

## Differences between these effects

| id | what differs | UTMOS | DNSMOS overall | DNSMOS P.808 |
|---|---|---|---|---|
| `temp.network_v1` | temperature: pilot network minus mvc_v1's, mvc_v1's settings | +0.803 [+0.656, +0.957] | +0.459 [+0.363, +0.560] | +0.250 [+0.161, +0.342] |
| `temp.network60_v1` | temperature: the same, both after 60k steps | +0.635 [+0.477, +0.815] | +0.343 [+0.242, +0.458] | +0.217 [+0.124, +0.318] |
| `temp.steps20` | temperature: 20k minus 200k steps, mvc_v1's network | +1.720 [+1.595, +1.859] | +1.021 [+0.926, +1.129] | +0.725 [+0.657, +0.799] |
| `temp.steps60` | temperature: 60k minus 200k steps, mvc_v1's network | +0.169 [+0.014, +0.330] | +0.116 [+0.063, +0.166] | +0.033 [-0.014, +0.074] |
| `temp.steps100` | temperature: 100k minus 200k steps, mvc_v1's network | +0.088 [-0.026, +0.194] | +0.036 [-0.011, +0.081] | +0.005 [-0.035, +0.044] |
| `temp.steps150` | temperature: 150k minus 200k steps, mvc_v1's network | +0.041 [-0.051, +0.134] | +0.015 [-0.029, +0.054] | +0.014 [-0.023, +0.046] |
| `relax.network_v1` | relax: pilot network minus mvc_v1's, mvc_v1's settings | +0.186 [+0.146, +0.220] | +0.091 [+0.064, +0.123] | +0.023 [-0.002, +0.052] |
| `relax.network60_v1` | relax: the same, both after 60k steps | +0.119 [+0.072, +0.164] | +0.065 [+0.041, +0.095] | +0.014 [-0.011, +0.042] |
| `relax.steps20` | relax: 20k minus 200k steps, mvc_v1's network | +0.152 [+0.103, +0.198] | +0.048 [+0.026, +0.073] | +0.049 [+0.017, +0.081] |
| `relax.steps60` | relax: 60k minus 200k steps, mvc_v1's network | +0.067 [+0.033, +0.100] | +0.025 [+0.011, +0.040] | +0.009 [-0.009, +0.026] |
| `relax.steps100` | relax: 100k minus 200k steps, mvc_v1's network | +0.023 [-0.014, +0.059] | +0.011 [-0.002, +0.025] | +0.011 [-0.009, +0.032] |
| `relax.steps150` | relax: 150k minus 200k steps, mvc_v1's network | +0.002 [-0.021, +0.025] | +0.006 [-0.006, +0.017] | +0.004 [-0.015, +0.023] |
| `temp.network_pl` | temperature: pilot network minus mvc_v1's, the pilot's settings | +0.944 [+0.775, +1.107] | +0.504 [+0.401, +0.605] | +0.316 [+0.236, +0.383] |
| `temp.network60_pl` | temperature: the same, both after 60k steps | +0.679 [+0.518, +0.838] | +0.398 [+0.281, +0.521] | +0.288 [+0.215, +0.355] |
| `temp.settings_p60` | temperature: the pilot's settings minus mvc_v1's, pilot network | -0.024 [-0.136, +0.069] | +0.022 [-0.049, +0.090] | +0.086 [+0.014, +0.149] |
| `temp.settings_m200` | temperature: the same, mvc_v1's network | -0.165 [-0.278, -0.061] | -0.023 [-0.060, +0.013] | +0.020 [-0.024, +0.071] |
| `temp.both` | temperature: the pilot comparison minus the tested system | +0.779 [+0.647, +0.927] | +0.481 [+0.378, +0.584] | +0.336 [+0.266, +0.398] |

## Averages of several samples at temperature 1

| id | difference | UTMOS | DNSMOS overall | DNSMOS P.808 | WER (points) | SIM | ECAPA SIM |
|---|---|---|---|---|---|---|---|
| `mean2.p60_pl` | p60_pl_mean2 − p60_pl_t1 | +0.267 [+0.179, +0.354] | +0.189 [+0.101, +0.276] | +0.178 [+0.111, +0.242] | -0.29 [-5.37, +4.74] | +0.013 [-0.008, +0.034] | +0.021 [-0.001, +0.043] |
| `mean4.p60_pl` | p60_pl_mean4 − p60_pl_t1 | +0.536 [+0.412, +0.664] | +0.393 [+0.289, +0.496] | +0.280 [+0.204, +0.346] | +0.29 [-3.29, +4.78] | +0.017 [-0.006, +0.045] | +0.017 [-0.008, +0.039] |
| `mean8.p60_pl` | p60_pl_mean8 − p60_pl_t1 | +0.654 [+0.499, +0.792] | +0.505 [+0.384, +0.618] | +0.338 [+0.264, +0.416] | -0.29 [-5.09, +3.85] | +0.018 [-0.004, +0.045] | +0.027 [-0.002, +0.055] |
| `mean8_t0.p60_pl` | p60_pl_mean8 − p60_pl_t0 | -0.382 [-0.478, -0.290] | -0.130 [-0.172, -0.084] | -0.083 [-0.157, -0.008] | -1.17 [-7.01, +3.19] | +0.003 [-0.012, +0.019] | -0.001 [-0.022, +0.018] |
| `mean2.m200_v1` | m200_v1_mean2 − m200_v1_t1 | -0.117 [-0.211, -0.033] | +0.023 [-0.011, +0.058] | +0.012 [-0.029, +0.056] | +0.29 [-2.50, +2.93] | -0.001 [-0.011, +0.010] | -0.028 [-0.045, -0.010] |
| `mean4.m200_v1` | m200_v1_mean4 − m200_v1_t1 | -0.007 [-0.083, +0.066] | +0.078 [+0.035, +0.118] | -0.001 [-0.053, +0.056] | +0.88 [-2.14, +5.04] | -0.007 [-0.021, +0.006] | -0.046 [-0.069, -0.022] |
| `mean8.m200_v1` | m200_v1_mean8 − m200_v1_t1 | -0.003 [-0.108, +0.102] | +0.099 [+0.059, +0.140] | -0.018 [-0.075, +0.049] | +0.29 [-2.49, +3.89] | -0.014 [-0.030, +0.001] | -0.053 [-0.077, -0.029] |
| `mean8_t0.m200_v1` | m200_v1_mean8 − m200_v1_t0 | -0.259 [-0.364, -0.147] | -0.056 [-0.094, -0.020] | -0.103 [-0.159, -0.047] | +0.58 [-1.75, +2.85] | -0.015 [-0.027, -0.004] | -0.034 [-0.053, -0.013] |

| latent statistic (standardised) | p60_pl | m200_v1 |
|---|---|---|
| `var_t1`, variance between samples, temperature 1 | 0.2465 [0.2407, 0.2520] | 0.1390 [0.1308, 0.1479] |
| `var_t0`, variance between samples, temperature 0 | 0.0003 [0.0003, 0.0003] | 0.0013 [0.0009, 0.0018] |
| `dist2`, squared distance between the two expected outputs | 0.0444 [0.0372, 0.0541] | 0.0416 [0.0390, 0.0442] |
| `time_src`, variance over time, natural source | 0.8403 [0.8129, 0.8660] | 0.8428 [0.8153, 0.8688] |
| `time_t1`, the same, one sample at temperature 1 | 0.9201 [0.8947, 0.9446] | 0.8946 [0.8650, 0.9221] |
| `time_mean`, the same, average of 8 samples | 0.7109 [0.6847, 0.7366] | 0.7768 [0.7486, 0.8046] |
| `time_t0`, the same, temperature 0 | 0.7359 [0.7101, 0.7620] | 0.7434 [0.7173, 0.7684] |
| `smooth_src`, frame-to-frame energy, natural source | 0.5143 [0.4930, 0.5351] | 0.5143 [0.4930, 0.5351] |
| `smooth_t1`, the same, one sample at temperature 1 | 0.5811 [0.5656, 0.5968] | 0.5339 [0.5149, 0.5527] |
| `smooth_mean`, the same, average of 8 samples | 0.4781 [0.4603, 0.4960] | 0.4745 [0.4546, 0.4940] |
| `smooth_t0`, the same, temperature 0 | 0.4640 [0.4472, 0.4819] | 0.4593 [0.4406, 0.4779] |

p60_pl: the expected output at temperature 0 lies 0.211 from that at temperature 1, where the samples spread by 0.497 (temperature 0: 0.017); m200_v1: the expected output at temperature 0 lies 0.204 from that at temperature 1, where the samples spread by 0.373 (temperature 0: 0.036) (root mean squares per latent dimension).

## Other inference settings of mvc_v1

| id | difference | UTMOS | DNSMOS overall | DNSMOS P.808 | WER (points) | SIM | ECAPA SIM |
|---|---|---|---|---|---|---|---|
| `t02.m200_v1` | m200_v1_t02 − m200_v1_t0 | +0.091 [+0.025, +0.169] | -0.019 [-0.040, +0.001] | -0.013 [-0.036, +0.009] | +2.34 [+0.00, +9.12] | -0.002 [-0.007, +0.003] | +0.014 [+0.002, +0.024] |
| `t04.m200_v1` | m200_v1_t04 − m200_v1_t0 | +0.088 [+0.004, +0.183] | -0.034 [-0.065, -0.001] | -0.019 [-0.053, +0.008] | +0.88 [-1.09, +3.04] | -0.000 [-0.007, +0.006] | +0.023 [+0.008, +0.038] |
| `t06.m200_v1` | m200_v1_t06 − m200_v1_t0 | +0.051 [-0.031, +0.140] | -0.062 [-0.095, -0.030] | -0.044 [-0.087, -0.000] | +0.29 [-1.70, +2.63] | -0.000 [-0.009, +0.009] | +0.027 [+0.009, +0.047] |
| `t08.m200_v1` | m200_v1_t08 − m200_v1_t0 | -0.052 [-0.134, +0.046] | -0.100 [-0.139, -0.063] | -0.060 [-0.106, -0.012] | +0.58 [-2.22, +4.10] | +0.001 [-0.008, +0.010] | +0.025 [+0.003, +0.046] |
| `n1.m200_v1` | m200_v1_n1 − m200_v1_t0 | -1.507 [-1.695, -1.286] | -0.519 [-0.636, -0.399] | -0.729 [-0.873, -0.569] | +1.46 [-1.81, +4.52] | -0.024 [-0.043, -0.009] | -0.154 [-0.199, -0.115] |
| `n2.m200_v1` | m200_v1_n2 − m200_v1_t0 | -0.312 [-0.423, -0.209] | -0.064 [-0.095, -0.030] | -0.106 [-0.160, -0.056] | +1.46 [-1.12, +5.57] | -0.010 [-0.019, -0.002] | -0.034 [-0.056, -0.011] |
| `n4.m200_v1` | m200_v1_n4 − m200_v1_t0 | -0.200 [-0.268, -0.133] | -0.021 [-0.047, +0.002] | -0.024 [-0.062, +0.013] | +0.88 [+0.00, +2.74] | -0.006 [-0.013, -0.001] | -0.018 [-0.031, -0.006] |
| `n8.m200_v1` | m200_v1_n8 − m200_v1_t0 | -0.117 [-0.169, -0.065] | -0.006 [-0.019, +0.005] | -0.001 [-0.019, +0.016] | +0.58 [+0.00, +2.02] | -0.003 [-0.006, -0.000] | -0.008 [-0.015, -0.001] |
| `n32.m200_v1` | m200_v1_n32 − m200_v1_t0 | +0.039 [+0.011, +0.069] | +0.000 [-0.009, +0.010] | +0.002 [-0.009, +0.013] | +0.58 [+0.00, +2.02] | +0.000 [-0.002, +0.003] | +0.005 [-0.000, +0.010] |
| `nospk.m200_v1` | m200_v1_nospk − m200_v1_t0 | +0.010 [-0.063, +0.085] | +0.002 [-0.026, +0.027] | +0.005 [-0.016, +0.030] | +0.00 [-1.74, +1.44] | -0.009 [-0.016, -0.003] | -0.043 [-0.059, -0.027] |

## Leakage, harmonics-to-noise ratio and level

| id | difference | NL same gender | NL cross gender | HNR (dB) | Level (dB) |
|---|---|---|---|---|---|
| `temp.p60_v1` | p60_v1_t0 − p60_v1_t1 | -0.028 [-0.062, +0.016] | -0.027 [-0.058, +0.009] | +5.3 [+4.6, +6.0] | -5.4 [-5.9, -4.8] |
| `temp.m20_v1` | m20_v1_t0 − m20_v1_t1 | +0.054 [-0.014, +0.109] | +0.008 [-0.065, +0.081] | +7.1 [+6.5, +7.7] | -6.8 [-7.3, -6.4] |
| `temp.m60_v1` | m60_v1_t0 − m60_v1_t1 | -0.020 [-0.061, +0.017] | -0.018 [-0.052, +0.012] | +1.5 [+0.9, +2.1] | -8.0 [-8.4, -7.5] |
| `temp.m100_v1` | m100_v1_t0 − m100_v1_t1 | -0.016 [-0.050, +0.022] | -0.016 [-0.053, +0.021] | +1.0 [+0.4, +1.6] | -9.4 [-10.0, -8.9] |
| `temp.m150_v1` | m150_v1_t0 − m150_v1_t1 | -0.012 [-0.049, +0.024] | -0.014 [-0.043, +0.016] | +0.9 [+0.3, +1.6] | -10.2 [-10.8, -9.6] |
| `temp.m200_v1` | m200_v1_t0 − m200_v1_t1 | -0.008 [-0.046, +0.028] | +0.000 [-0.024, +0.035] | +0.7 [+0.2, +1.3] | -10.7 [-11.4, -10.1] |
| `temp.p60_pl` | p60_pl_t0 − p60_pl_t1 | -0.026 [-0.058, +0.003] | -0.028 [-0.057, +0.006] | +4.9 [+4.3, +5.6] | -5.7 [-6.2, -5.0] |
| `temp.m60_pl` | m60_pl_t0 − m60_pl_t1 | -0.015 [-0.044, +0.010] | -0.028 [-0.060, +0.000] | +0.8 [+0.4, +1.4] | -9.2 [-9.6, -8.7] |
| `temp.m200_pl` | m200_pl_t0 − m200_pl_t1 | -0.010 [-0.042, +0.018] | -0.011 [-0.035, +0.014] | -0.3 [-0.8, +0.2] | -12.0 [-12.5, -11.4] |
| `relax.p60_v1` | p60_v1_t0 − p60_v1_t0_norelax | -0.005 [-0.011, +0.004] | -0.001 [-0.008, +0.006] | +1.0 [+0.9, +1.1] | +0.1 [+0.1, +0.2] |
| `relax.m20_v1` | m20_v1_t0 − m20_v1_t0_norelax | -0.003 [-0.015, +0.005] | -0.005 [-0.012, +0.004] | +1.1 [+1.0, +1.2] | -0.1 [-0.1, -0.1] |
| `relax.m60_v1` | m60_v1_t0 − m60_v1_t0_norelax | +0.002 [-0.005, +0.007] | -0.003 [-0.009, +0.003] | +0.6 [+0.5, +0.6] | -0.1 [-0.1, -0.0] |
| `relax.m100_v1` | m100_v1_t0 − m100_v1_t0_norelax | -0.000 [-0.007, +0.007] | +0.001 [-0.002, +0.005] | +0.5 [+0.4, +0.5] | -0.1 [-0.1, -0.1] |
| `relax.m150_v1` | m150_v1_t0 − m150_v1_t0_norelax | -0.001 [-0.006, +0.003] | +0.001 [-0.004, +0.006] | +0.5 [+0.4, +0.5] | -0.1 [-0.1, -0.1] |
| `relax.m200_v1` | m200_v1_t0 − m200_v1_t0_norelax | +0.000 [-0.005, +0.006] | +0.002 [-0.003, +0.007] | +0.5 [+0.4, +0.5] | -0.1 [-0.1, -0.1] |
| `mean2.p60_pl` | p60_pl_mean2 − p60_pl_t1 | -0.007 [-0.038, +0.029] | -0.008 [-0.031, +0.013] | -0.3 [-0.6, -0.0] | -0.7 [-1.0, -0.4] |
| `mean4.p60_pl` | p60_pl_mean4 − p60_pl_t1 | -0.025 [-0.056, +0.009] | -0.026 [-0.050, +0.004] | +0.2 [-0.3, +0.7] | -1.0 [-1.4, -0.7] |
| `mean8.p60_pl` | p60_pl_mean8 − p60_pl_t1 | -0.022 [-0.052, +0.016] | -0.027 [-0.057, +0.006] | +1.0 [+0.5, +1.6] | -1.1 [-1.5, -0.7] |
| `mean8_t0.p60_pl` | p60_pl_mean8 − p60_pl_t0 | +0.004 [-0.026, +0.040] | +0.002 [-0.019, +0.022] | -3.9 [-4.5, -3.3] | +4.6 [+4.1, +5.0] |
| `mean2.m200_v1` | m200_v1_mean2 − m200_v1_t1 | -0.012 [-0.035, +0.008] | -0.004 [-0.019, +0.009] | -1.7 [-2.1, -1.3] | -0.8 [-1.1, -0.6] |
| `mean4.m200_v1` | m200_v1_mean4 − m200_v1_t1 | -0.024 [-0.046, -0.006] | -0.019 [-0.039, -0.002] | -1.9 [-2.2, -1.5] | -1.2 [-1.4, -0.9] |
| `mean8.m200_v1` | m200_v1_mean8 − m200_v1_t1 | -0.023 [-0.047, +0.002] | -0.018 [-0.040, +0.001] | -1.9 [-2.3, -1.6] | -1.3 [-1.6, -1.0] |
| `mean8_t0.m200_v1` | m200_v1_mean8 − m200_v1_t0 | -0.016 [-0.045, +0.010] | -0.018 [-0.064, +0.009] | -2.7 [-3.3, -2.1] | +9.4 [+8.8, +10.0] |
| `t02.m200_v1` | m200_v1_t02 − m200_v1_t0 | -0.004 [-0.014, +0.006] | -0.002 [-0.013, +0.007] | +0.6 [+0.4, +0.8] | +1.7 [+1.4, +1.9] |
| `t04.m200_v1` | m200_v1_t04 − m200_v1_t0 | -0.000 [-0.020, +0.019] | -0.007 [-0.020, +0.003] | +0.9 [+0.6, +1.3] | +4.0 [+3.7, +4.4] |
| `t06.m200_v1` | m200_v1_t06 − m200_v1_t0 | -0.002 [-0.030, +0.025] | -0.008 [-0.029, +0.005] | +0.7 [+0.3, +1.1] | +6.4 [+6.0, +6.9] |
| `t08.m200_v1` | m200_v1_t08 − m200_v1_t0 | +0.001 [-0.030, +0.035] | -0.002 [-0.028, +0.015] | +0.2 [-0.4, +0.7] | +8.6 [+8.1, +9.2] |
| `n1.m200_v1` | m200_v1_n1 − m200_v1_t0 | -0.010 [-0.034, +0.018] | +0.022 [-0.037, +0.070] | -3.3 [-4.5, -2.1] | +9.2 [+8.6, +9.8] |
| `n2.m200_v1` | m200_v1_n2 − m200_v1_t0 | -0.001 [-0.024, +0.020] | +0.001 [-0.031, +0.026] | -2.2 [-2.6, -1.8] | +5.3 [+4.9, +5.8] |
| `n4.m200_v1` | m200_v1_n4 − m200_v1_t0 | -0.005 [-0.012, +0.001] | -0.004 [-0.019, +0.008] | -1.7 [-2.0, -1.5] | +0.9 [+0.6, +1.2] |
| `n8.m200_v1` | m200_v1_n8 − m200_v1_t0 | -0.002 [-0.007, +0.002] | +0.003 [-0.005, +0.010] | -0.7 [-0.8, -0.6] | -0.1 [-0.2, +0.0] |
| `n32.m200_v1` | m200_v1_n32 − m200_v1_t0 | -0.001 [-0.006, +0.004] | -0.001 [-0.006, +0.003] | +0.3 [+0.3, +0.4] | +0.2 [+0.1, +0.2] |
| `nospk.m200_v1` | m200_v1_nospk − m200_v1_t0 | +0.011 [+0.000, +0.025] | -0.007 [-0.025, +0.006] | +0.0 [-0.3, +0.3] | -0.7 [-1.1, -0.5] |

## Inputs

- `paper/mimi_vc/results/xmvc5/xmvc5.sha256` d9d7ec6158ed946807981314b205b9c469e403aee2943bf4758dcda78fbb64b4
- `paper/mimi_vc/results/xmvc5/done` 5722c5700d5adcb57ba9e3277182b64146ffb923ade8b7d64df461cec2e14593
- `paper/mimi_vc/results/xmvc5/pairs_s100.jsonl` 4cf260883b187bfe20b61c9caa009a3c307ebfb6e88a4158927a9e664552f0c2
- `paper/mimi_vc/results/xmvc5/cfg/p60_v1_t0.json` 41bbf4a8305c00ab2f2fdb051cb1b2961a269fe2dbf994d22cee250afbb6e96e
- `paper/mimi_vc/results/xmvc5/cfg/p60_v1_t1.json` c41f84b13342d30a22b9a34bdbd26684fe6a504fb1056ea61841400f4a6b7d3b
- `paper/mimi_vc/results/xmvc5/cfg/p60_v1_t0_norelax.json` faf892c486d23ba3a6f3e071a9638c75c5b3f3d96247845d193d8e15d65fc3b5
- `paper/mimi_vc/results/xmvc5/cfg/m20_v1_t0.json` 61091fc5e65fa7fe8b947578fda5300610640232b9a0304df4e7ff743eb8bd95
- `paper/mimi_vc/results/xmvc5/cfg/m20_v1_t1.json` a58fd188c3d67819ef60bfb0d91b1565cbef956c36f9dc3b79a33a2e9230007c
- `paper/mimi_vc/results/xmvc5/cfg/m20_v1_t0_norelax.json` e3c3f74a8a7c7cf81e0ca5b768cc654251e1b30f83115081426f835f8ec93839
- `paper/mimi_vc/results/xmvc5/cfg/m60_v1_t0.json` 2b9edac97f945dcdbdec6ca5bdeca5fa0740298657e5f69a8fc33337dd437f68
- `paper/mimi_vc/results/xmvc5/cfg/m60_v1_t1.json` dd5875ac8b4f83cffd8616267907c039a75844cb97fa49937fdda1e8be21f8c6
- `paper/mimi_vc/results/xmvc5/cfg/m60_v1_t0_norelax.json` deb90c239544a3f0f28eb96476bc1025780a743e07f48f18c9b8b561d0297de0
- `paper/mimi_vc/results/xmvc5/cfg/m100_v1_t0.json` f6c373f2c9a88eb5eb85b61e52a7ffdb3555703f62e7a75e279c6a7eb8e290e5
- `paper/mimi_vc/results/xmvc5/cfg/m100_v1_t1.json` 40adc3c6a8ec49e2bc49bf1cbe84d018e82b0b3179c214e6f74b6d1f919d9580
- `paper/mimi_vc/results/xmvc5/cfg/m100_v1_t0_norelax.json` e74a3996bc96f79775fa6d21bcdf0bc36cf062c9e8565bd0013fc86e0fa080a5
- `paper/mimi_vc/results/xmvc5/cfg/m150_v1_t0.json` 14e96aec916191a0dee0e2a5f243891e49ec5ce69624a6ef658cd17f8cb9b602
- `paper/mimi_vc/results/xmvc5/cfg/m150_v1_t1.json` 3901305a41631627137ef3fd77cc5b646ac0b0fd70d3508ee137bb6c7ad07645
- `paper/mimi_vc/results/xmvc5/cfg/m150_v1_t0_norelax.json` 37ee42b172fba93663cc7a867098c57f236507de939e032e91c91caa8f592b56
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_t0.json` 00184073f7c3caae6551e76f38f2e4d508bbdc844488fd9cb63968b04db0fbbd
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_t1.json` d9304a981c6796eefd4a39b33f94c21ca386733fd59ed4317517d6bf496d7dbf
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_t0_norelax.json` 96907b26d50d10284243e60133b0d80853391cabe94f5de8ae3f1dc38d1a894e
- `paper/mimi_vc/results/xmvc5/cfg/p60_pl_t0.json` 773883035312f4859d29edd091996e7d089da94bce95e33bf8e1b20536c5a082
- `paper/mimi_vc/results/xmvc5/cfg/p60_pl_t1.json` 1d4ab6ae672ad639cd8aeb1d097924b4206cf9d23a5929280b98596805a78cf5
- `paper/mimi_vc/results/xmvc5/cfg/m60_pl_t0.json` 72eeec0c01ff5e86d29f011d4c532134d2d87dceb486b86257cad3b384399896
- `paper/mimi_vc/results/xmvc5/cfg/m60_pl_t1.json` 545cf5c457b2e682be57451d8d8d6f45ded11228cc5823864d05cba916bdd193
- `paper/mimi_vc/results/xmvc5/cfg/m200_pl_t0.json` 79ae32d13623b487bfc22513025d0ebc94e861ef285d7dc4c684a44fdde56091
- `paper/mimi_vc/results/xmvc5/cfg/m200_pl_t1.json` 1f7fdc6975a1a6ebe4dd6e3fde3159f09214b993af488fe5c8f7da7898b56f76
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_t02.json` 7ec761de12a50fee324e7561433f436637aa588b7f58bc8dc89dc2c5d72efd82
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_t04.json` 3a590af440c4753dceef840c47da88227f51e600f9fcbc746e5093bf967496c2
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_t06.json` 4909960f690b1efa3c0b0e347a398bde21ebc68b666616000f4db187f1011156
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_t08.json` aaeed0a3bdfe116d5fab82724ebb2b28016360a8a731ff17aba8e24f84318d64
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_n1.json` 194e5f7bfea2577f1efa4b3ccf47123eb3424e145450545c6f1c57e0172f34a8
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_n2.json` 4ac4bf75ab65486c47ab6be3a6029f4a236a66d7b092eaa4c726abe38a893b81
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_n4.json` 2016672dfe0cd7796555e8e6d628bf6e8460ca6be8742fc5e459bc1f3d22e9db
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_n8.json` 2a17d5946d0a7f6b8ffa3f6319f60c1b4bc27b562c90d9a145db39b36b804654
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_n32.json` 1398cf81885fab1c847c9328f0c142eef81071489e224dfc87af4beab0803c4a
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_nospk.json` 00184073f7c3caae6551e76f38f2e4d508bbdc844488fd9cb63968b04db0fbbd
- `paper/mimi_vc/results/xmvc5/cfg/p60_pl_mean2.json` 1d4ab6ae672ad639cd8aeb1d097924b4206cf9d23a5929280b98596805a78cf5
- `paper/mimi_vc/results/xmvc5/cfg/p60_pl_mean4.json` 1d4ab6ae672ad639cd8aeb1d097924b4206cf9d23a5929280b98596805a78cf5
- `paper/mimi_vc/results/xmvc5/cfg/p60_pl_mean8.json` 1d4ab6ae672ad639cd8aeb1d097924b4206cf9d23a5929280b98596805a78cf5
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_mean2.json` d9304a981c6796eefd4a39b33f94c21ca386733fd59ed4317517d6bf496d7dbf
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_mean4.json` d9304a981c6796eefd4a39b33f94c21ca386733fd59ed4317517d6bf496d7dbf
- `paper/mimi_vc/results/xmvc5/cfg/m200_v1_mean8.json` d9304a981c6796eefd4a39b33f94c21ca386733fd59ed4317517d6bf496d7dbf
- `paper/mimi_vc/results/xmvc5/metrics/dev_30.jsonl` 6df181540e73816835342c90fdfe290018de3a3172d7f82de3f9c9cd07fbad1a
- `paper/mimi_vc/results/xmvc5/metrics/dev_30_src.jsonl` 4af6aef188df445990c40f4092ef357901a0df59f77d2a4ca67d3a8ab8efd4ad
- `paper/mimi_vc/results/xmvc5/ecapa/dev_30.jsonl` 6dbdd535e776daec7e3867859e8bcb74466fe8f9d258eb53d67c1d9075e72075
- `paper/mimi_vc/results/xmvc5/guard/dev_30.jsonl` 036e5262d2a814d5bf585d7f0ac364b1bbf1199acbcc1abd55dc24a9a9e505f6
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_p60_v1_t0.jsonl` 7a00748fafd35ae40fc8c04bd3d59f6754c429ab8c3e9c2c1f3fc5aed115af2e
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_p60_v1_t1.jsonl` ed11230911d3ddfd509b8e7fc27536b92a1856b73c8382fe5173380afa2f2eaa
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_p60_v1_t0_norelax.jsonl` 8a6cfa5936227d5dc707ec73ac46aa3b3b29ad80211aebc93c466b129fa11b09
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m20_v1_t0.jsonl` d622e9fab4bd8bd09ce8e9f5f93f7b8a7db4f107ba2c1127e33d44a548de4fe1
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m20_v1_t1.jsonl` 134423516a2914990044a5bf9424f0315a2eef7dc251ebcc7e681872f5e6d6cf
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m20_v1_t0_norelax.jsonl` f806f9a6c9239aad512a7809b8574dd90920e2beeaf74a8435084e714f9c4131
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m60_v1_t0.jsonl` 015c9a1e33336410b37a87a1e77e543384d1b50181ccddf173d091fecc4eb816
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m60_v1_t1.jsonl` e068d85a2ff1af2e6095dcddba8b33ef407aae9ed279ef3098e6b1858dfcc39f
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m60_v1_t0_norelax.jsonl` a31471622b42650e193e1c2c3129f14a06535e56bb17bc6442b329f8c2cd3ecc
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m100_v1_t0.jsonl` fd31ff805c3b3ce5a9201fe98d4b0624c63326912b59ac267e9fa19c9b4afb00
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m100_v1_t1.jsonl` b89eedfd13283a4e94d85802c727a94b713563f104214d5b789b97989e0f63f3
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m100_v1_t0_norelax.jsonl` f5211cb40f4032e733dae352aebe66d3a50b216ff7efb16286ad133e0eb56316
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m150_v1_t0.jsonl` 4ab1a580a94599628de1d9a341a175f6113999846800dec8d597394caaa6e2e7
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m150_v1_t1.jsonl` 40246f8b156aa8bb28afa382d64b4fa02360a4c679a26b271c4c31159532bd8e
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m150_v1_t0_norelax.jsonl` e0d862cfc7e7c65c2d7ae5d9a43af4db2ad3bf1434e8911d08be596a93d23742
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_t0.jsonl` 112f7cdcc15acefd35bd58ecd8a287d3be93598642b49b08784a3847966372de
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_t1.jsonl` 62e4e03604f7014b651cca13c56503453e27a92c7fff16ab82b477fed5326829
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_t0_norelax.jsonl` 98992e29eb70c032c21ae1ecb0487cfd8e1fbad484251dc8212a3c10280ffe83
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_p60_pl_t0.jsonl` 7700d830555f77f8b59b23979b8aad4fd66effdc6edb801e7405e537147d88e7
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_p60_pl_t1.jsonl` c0742324a254d563ccdca5e6c0c511651336d6aaeb69a5fdb6735bb9748e2a0b
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m60_pl_t0.jsonl` f294910a061419a4dd4140a67d867147ec50646d368996fc6c1c9354cb0ff43b
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m60_pl_t1.jsonl` c78f22c60f9c66f371d36d33594f444804f1b427dcf3a95505d8783f0ac1deb6
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_pl_t0.jsonl` a744e2dbf7e062da969961b51563737d337e0abc16223eecfdefd5a2cedadcb4
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_pl_t1.jsonl` 286b07b0fa217b5f02ca520538828ab70835b2a60cb2565aa0f786181c745515
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_t02.jsonl` 527d7b9cf62ab0f41f92cb059fe2db805c4378c58c1f9cf965c3bf1119440212
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_t04.jsonl` 9224aeaa4cd4bfc0f631717cc9a529527d597d315f72ebf16f14d4f4c22e8bbd
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_t06.jsonl` 741e4a95afee7cd732d57c9cb5552eb8b68a8746ad3d92aad936a87e4c4194c9
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_t08.jsonl` fc411a91b50535a5d0b1e381f026f00bd6b5621a38e0a6d7cd478c3822735abf
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_n1.jsonl` 4799f278ed81a74cf4386780e55781c8d5407984bcaef9ca12642cb3191d5fc8
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_n2.jsonl` bde3f843ce7083b210d16cb981921ad8f655390a28aebc7d9b8420adff7afe04
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_n4.jsonl` 41a15b1f9c7b221c0296d6f4114d9d8d9fc2f8643be4d148f6b6b1a45bc842de
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_n8.jsonl` 6b0f2694dd9496f1ac9ca72c835cc8c37fda7dbcdadbd909caf8f97c8d29727c
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_n32.jsonl` 6fa0a68986f99efd5e32f22f123abfbb71de0a9940b62c884782b3eced014d3f
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_nospk.jsonl` 796b1de2897d76fee4c8243c74f4c010dfcd05ed29e3f36a2f5f4897a122f3aa
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_p60_pl_mean2.jsonl` 3f37a84d40e67c933f7571a706713e38f9d4475ae9bc5469708f09efe9c03ed8
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_p60_pl_mean4.jsonl` 665c32779d4f42636b430c01281f3af8441be5d868a2fc4e046d126a501b6e52
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_p60_pl_mean8.jsonl` 75000ea85fe9bd61602c0ed3f1fd28b41c660228e3cfa8fba649992671aaf13b
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_mean2.jsonl` b310d53ecb1787869742593b271d7872c46bf5813d1a49e366fd63e757d0e980
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_mean4.jsonl` b137c4bd29deb15d441043b9d46a56b1b6d489ee71514863b9672b837a8f7b85
- `paper/mimi_vc/results/xmvc5/dnsmos/dev_30_m200_v1_mean8.jsonl` 9dc66a0536dcce4c5032372ff59f35db2117e9cb2ca1e0b9d56332305582e6bf
- `paper/mimi_vc/results/xmvc5/samples/p60_pl.json` 93a9a7cd5644c32a6aabd61e6f7bb71affda145226b63e06d39ae7de59d70575
- `paper/mimi_vc/results/xmvc5/samples/m200_v1.json` 9393f4eaa382cd9ad5f05bbdc0955fb91864244bd3d9ae7fd08846ddad1c3cf7
- `paper/mimi_vc/results/xmvc5/same.jsonl` 72145a14cd4fd469e469eec8fccf42ec0e274feeb1fab1f2fc7032ebfdaa5e85
- `paper/mimi_vc/results/xmvc5/samples/p60_pl.same.jsonl` 72f46a14a239370f51be6bddad0e7e6297f83339fb0be7d8cc8649ad37cbb518
- `paper/mimi_vc/results/xmvc5/samples/m200_v1.same.jsonl` c03addcb428d6f1a5f7829f21c8c3653a39a4e360d311354fc123d5d7b136d4f
- `paper/mimi_vc/results/r1_meta/pairs/dev.jsonl` abedac9696ec5c486d2b79f2256c955ec566f669df81524bc605fa25188133b9
- `paper/mimi_vc/results/r2/controls_metrics_src.jsonl` 4f11b82e480630697b683ee38c5e76bf30e9a9a231587a9e2d08c78f95262289
- `paper/mimi_vc/results/dev_eval/r2_1/r2_1_c1_w1/metrics/dev_30.jsonl` 1ec7151df10ee6483e027ba09d23cf96d3b907dea0e67168ae28ffc93b3318eb
- `paper/mimi_vc/results/dev_eval/r2_1/r2_1_c1_w1/metrics/dev_30_src.jsonl` a56f1f1783b93d872c13f48a835f5f479b5cc00256eca227bae43546b728aff3
- `paper/mimi_vc/results/dev_eval/e4/r1k100_w1_ns1.0/metrics/dev_30.jsonl` 1b7ff0689021a9d245804f55579dd48f789bfc782b162f2613fd3a65a89ecddd
- `paper/mimi_vc/results/dev_eval/e4/r1k100_w1_ns1.0/metrics/dev_30_src.jsonl` 5d07476e2d3fd3e94939e494662d9220ed550a4bc340c4cb004a2623a2d700f3
- `paper/mimi_vc/results/dev_eval/e5/r1k150_w1_ns1.0/metrics/dev_30.jsonl` 9219394d5811deacc18647301c27d03018b7690d293c178490a5f7608eaf994e
- `paper/mimi_vc/results/dev_eval/e5/r1k150_w1_ns1.0/metrics/dev_30_src.jsonl` 68b81a2740d185d3f7fb277d324101a2d5b8de163371722b138674d66aedbc4d
- `paper/mimi_vc/results/dev_eval/p6sweep/V_base/metrics/dev_30.jsonl` 271cd52c6acbcf8bb715931152d1d32df7745fd3bb563089329e63840a41b563
- `paper/mimi_vc/results/dev_eval/p6sweep/V_base/metrics/dev_30_src.jsonl` 097b4bd2984d1f0938ed8e7998159341f2a40992ac6fa826e68a7642cc81c220
- `paper/mimi_vc/results/dev_eval/p8/T0_w0.7/metrics/dev_30.jsonl` c7ba4afa0b714e6e45f2796d4edd8d66589a1c03d8c04f42404fc480f6ed88a6
- `paper/mimi_vc/results/dev_eval/p8/T0_w0.7/metrics/dev_30_src.jsonl` 54cc92c0b82008f044a70bfdf1d42dccc1a6fbd7bb875aa7bcdd442ff33fb194
- `mvc/EXPLORATORY_XMVC2_v1.json` 0540f85fcd34fbb64fefcfc69d4f385fb5bbd1700e40be4c6b2d6d391bcf4d8f
