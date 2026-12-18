# Exploratory addition X-mvc-7: every system as Mimi tokens, on the test sets

Written 2026-12-18T13:10:59+07:00 by `mvc/analysis/analyze_xmvc7.py` (sha256 5218eabe4ff76acec0c8916597fe554e5a37fd0d7f00ec44aaff712adebf71a6; analyze_mvc.py 9897f7e0e99fc6dbaf09d1ac12cf9b5dbb0b63afc3685741ee74501788a5958c; stats.py a7129260b3c1af19f11cff49d1c4fb0fda9c8da80b70584912e272d2032835d6; analyze_tests.py 03f2bbf76f79338a46c0ad191b59979c6358dd1f6c7aaee908508a927cf2a933). Crossed bootstrap B = 10000, seed 20260928: VCTK-2k independent, LTC-2k linked.

- **Exploratory (§9).** X-mvc-7 was decided on 16 Dec 2026, after the T1 results of mvc_v1 were known (DEVIATIONS_mvc_v1.md, "X-mvc-7"). It is in no hypothesis family of §5.
- **Descriptive only.** Estimates with 95 % CIs; nothing here is a test or a decision.
- **It never replaces or relabels a result of T1.** The numbers of the waveforms and of mvc_v1_q32 are computed from the rows that TEST_RESULTS_mvc_v1.md analysed (same sha256).
- No baseline converted anything again: `<system>_e32` and `<system>_e8` are its T1 outputs, encoded by Mimi and decoded from the tokens of 32 or 8 codebooks. `mvc_v1_q32` (T1) and `mvc_v1_q8` are decoded from the tokens that Mimi's quantiser gives for mvc_v1's own latent. Mimi runs in 32-bit floating point throughout.
- `source_copy` is the source recording, not a conversion: its rows show what the codec costs on natural speech.
- The speech was scored after decoding. No dialogue model has read the tokens.

## vctk2k, 30 s

### Levels (95 % CIs)

| System | capped WER % | SIM | UTMOS | SIM_src | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|---|
| knnvc | 6.23 [4.28, 8.37] | 0.895 [0.872, 0.914] | 3.664 [3.600, 3.731] | 0.736 [0.698, 0.771] | 0.647 [0.624, 0.670] | 3.208 [3.180, 3.235] | 3.695 [3.639, 3.750] |
| freevc | 2.03 [1.16, 3.04] | 0.887 [0.864, 0.907] | 4.001 [3.946, 4.051] | 0.770 [0.732, 0.806] | 0.590 [0.546, 0.635] | 3.180 [3.150, 3.209] | 3.775 [3.721, 3.833] |
| seedvc | 2.59 [1.56, 3.82] | 0.919 [0.909, 0.929] | 3.787 [3.720, 3.850] | 0.741 [0.708, 0.773] | 0.727 [0.712, 0.741] | 3.234 [3.204, 3.263] | 3.731 [3.657, 3.803] |
| facodec | 2.45 [1.50, 3.56] | 0.876 [0.860, 0.892] | 3.628 [3.540, 3.714] | 0.777 [0.744, 0.809] | 0.482 [0.456, 0.509] | 3.235 [3.205, 3.264] | 3.677 [3.620, 3.738] |
| mvc_v1 | 2.51 [1.63, 3.46] | 0.886 [0.871, 0.901] | 3.829 [3.750, 3.902] | 0.707 [0.668, 0.744] | 0.456 [0.426, 0.486] | 3.284 [3.252, 3.316] | 3.793 [3.734, 3.851] |
| source_copy | 0.84 [0.31, 1.49] | 0.677 [0.645, 0.710] | 4.045 [3.965, 4.115] | 0.953 [0.946, 0.959] | 0.121 [0.101, 0.144] | 3.257 [3.229, 3.285] | 3.725 [3.685, 3.766] |
| mvc_v1_q32 | 2.32 [1.43, 3.29] | 0.886 [0.871, 0.900] | 3.852 [3.773, 3.926] | 0.705 [0.666, 0.742] | 0.457 [0.427, 0.487] | 3.293 [3.262, 3.324] | 3.798 [3.741, 3.855] |
| knnvc_e32 | 7.83 [5.65, 10.25] | 0.893 [0.870, 0.913] | 3.622 [3.557, 3.689] | 0.736 [0.699, 0.772] | 0.608 [0.585, 0.633] | 3.147 [3.115, 3.177] | 3.604 [3.548, 3.659] |
| freevc_e32 | 2.16 [1.27, 3.15] | 0.884 [0.860, 0.904] | 3.857 [3.800, 3.911] | 0.775 [0.738, 0.810] | 0.516 [0.471, 0.563] | 3.095 [3.062, 3.128] | 3.655 [3.597, 3.716] |
| seedvc_e32 | 2.58 [1.64, 3.59] | 0.914 [0.904, 0.925] | 3.729 [3.653, 3.800] | 0.741 [0.708, 0.773] | 0.662 [0.645, 0.680] | 3.158 [3.123, 3.192] | 3.659 [3.584, 3.736] |
| facodec_e32 | 2.93 [1.60, 4.62] | 0.868 [0.851, 0.884] | 3.576 [3.495, 3.654] | 0.774 [0.740, 0.807] | 0.428 [0.402, 0.454] | 3.175 [3.146, 3.204] | 3.626 [3.564, 3.689] |
| mvc_v1_e32 | 2.93 [1.88, 4.08] | 0.882 [0.866, 0.897] | 3.627 [3.541, 3.708] | 0.707 [0.668, 0.744] | 0.435 [0.405, 0.465] | 3.179 [3.140, 3.218] | 3.669 [3.599, 3.738] |
| source_copy_e32 | 1.12 [0.46, 1.90] | 0.669 [0.635, 0.704] | 3.929 [3.842, 4.006] | 0.947 [0.938, 0.953] | 0.124 [0.104, 0.145] | 3.183 [3.156, 3.212] | 3.679 [3.629, 3.728] |
| mvc_v1_q8 | 3.47 [2.32, 4.72] | 0.882 [0.868, 0.897] | 3.546 [3.449, 3.636] | 0.706 [0.671, 0.740] | 0.424 [0.394, 0.455] | 3.214 [3.178, 3.251] | 3.719 [3.661, 3.776] |
| knnvc_e8 | 13.82 [10.57, 17.30] | 0.868 [0.844, 0.889] | 3.449 [3.384, 3.517] | 0.730 [0.691, 0.765] | 0.475 [0.449, 0.504] | 3.119 [3.081, 3.155] | 3.526 [3.475, 3.576] |
| freevc_e8 | 5.45 [3.60, 7.69] | 0.868 [0.844, 0.888] | 3.544 [3.479, 3.607] | 0.772 [0.736, 0.805] | 0.394 [0.360, 0.429] | 3.001 [2.962, 3.040] | 3.531 [3.474, 3.592] |
| seedvc_e8 | 4.40 [2.80, 6.16] | 0.901 [0.889, 0.912] | 3.565 [3.477, 3.646] | 0.741 [0.710, 0.771] | 0.535 [0.514, 0.555] | 3.102 [3.059, 3.143] | 3.606 [3.535, 3.678] |
| facodec_e8 | 5.03 [3.37, 6.96] | 0.850 [0.834, 0.866] | 3.445 [3.361, 3.524] | 0.767 [0.733, 0.800] | 0.349 [0.324, 0.373] | 3.141 [3.109, 3.174] | 3.555 [3.492, 3.618] |
| mvc_v1_e8 | 4.54 [3.05, 6.18] | 0.877 [0.861, 0.893] | 3.415 [3.317, 3.506] | 0.708 [0.672, 0.742] | 0.411 [0.383, 0.440] | 3.108 [3.066, 3.149] | 3.593 [3.521, 3.665] |
| source_copy_e8 | 2.80 [1.38, 4.51] | 0.673 [0.636, 0.707] | 3.665 [3.568, 3.755] | 0.928 [0.918, 0.938] | 0.133 [0.114, 0.154] | 3.133 [3.101, 3.166] | 3.603 [3.558, 3.650] |

### Tokens − waveform, paired (95 % CIs)

| Difference | capped WER % | SIM | UTMOS | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|
| mvc_v1_q32 − mvc_v1 | -0.18 [-0.64, 0.15] | -0.000 [-0.001, 0.001] | 0.024 [0.009, 0.039] | 0.001 [-0.002, 0.003] | 0.009 [0.004, 0.014] | 0.005 [-0.000, 0.011] |
| knnvc_e32 − knnvc | 1.60 [0.26, 2.93] | -0.002 [-0.005, 0.001] | -0.042 [-0.056, -0.030] | -0.039 [-0.047, -0.030] | -0.061 [-0.071, -0.051] | -0.091 [-0.109, -0.073] |
| freevc_e32 − freevc | 0.13 [-0.63, 0.90] | -0.004 [-0.008, 0.000] | -0.144 [-0.162, -0.126] | -0.074 [-0.088, -0.060] | -0.085 [-0.097, -0.073] | -0.120 [-0.137, -0.104] |
| seedvc_e32 − seedvc | -0.01 [-0.81, 0.69] | -0.005 [-0.008, -0.002] | -0.058 [-0.085, -0.033] | -0.064 [-0.072, -0.058] | -0.076 [-0.085, -0.067] | -0.072 [-0.091, -0.051] |
| facodec_e32 − facodec | 0.48 [-0.29, 1.49] | -0.009 [-0.012, -0.005] | -0.052 [-0.075, -0.029] | -0.053 [-0.070, -0.039] | -0.059 [-0.070, -0.049] | -0.052 [-0.073, -0.030] |
| mvc_v1_e32 − mvc_v1 | 0.42 [-0.05, 0.95] | -0.004 [-0.007, -0.001] | -0.202 [-0.218, -0.186] | -0.021 [-0.028, -0.014] | -0.105 [-0.116, -0.095] | -0.124 [-0.141, -0.107] |
| source_copy_e32 − source_copy | 0.28 [-0.29, 0.90] | -0.008 [-0.014, -0.002] | -0.116 [-0.138, -0.095] | 0.002 [-0.004, 0.008] | -0.073 [-0.083, -0.064] | -0.046 [-0.070, -0.021] |
| mvc_v1_q8 − mvc_v1 | 0.97 [0.20, 1.76] | -0.004 [-0.008, 0.001] | -0.283 [-0.314, -0.254] | -0.032 [-0.045, -0.020] | -0.070 [-0.079, -0.060] | -0.074 [-0.089, -0.058] |
| knnvc_e8 − knnvc | 7.59 [5.56, 9.84] | -0.027 [-0.037, -0.018] | -0.216 [-0.242, -0.189] | -0.171 [-0.190, -0.152] | -0.089 [-0.106, -0.072] | -0.169 [-0.193, -0.145] |
| freevc_e8 − freevc | 3.42 [2.02, 5.23] | -0.020 [-0.030, -0.009] | -0.456 [-0.501, -0.414] | -0.196 [-0.224, -0.170] | -0.179 [-0.202, -0.156] | -0.244 [-0.267, -0.223] |
| seedvc_e8 − seedvc | 1.81 [0.62, 3.21] | -0.018 [-0.025, -0.011] | -0.222 [-0.270, -0.179] | -0.191 [-0.208, -0.174] | -0.132 [-0.151, -0.115] | -0.125 [-0.144, -0.104] |
| facodec_e8 − facodec | 2.58 [1.27, 4.20] | -0.026 [-0.034, -0.018] | -0.183 [-0.236, -0.133] | -0.133 [-0.154, -0.112] | -0.094 [-0.116, -0.073] | -0.123 [-0.148, -0.098] |
| mvc_v1_e8 − mvc_v1 | 2.03 [0.89, 3.21] | -0.009 [-0.015, -0.002] | -0.414 [-0.448, -0.380] | -0.045 [-0.058, -0.032] | -0.176 [-0.191, -0.161] | -0.200 [-0.220, -0.178] |
| source_copy_e8 − source_copy | 1.96 [0.55, 3.51] | -0.004 [-0.019, 0.011] | -0.380 [-0.422, -0.340] | 0.012 [0.000, 0.024] | -0.123 [-0.143, -0.104] | -0.122 [-0.148, -0.096] |

### mvc_v1's own tokens − the encoded output, paired (95 % CIs)

| Difference | capped WER % | SIM | UTMOS | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|
| mvc_v1_q32 − knnvc_e32 | -5.50 [-7.57, -3.77] | -0.007 [-0.028, 0.011] | 0.230 [0.160, 0.296] | -0.151 [-0.181, -0.125] | 0.145 [0.114, 0.176] | 0.194 [0.147, 0.235] |
| mvc_v1_q32 − freevc_e32 | 0.17 [-0.64, 0.93] | 0.002 [-0.014, 0.018] | -0.005 [-0.074, 0.063] | -0.060 [-0.100, -0.024] | 0.198 [0.166, 0.230] | 0.143 [0.109, 0.177] |
| mvc_v1_q32 − seedvc_e32 | -0.25 [-1.06, 0.51] | -0.029 [-0.037, -0.021] | 0.123 [0.064, 0.185] | -0.205 [-0.228, -0.184] | 0.134 [0.113, 0.155] | 0.139 [0.099, 0.179] |
| mvc_v1_q32 − facodec_e32 | -0.60 [-1.96, 0.46] | 0.018 [0.007, 0.030] | 0.277 [0.203, 0.351] | 0.029 [-0.000, 0.058] | 0.117 [0.089, 0.147] | 0.173 [0.137, 0.206] |
| mvc_v1_q32 − mvc_v1_e32 | -0.60 [-1.24, -0.08] | 0.004 [0.001, 0.007] | 0.225 [0.206, 0.246] | 0.022 [0.016, 0.028] | 0.114 [0.103, 0.126] | 0.130 [0.111, 0.148] |
| mvc_v1_q8 − knnvc_e8 | -10.35 [-13.54, -7.55] | 0.015 [-0.004, 0.033] | 0.097 [0.007, 0.179] | -0.051 [-0.081, -0.024] | 0.095 [0.057, 0.131] | 0.193 [0.143, 0.235] |
| mvc_v1_q8 − freevc_e8 | -1.97 [-3.85, -0.40] | 0.015 [-0.002, 0.031] | 0.001 [-0.085, 0.082] | 0.030 [-0.001, 0.057] | 0.213 [0.178, 0.250] | 0.188 [0.150, 0.225] |
| mvc_v1_q8 − seedvc_e8 | -0.92 [-2.50, 0.46] | -0.019 [-0.026, -0.011] | -0.019 [-0.086, 0.051] | -0.111 [-0.132, -0.091] | 0.112 [0.088, 0.137] | 0.113 [0.072, 0.154] |
| mvc_v1_q8 − facodec_e8 | -1.55 [-3.36, -0.06] | 0.032 [0.020, 0.044] | 0.101 [0.023, 0.177] | 0.075 [0.047, 0.105] | 0.073 [0.044, 0.104] | 0.165 [0.128, 0.198] |
| mvc_v1_q8 − mvc_v1_e8 | -1.06 [-2.32, 0.10] | 0.005 [0.001, 0.010] | 0.131 [0.109, 0.155] | 0.013 [0.006, 0.019] | 0.107 [0.093, 0.121] | 0.126 [0.102, 0.149] |

Pairs: 1020 for WER, 2000 for the other measures.

## ltc2k, 30 s

### Levels (95 % CIs)

| System | capped WER % | SIM | UTMOS | SIM_src | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|---|
| knnvc | 3.79 [3.04, 4.62] | 0.929 [0.919, 0.939] | 3.837 [3.790, 3.884] | 0.735 [0.706, 0.765] | 0.665 [0.643, 0.686] | 3.353 [3.329, 3.377] | 3.958 [3.918, 3.996] |
| freevc | 2.53 [1.91, 3.24] | 0.897 [0.879, 0.914] | 4.019 [3.966, 4.070] | 0.758 [0.732, 0.786] | 0.475 [0.448, 0.501] | 3.315 [3.295, 3.335] | 3.916 [3.881, 3.948] |
| seedvc | 2.50 [1.87, 3.21] | 0.946 [0.936, 0.956] | 4.072 [4.030, 4.111] | 0.748 [0.720, 0.778] | 0.743 [0.722, 0.764] | 3.345 [3.324, 3.366] | 3.973 [3.930, 4.015] |
| facodec | 2.14 [1.58, 2.74] | 0.910 [0.893, 0.927] | 3.580 [3.515, 3.648] | 0.780 [0.755, 0.806] | 0.569 [0.550, 0.588] | 3.323 [3.299, 3.346] | 3.895 [3.853, 3.938] |
| mvc_v1 | 2.37 [1.78, 3.03] | 0.928 [0.917, 0.940] | 4.027 [3.973, 4.079] | 0.691 [0.661, 0.724] | 0.631 [0.610, 0.652] | 3.314 [3.284, 3.343] | 3.865 [3.811, 3.915] |
| source_copy | 1.66 [1.07, 2.29] | 0.696 [0.661, 0.733] | 4.249 [4.206, 4.288] | 0.957 [0.941, 0.967] | 0.229 [0.211, 0.249] | 3.322 [3.295, 3.350] | 3.880 [3.830, 3.929] |
| mvc_v1_q32 | 2.31 [1.75, 2.96] | 0.928 [0.916, 0.939] | 4.041 [3.992, 4.089] | 0.687 [0.656, 0.720] | 0.628 [0.607, 0.650] | 3.338 [3.309, 3.366] | 3.869 [3.817, 3.918] |
| knnvc_e32 | 4.67 [3.83, 5.57] | 0.929 [0.919, 0.938] | 3.783 [3.734, 3.833] | 0.738 [0.709, 0.768] | 0.651 [0.628, 0.674] | 3.312 [3.287, 3.338] | 3.834 [3.794, 3.872] |
| freevc_e32 | 2.93 [2.29, 3.63] | 0.902 [0.883, 0.918] | 3.917 [3.865, 3.966] | 0.766 [0.740, 0.794] | 0.471 [0.444, 0.498] | 3.266 [3.243, 3.289] | 3.844 [3.800, 3.885] |
| seedvc_e32 | 2.69 [2.02, 3.41] | 0.946 [0.936, 0.955] | 4.035 [3.984, 4.083] | 0.749 [0.720, 0.779] | 0.709 [0.686, 0.730] | 3.286 [3.262, 3.310] | 3.859 [3.813, 3.906] |
| facodec_e32 | 2.50 [1.83, 3.24] | 0.906 [0.888, 0.923] | 3.576 [3.512, 3.645] | 0.782 [0.756, 0.808] | 0.556 [0.535, 0.577] | 3.273 [3.248, 3.298] | 3.814 [3.765, 3.863] |
| mvc_v1_e32 | 2.56 [1.95, 3.22] | 0.928 [0.916, 0.939] | 3.794 [3.729, 3.855] | 0.692 [0.662, 0.725] | 0.599 [0.577, 0.621] | 3.232 [3.199, 3.265] | 3.736 [3.677, 3.792] |
| source_copy_e32 | 1.85 [1.19, 2.58] | 0.693 [0.657, 0.730] | 4.160 [4.116, 4.202] | 0.953 [0.936, 0.964] | 0.224 [0.205, 0.243] | 3.274 [3.248, 3.302] | 3.785 [3.732, 3.837] |
| mvc_v1_q8 | 2.84 [2.22, 3.53] | 0.926 [0.915, 0.937] | 3.702 [3.649, 3.755] | 0.695 [0.664, 0.727] | 0.591 [0.568, 0.613] | 3.280 [3.249, 3.309] | 3.770 [3.715, 3.824] |
| knnvc_e8 | 7.99 [6.77, 9.29] | 0.914 [0.902, 0.925] | 3.577 [3.525, 3.628] | 0.740 [0.713, 0.769] | 0.554 [0.531, 0.576] | 3.277 [3.251, 3.304] | 3.743 [3.708, 3.777] |
| freevc_e8 | 4.59 [3.75, 5.49] | 0.895 [0.878, 0.911] | 3.668 [3.615, 3.719] | 0.765 [0.740, 0.791] | 0.426 [0.397, 0.454] | 3.216 [3.188, 3.242] | 3.726 [3.687, 3.763] |
| seedvc_e8 | 3.60 [2.77, 4.50] | 0.936 [0.924, 0.947] | 3.803 [3.750, 3.855] | 0.753 [0.726, 0.782] | 0.617 [0.592, 0.640] | 3.247 [3.221, 3.272] | 3.773 [3.732, 3.815] |
| facodec_e8 | 4.05 [3.20, 4.93] | 0.891 [0.873, 0.908] | 3.473 [3.413, 3.535] | 0.784 [0.758, 0.809] | 0.472 [0.451, 0.493] | 3.251 [3.225, 3.278] | 3.717 [3.676, 3.761] |
| mvc_v1_e8 | 3.42 [2.72, 4.21] | 0.923 [0.911, 0.935] | 3.553 [3.491, 3.614] | 0.698 [0.668, 0.730] | 0.570 [0.548, 0.593] | 3.193 [3.159, 3.227] | 3.653 [3.595, 3.711] |
| source_copy_e8 | 2.71 [1.94, 3.49] | 0.700 [0.666, 0.736] | 3.853 [3.790, 3.914] | 0.944 [0.929, 0.954] | 0.228 [0.209, 0.247] | 3.247 [3.218, 3.276] | 3.707 [3.655, 3.757] |

### Tokens − waveform, paired (95 % CIs)

| Difference | capped WER % | SIM | UTMOS | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|
| mvc_v1_q32 − mvc_v1 | -0.06 [-0.24, 0.11] | -0.001 [-0.002, 0.000] | 0.014 [0.003, 0.026] | -0.002 [-0.004, -0.000] | 0.024 [0.016, 0.032] | 0.004 [-0.002, 0.011] |
| knnvc_e32 − knnvc | 0.88 [0.50, 1.29] | -0.000 [-0.002, 0.001] | -0.054 [-0.068, -0.040] | -0.014 [-0.019, -0.008] | -0.040 [-0.047, -0.033] | -0.124 [-0.134, -0.113] |
| freevc_e32 − freevc | 0.40 [0.16, 0.66] | 0.004 [0.001, 0.008] | -0.102 [-0.116, -0.086] | -0.004 [-0.012, 0.005] | -0.049 [-0.057, -0.042] | -0.071 [-0.091, -0.051] |
| seedvc_e32 − seedvc | 0.19 [-0.02, 0.43] | -0.001 [-0.002, 0.001] | -0.036 [-0.053, -0.019] | -0.035 [-0.040, -0.029] | -0.059 [-0.066, -0.053] | -0.113 [-0.125, -0.102] |
| facodec_e32 − facodec | 0.36 [0.08, 0.69] | -0.004 [-0.007, -0.002] | -0.004 [-0.019, 0.012] | -0.013 [-0.019, -0.006] | -0.050 [-0.058, -0.042] | -0.082 [-0.097, -0.066] |
| mvc_v1_e32 − mvc_v1 | 0.18 [-0.05, 0.43] | -0.001 [-0.003, 0.001] | -0.233 [-0.251, -0.216] | -0.032 [-0.036, -0.027] | -0.082 [-0.091, -0.074] | -0.129 [-0.139, -0.119] |
| source_copy_e32 − source_copy | 0.18 [-0.12, 0.50] | -0.004 [-0.006, -0.001] | -0.089 [-0.104, -0.075] | -0.005 [-0.009, -0.001] | -0.048 [-0.060, -0.036] | -0.095 [-0.111, -0.078] |
| mvc_v1_q8 − mvc_v1 | 0.47 [0.14, 0.79] | -0.002 [-0.005, 0.001] | -0.324 [-0.351, -0.298] | -0.040 [-0.048, -0.032] | -0.034 [-0.046, -0.022] | -0.094 [-0.112, -0.077] |
| knnvc_e8 − knnvc | 4.20 [3.45, 5.00] | -0.015 [-0.020, -0.011] | -0.260 [-0.279, -0.243] | -0.111 [-0.123, -0.100] | -0.075 [-0.085, -0.066] | -0.215 [-0.232, -0.199] |
| freevc_e8 − freevc | 2.06 [1.43, 2.76] | -0.002 [-0.009, 0.005] | -0.351 [-0.382, -0.320] | -0.049 [-0.065, -0.032] | -0.100 [-0.113, -0.087] | -0.190 [-0.206, -0.173] |
| seedvc_e8 − seedvc | 1.10 [0.69, 1.55] | -0.010 [-0.015, -0.006] | -0.269 [-0.302, -0.236] | -0.127 [-0.138, -0.115] | -0.099 [-0.109, -0.089] | -0.199 [-0.214, -0.184] |
| facodec_e8 − facodec | 1.91 [1.35, 2.50] | -0.019 [-0.026, -0.013] | -0.106 [-0.137, -0.076] | -0.096 [-0.108, -0.086] | -0.072 [-0.083, -0.060] | -0.178 [-0.194, -0.162] |
| mvc_v1_e8 − mvc_v1 | 1.05 [0.67, 1.45] | -0.005 [-0.009, -0.001] | -0.473 [-0.500, -0.449] | -0.061 [-0.071, -0.051] | -0.121 [-0.135, -0.107] | -0.211 [-0.228, -0.195] |
| source_copy_e8 − source_copy | 1.05 [0.51, 1.62] | 0.004 [-0.002, 0.011] | -0.396 [-0.438, -0.356] | -0.002 [-0.013, 0.008] | -0.076 [-0.090, -0.062] | -0.173 [-0.195, -0.151] |

### mvc_v1's own tokens − the encoded output, paired (95 % CIs)

| Difference | capped WER % | SIM | UTMOS | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|
| mvc_v1_q32 − knnvc_e32 | -2.37 [-2.97, -1.79] | -0.002 [-0.008, 0.005] | 0.258 [0.206, 0.308] | -0.023 [-0.042, -0.003] | 0.025 [0.010, 0.040] | 0.035 [0.010, 0.058] |
| mvc_v1_q32 − freevc_e32 | -0.62 [-1.09, -0.15] | 0.026 [0.014, 0.041] | 0.124 [0.069, 0.177] | 0.157 [0.127, 0.187] | 0.071 [0.047, 0.097] | 0.024 [-0.006, 0.054] |
| mvc_v1_q32 − seedvc_e32 | -0.38 [-0.73, -0.03] | -0.018 [-0.023, -0.013] | 0.005 [-0.062, 0.069] | -0.080 [-0.096, -0.065] | 0.052 [0.032, 0.072] | 0.010 [-0.016, 0.033] |
| mvc_v1_q32 − facodec_e32 | -0.20 [-0.66, 0.23] | 0.022 [0.011, 0.033] | 0.465 [0.387, 0.530] | 0.072 [0.055, 0.090] | 0.065 [0.046, 0.084] | 0.055 [0.031, 0.080] |
| mvc_v1_q32 − mvc_v1_e32 | -0.25 [-0.50, -0.00] | 0.000 [-0.002, 0.002] | 0.247 [0.227, 0.268] | 0.029 [0.025, 0.034] | 0.106 [0.097, 0.115] | 0.133 [0.122, 0.144] |
| mvc_v1_q8 − knnvc_e8 | -5.14 [-6.16, -4.21] | 0.012 [0.005, 0.020] | 0.126 [0.072, 0.180] | 0.037 [0.018, 0.057] | 0.003 [-0.014, 0.018] | 0.028 [-0.006, 0.059] |
| mvc_v1_q8 − freevc_e8 | -1.75 [-2.48, -1.10] | 0.031 [0.020, 0.045] | 0.034 [-0.021, 0.091] | 0.165 [0.135, 0.196] | 0.064 [0.039, 0.091] | 0.045 [0.005, 0.081] |
| mvc_v1_q8 − seedvc_e8 | -0.76 [-1.23, -0.29] | -0.009 [-0.014, -0.005] | -0.101 [-0.165, -0.039] | -0.026 [-0.042, -0.009] | 0.033 [0.013, 0.055] | -0.003 [-0.031, 0.024] |
| mvc_v1_q8 − facodec_e8 | -1.21 [-1.93, -0.58] | 0.035 [0.024, 0.047] | 0.229 [0.164, 0.291] | 0.119 [0.099, 0.140] | 0.029 [0.008, 0.048] | 0.053 [0.022, 0.084] |
| mvc_v1_q8 − mvc_v1_e8 | -0.58 [-1.01, -0.17] | 0.003 [0.001, 0.006] | 0.149 [0.126, 0.172] | 0.021 [0.016, 0.026] | 0.087 [0.075, 0.099] | 0.117 [0.104, 0.130] |

Pairs: 1800 for WER, 1800 for the other measures.

## Inputs

- X-mvc-7: `job 458274 2026-12-18 10:05:16 selection sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42`
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/metrics/vctk2k_30.jsonl` sha256 fb252ff3b29fe3c91499852e62e19eaad302d7d11c308d075ef59964f73b2609 (26000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/metrics/vctk2k_30_src.jsonl` sha256 75224de7c52aeabb1cc0236aa0b8820c674c197a90396e5f8683f0cb2f35e359 (26000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/ecapa/vctk2k_30.jsonl` sha256 4ba4e576e10b6379f58d44384a35a3361c39b5820b5ebc6eaf7157ea1fff6933 (26000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/ecapa/vctk2k_30_src.jsonl` sha256 95cf709805c610a6a8333bd683c5af8eb0c50fdb0ca06d4f738a59b0b31475a9 (26000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_knnvc_e32.jsonl` sha256 bacf81332e9920456c32acd0630a07d16a4c3c8ced8cd31993e75705d5f41d94 (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_freevc_e32.jsonl` sha256 57c63fb0fbbda6a76a9692e70289236b248cc9ad1717ffbdebfc42b7945f686b (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_seedvc_e32.jsonl` sha256 cc6c85bb6565f32c807a623ca2d13723daf785f6e43891efaa77d5c4d0f2e193 (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_facodec_e32.jsonl` sha256 576d5c47ae4559af534e576341148d77e290ac70660cbf4383b38fd760bc5843 (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_mvc_v1_e32.jsonl` sha256 b31792aee80af4390687dff0b033a9b223bc04c0d5002bded32f89713e9049aa (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_source_copy_e32.jsonl` sha256 884a2e5bccd119952894fb0bf996d7b790814c49e5994eea7fceea8875c54c4c (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_knnvc_e8.jsonl` sha256 7bc55df581365870626eb1a32c63ce22b07962f19f75da3a9457db287e7e615a (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_freevc_e8.jsonl` sha256 dd099ccda041b14ea248c7b80e07cb90119f676c680c6d09aa4d5cc37535f04b (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_seedvc_e8.jsonl` sha256 ea838920dcafbe16393314776000eb981c88575655ff97b8a60156799f3c7a95 (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_facodec_e8.jsonl` sha256 771d8f43cd86e60339832b1fb7f82512b8aee4cb988ab8d6dd06164aee298aae (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_mvc_v1_e8.jsonl` sha256 7098c085ec5bde8833098e46830c13d1cc90281e8eadbe73221697e0a12924ca (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_source_copy_e8.jsonl` sha256 40a811c6c2167065606dfb454c2f67d38c20817f93ac59379682e2458b365453 (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/vctk2k_30_mvc_v1_q8.jsonl` sha256 16f676b944e674d1e1574f3658788b1b788dc7628846c0c979c823f6eef406be (2000 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/metrics/ltc2k_30.jsonl` sha256 f8e40b2bd8763303fe56160d7be0f7eb2daa963401ac0c1f99ab7875dcfb9fdb (23400 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/metrics/ltc2k_30_src.jsonl` sha256 d1fb2da2a0893b66ebe1db90f5cff653db5d09d14049b361aac7b10bcee20e8a (23400 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/ecapa/ltc2k_30.jsonl` sha256 a55ce12bec6557e98d04105d1a6b49eca72eb70bd89d22bd9af018b592091172 (23400 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/ecapa/ltc2k_30_src.jsonl` sha256 902ad5be89c5577b75092736aed99232e42579cc43166f9716bf6675e55b1fdb (23400 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_knnvc_e32.jsonl` sha256 582584a951eb6ff4b5c32a807e921668ca00ea1347b80a1b2d5730814cb76ef2 (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_freevc_e32.jsonl` sha256 51cf73c95ce5003b6e3db328d14c04e9e3ef79735021dec3884741187e1da613 (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_seedvc_e32.jsonl` sha256 fdd2c404850ff878c7f495f770cdc51ed3b8689fcc1d481fa50f08fd20ae1bc5 (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_facodec_e32.jsonl` sha256 e7a46e7506c0909d040e519f121e0a57e6534b8df7e84f48fd8e0b174713ea31 (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_mvc_v1_e32.jsonl` sha256 e654fb1497a5f9fbf32e4d570af708510c99a37ad6c9b6e0c825a76d58460dee (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_source_copy_e32.jsonl` sha256 307e0a7cdb52725e194b857c85a0d02ff26db3718366e4c1213b3719c7c8d930 (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_knnvc_e8.jsonl` sha256 a15ff924a7184b159b4b593be86199e4a16fae6c8cef7f497031020e23c824cb (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_freevc_e8.jsonl` sha256 03c339c35c665f8c3c025b651de81fcca6b64c3bce25862e1d3fd786a7e77903 (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_seedvc_e8.jsonl` sha256 a272e3e08e907cf05af59df8e8ae2229a31efe500cbd34524d957047592d2d7b (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_facodec_e8.jsonl` sha256 d3524982368f37d4ffd83bf7b5caadb5ee672ed7024fed0cde5bd61e3044982a (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_mvc_v1_e8.jsonl` sha256 ebc473ff7f949185269ec39de9577bbdaed083afcbf10dc4cf8d20e1f1044db7 (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_source_copy_e8.jsonl` sha256 e4170bc908931a8c26a113ab37bf99b410010869e6703f9864f3d31a73d03f8d (1800 rows)
- X-mvc-7: `/Users/harry/duplex/paper/mimi_vc/results/xmvc7/dnsmos/ltc2k_30_mvc_v1_q8.jsonl` sha256 68a1bea4ee4d3d70513e2ea24ca0f3d072d8a308ae1e2d64384deef0929117fe (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/vctk2k.jsonl` sha256 bdbf36a32b61eff625e2acaf40163835582ca9e391079c11ca72e6bf51601c1d
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/ltc2k.jsonl` sha256 32fc920516f0b6e4d239ddc85994cca8f746538763e5ad71ab2e208203c56e45
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/vctk2k_source_E.json` sha256 ccbd53dfc507ad86b814a5e2cac2f8538f2bc7ca58a5d41f0f3c86e9627cb8ea
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t1/metrics/vctk2k_30.jsonl` sha256 b84fe6fea87f051c7dc239149092cea9315bc2036dc80074c13d9ef0c332e462 (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t1/metrics/vctk2k_30_src.jsonl` sha256 c3be713cd8b69626d08f65b13cb4eeda0c861a83bee8dc2379c41afb5351270d (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/vctk2k_30.jsonl` sha256 83aa2c300fcc6a8807203651ad8f290b4d57fc258551180c5a4d8141a08189e2 (8000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/vctk2k_30_src.jsonl` sha256 4488b8990c124119100ca6cab535d0120d9328dcab1bfe672e23b2ac3c41b2e1 (8000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t1/metrics/vctk2k_30.jsonl` sha256 af3a938254acf692408d1c9da099337ff42ab1981bb3e8bd699c3de1831519f6 (29960 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t1/metrics/vctk2k_30_src.jsonl` sha256 43be5f1d6163f60f21d2c299b1d5d92945e99c54f074051ed7f666dace6ea285 (29960 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/vctk2k_30.jsonl` sha256 6ed3653e44d9e9945a502d162e37f7ee33c257f1b43b035adb0a734eaac6bb1d (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/vctk2k_30_src.jsonl` sha256 33cfcabed0f130c9c7245be92550710f9c2c9aeab9fc73f5645e09c035a0ab2d (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/x2/ecapa/vctk2k_30.jsonl` sha256 49ec80df5d1c15c587548a02a5341cd79ece021c4b930be0d28c68db34954054 (16980 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/x2/ecapa/vctk2k_30_src.jsonl` sha256 c05f17fb92d6530f8f434cf86904983739b2bc09877e4ed47662f77e65954ed7 (16980 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_mvc_v1.jsonl` sha256 5b4829686b56e22339e24ad9b9fc12658c318af7eb137055b0f3dad9a62dae23 (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_mvc_v1_q32.jsonl` sha256 7b0c974365ff5d0a5a29eb0d3d5ccac4341db8f9b3243e4394d4c78d52f61f02 (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_knnvc.jsonl` sha256 fb92bdd46abb41f52d692c5063560bfdf503710047f71185c2b427da2a03955b (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_freevc.jsonl` sha256 dbe135811d8edb3fa297991e0cd590c376322c3f3053b4bb8adaf7219af1b180 (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_seedvc.jsonl` sha256 571a66a833135d95188595b6afe4659eb00503578e955c85e007be6d4f31b1e4 (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_facodec.jsonl` sha256 b77f0d55cdd6246c59cc3da6da3afaccce699523a9103d018f4ba21a725e725c (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_source_copy.jsonl` sha256 73ac992f682b0e1e4e112d0159b2664ae145864ff0abc0c13f46f0dd364089bb (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t2/metrics/ltc2k_30.jsonl` sha256 2384bf4277a023dd12581d6809a9d52b1c0d229ad0d68dad2f313802a9473aec (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t2/metrics/ltc2k_30_src.jsonl` sha256 89820ec34ef16bb320d85ea160ef4af29120a79351e3e99dbefaeacb24611282 (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/ltc2k_30.jsonl` sha256 bf3ef807d33d0e41503b04cb154da95ab77ee0b76cf64dc2731f4ee7ef393043 (7200 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/ltc2k_30_src.jsonl` sha256 9396db596d7467abaf480b5f5a34a725999870ba39fd0f4923cdabd34380d29b (7200 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t2/metrics/ltc2k_30.jsonl` sha256 cffd84042dfccb27469577e83852892286a4114c4065abcf17341ecff68fc7c0 (25200 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t2/metrics/ltc2k_30_src.jsonl` sha256 59c056a602b54cd054936446a11231914e755922a9e07a3a24eaaee146d7b206 (25200 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/ltc2k_30.jsonl` sha256 d697cab15a11fda50c5c8cb56095ecc0411eabd72a98e3b3856583ba9b2218b8 (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/ltc2k_30_src.jsonl` sha256 085f882d7cc8c87812867d3960497ea029eb62bab4bb1fa349e55898439f7ed1 (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/x2/ecapa/ltc2k_30.jsonl` sha256 0f0349de4ed93f743e5998d9886a5fcb0a83f454b02c1611e1e816ffc02155b8 (14400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/x2/ecapa/ltc2k_30_src.jsonl` sha256 7239f200016bd4c3ea1619968487b2e1a021db86264b53c307baf2b9ce6b39de (14400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_mvc_v1.jsonl` sha256 5af011d32d9a9015e156302568ac214fa988a772b723e2ea8a4cdab7ec4faa1e (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_mvc_v1_q32.jsonl` sha256 09575afe6948c9ce973266371d1d59509a7f47cda1e6359f6b6d55d4927e4452 (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_knnvc.jsonl` sha256 9da29ad7e1a9e54937595cd73cdbd1537b18822658f8b77296b95599ea47a479 (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_freevc.jsonl` sha256 c57c72e9a4146725ec6f921b1107eadbaa21ad4a0e54a2dffc598bcfe2180d03 (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_seedvc.jsonl` sha256 a245df7d99639745511b650f63898d2e2c6bf918569420f2c6d13c7e4c4e30f3 (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_facodec.jsonl` sha256 2b5852a55588eef07343141722af323162334d1ac2e40b77d31a74984b665697 (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_source_copy.jsonl` sha256 587f5e35b157a8ce24feb0dd7237289419655371a2b1378d051e32cfd3e6eb8d (1800 rows)
