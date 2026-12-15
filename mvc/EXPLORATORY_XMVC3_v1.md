# Exploratory addition X-mvc-3: UTMOS and speaker similarity with every clip at the same loudness

Written 2026-12-16T05:14:38+07:00 by `mvc/analysis/analyze_xmvc3.py` (sha256 a5cd847fe5009ec32b64f85dc5fb5c06d760c20a65f8630b0e38939b05d21585; scores by `mvc/jobs/xmvc3_loudness.py`, sha256 e91af3a8e555ba7a71d0953d7b9b03a3e63cb1ae500fe86ba2131c51ff5a8523; analyze_mvc.py 9897f7e0e99fc6dbaf09d1ac12cf9b5dbb0b63afc3685741ee74501788a5958c; stats.py a7129260b3c1af19f11cff49d1c4fb0fda9c8da80b70584912e272d2032835d6; analyze_tests.py 03f2bbf76f79338a46c0ad191b59979c6358dd1f6c7aaee908508a927cf2a933; analyze_exploratory.py ac53e40bac8ca55bf6327f3dbea3bf09268994c0d46465931b585de49a10ced3). Crossed bootstrap B = 10000, seed 20260928: VCTK-2k independent, LTC-2k and Dev linked.

- **Exploratory (§9).** X-mvc-3 was decided on 16 Dec 2026, after the T1 results of mvc_v1 were known (DEVIATIONS_mvc_v1.md, "X-mvc-3"). It is in no hypothesis family of §5.
- **Descriptive only.** Estimates with 95 % CIs; nothing here is a test or a decision.
- **It never replaces or relabels a result of T1, X-mvc-2 or the selection on Dev.** Those were scored at the clips' own level, as §3.1 fixes, and stand as reported.
- No speech was converted again. *Own*: the score of the clip as it is, computed again in the same run. *−26 LUFS*: the score of the clip scaled by one constant gain to −26 LUFS integrated loudness, as for DNSMOS (§3.7). *Change*: the second difference minus the first, paired per pair.
- The reference recordings behind SIM and SIM_src keep their own level. WER and ECAPA were not scored again.
- The own-level differences, NL and L of mvc_v1 repeat TEST_RESULTS_mvc_v1.json; largest |difference| 0.

## vctk2k, 30 s

### Levels (95 % CIs)

| System | loudness (LUFS) | UTMOS, own level | UTMOS, −26 LUFS | SIM, own level | SIM, −26 LUFS |
|---|---|---|---|---|---|
| mvc_v1 | -31.2 [-32.0, -30.5] | 3.829 [3.750, 3.902] | 3.832 [3.752, 3.905] | 0.886 [0.871, 0.901] | 0.886 [0.871, 0.901] |
| cand_pm18_rq | -27.9 [-29.0, -26.8] | 2.628 [2.553, 2.708] | 2.630 [2.555, 2.709] | 0.806 [0.778, 0.831] | 0.808 [0.780, 0.832] |
| source_copy | -24.7 [-26.2, -23.3] | 4.045 [3.965, 4.115] | 4.048 [3.969, 4.118] | 0.677 [0.645, 0.710] | 0.677 [0.645, 0.710] |
| knnvc | -16.0 [-16.0, -16.0] | 3.664 [3.600, 3.731] | 3.716 [3.654, 3.779] | 0.895 [0.872, 0.914] | 0.895 [0.873, 0.914] |
| freevc | -25.6 [-26.8, -24.6] | 4.001 [3.946, 4.051] | 4.001 [3.947, 4.050] | 0.887 [0.864, 0.907] | 0.887 [0.864, 0.907] |
| seedvc | -23.5 [-25.0, -22.1] | 3.787 [3.720, 3.850] | 3.782 [3.717, 3.843] | 0.919 [0.909, 0.929] | 0.919 [0.909, 0.929] |
| facodec | -25.5 [-26.6, -24.4] | 3.628 [3.540, 3.714] | 3.626 [3.539, 3.712] | 0.876 [0.860, 0.892] | 0.876 [0.860, 0.891] |
| mvc_v1_temp1 | -20.1 [-20.6, -19.6] | 3.681 [3.618, 3.743] | 3.673 [3.611, 3.735] | 0.887 [0.872, 0.902] | 0.887 [0.872, 0.902] |
| mvc_v1_norelax | -31.1 [-31.8, -30.3] | 3.828 [3.749, 3.903] | 3.833 [3.753, 3.908] | 0.886 [0.872, 0.901] | 0.886 [0.872, 0.901] |

### UTMOS: paired differences

| Comparison | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| mvc_v1 − cand_pm18_rq | 1.201 [1.132, 1.271] | 1.202 [1.132, 1.274] | 0.001 [-0.007, 0.009] | 2000 |
| mvc_v1 − knnvc | 0.165 [0.092, 0.232] | 0.116 [0.043, 0.184] | -0.049 [-0.063, -0.036] | 2000 |
| mvc_v1 − freevc | -0.172 [-0.245, -0.102] | -0.169 [-0.239, -0.102] | 0.003 [-0.009, 0.015] | 2000 |
| mvc_v1 − seedvc | 0.042 [-0.017, 0.105] | 0.050 [-0.008, 0.111] | 0.008 [-0.002, 0.017] | 2000 |
| mvc_v1 − facodec | 0.201 [0.115, 0.288] | 0.206 [0.121, 0.292] | 0.005 [-0.004, 0.014] | 2000 |
| mvc_v1_temp1 − mvc_v1 | -0.148 [-0.211, -0.081] | -0.158 [-0.224, -0.090] | -0.011 [-0.023, 0.002] | 2000 |
| mvc_v1_norelax − mvc_v1 | -0.000 [-0.012, 0.011] | 0.001 [-0.011, 0.013] | 0.002 [0.000, 0.004] | 2000 |

### SIM: paired differences

| Comparison | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| mvc_v1 − cand_pm18_rq | 0.080 [0.052, 0.109] | 0.078 [0.050, 0.107] | -0.001 [-0.003, -0.000] | 2000 |
| mvc_v1 − knnvc | -0.009 [-0.028, 0.009] | -0.009 [-0.027, 0.008] | -0.000 [-0.002, 0.002] | 2000 |
| mvc_v1 − freevc | -0.001 [-0.017, 0.014] | -0.001 [-0.016, 0.013] | 0.000 [-0.001, 0.001] | 2000 |
| mvc_v1 − seedvc | -0.033 [-0.042, -0.025] | -0.033 [-0.042, -0.025] | -0.000 [-0.001, 0.001] | 2000 |
| mvc_v1 − facodec | 0.010 [-0.001, 0.021] | 0.010 [-0.000, 0.021] | 0.000 [-0.001, 0.001] | 2000 |
| mvc_v1_temp1 − mvc_v1 | 0.001 [-0.004, 0.007] | 0.001 [-0.004, 0.006] | 0.000 [-0.002, 0.002] | 2000 |
| mvc_v1_norelax − mvc_v1 | 0.000 [-0.000, 0.001] | 0.000 [-0.000, 0.001] | -0.000 [-0.000, 0.000] | 2000 |

### SIM_src: paired differences per stratum

| Comparison | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| mvc_v1 − knnvc, same | -0.030 [-0.051, -0.009] | -0.032 [-0.053, -0.010] | -0.001 [-0.004, 0.001] | 1000 |
| mvc_v1 − knnvc, cross | -0.028 [-0.069, 0.014] | -0.025 [-0.068, 0.017] | 0.002 [-0.001, 0.006] | 1000 |
| mvc_v1 − target_copy, same (NL) | 0.019 [-0.001, 0.040] | 0.019 [-0.002, 0.039] | -0.001 [-0.002, 0.001] | 491 |
| mvc_v1 − target_copy, cross (NL) | 0.028 [-0.002, 0.056] | 0.029 [-0.001, 0.058] | 0.001 [-0.000, 0.003] | 489 |
| cand_pm18_rq − target_copy, same (NL) | 0.001 [-0.027, 0.030] | 0.003 [-0.025, 0.031] | 0.002 [0.000, 0.004] | 491 |
| cand_pm18_rq − target_copy, cross (NL) | -0.014 [-0.075, 0.045] | -0.012 [-0.073, 0.046] | 0.002 [0.001, 0.004] | 489 |
| knnvc − target_copy, same (NL) | 0.049 [0.029, 0.074] | 0.051 [0.030, 0.076] | 0.001 [0.000, 0.003] | 491 |
| knnvc − target_copy, cross (NL) | 0.055 [0.025, 0.086] | 0.054 [0.024, 0.085] | -0.001 [-0.003, 0.001] | 489 |

## ltc2k, 30 s

### Levels (95 % CIs)

| System | loudness (LUFS) | UTMOS, own level | UTMOS, −26 LUFS | SIM, own level | SIM, −26 LUFS |
|---|---|---|---|---|---|
| mvc_v1 | -29.3 [-29.9, -28.7] | 4.027 [3.973, 4.079] | 4.028 [3.975, 4.079] | 0.928 [0.917, 0.940] | 0.929 [0.917, 0.940] |
| cand_pm18_rq | -21.9 [-22.3, -21.5] | 2.731 [2.662, 2.798] | 2.728 [2.655, 2.799] | 0.911 [0.898, 0.923] | 0.910 [0.897, 0.923] |
| source_copy | -18.5 [-18.9, -18.0] | 4.249 [4.206, 4.288] | 4.255 [4.213, 4.293] | 0.696 [0.661, 0.733] | 0.696 [0.661, 0.733] |
| knnvc | -16.0 [-16.0, -16.0] | 3.837 [3.790, 3.884] | 3.854 [3.809, 3.898] | 0.929 [0.919, 0.939] | 0.930 [0.920, 0.939] |
| freevc | -20.4 [-20.7, -20.1] | 4.019 [3.966, 4.070] | 4.033 [3.980, 4.083] | 0.897 [0.879, 0.914] | 0.898 [0.880, 0.915] |
| seedvc | -16.7 [-17.2, -16.2] | 4.072 [4.030, 4.111] | 4.074 [4.033, 4.114] | 0.946 [0.936, 0.956] | 0.946 [0.936, 0.956] |
| facodec | -19.3 [-19.7, -19.0] | 3.580 [3.515, 3.648] | 3.595 [3.530, 3.663] | 0.910 [0.893, 0.927] | 0.910 [0.893, 0.927] |
| mvc_v1_temp1 | -18.7 [-19.1, -18.3] | 3.699 [3.640, 3.753] | 3.710 [3.653, 3.763] | 0.930 [0.918, 0.940] | 0.929 [0.918, 0.940] |
| mvc_v1_norelax | -29.2 [-29.8, -28.6] | 4.023 [3.965, 4.079] | 4.025 [3.967, 4.080] | 0.928 [0.916, 0.939] | 0.928 [0.916, 0.939] |

### UTMOS: paired differences

| Comparison | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| mvc_v1 − cand_pm18_rq | 1.296 [1.216, 1.374] | 1.300 [1.217, 1.383] | 0.004 [-0.003, 0.012] | 1800 |
| mvc_v1 − knnvc | 0.190 [0.143, 0.236] | 0.174 [0.130, 0.218] | -0.015 [-0.022, -0.008] | 1800 |
| mvc_v1 − freevc | 0.007 [-0.052, 0.066] | -0.005 [-0.064, 0.053] | -0.013 [-0.017, -0.008] | 1800 |
| mvc_v1 − seedvc | -0.045 [-0.111, 0.018] | -0.046 [-0.114, 0.016] | -0.001 [-0.007, 0.004] | 1800 |
| mvc_v1 − facodec | 0.447 [0.367, 0.516] | 0.433 [0.353, 0.501] | -0.014 [-0.020, -0.009] | 1800 |
| mvc_v1_temp1 − mvc_v1 | -0.328 [-0.365, -0.291] | -0.318 [-0.353, -0.283] | 0.010 [0.003, 0.016] | 1800 |
| mvc_v1_norelax − mvc_v1 | -0.004 [-0.013, 0.005] | -0.003 [-0.013, 0.006] | 0.000 [-0.001, 0.001] | 1800 |

### SIM: paired differences

| Comparison | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| mvc_v1 − cand_pm18_rq | 0.017 [0.009, 0.026] | 0.018 [0.010, 0.027] | 0.001 [0.000, 0.001] | 1800 |
| mvc_v1 − knnvc | -0.001 [-0.007, 0.006] | -0.001 [-0.007, 0.005] | -0.000 [-0.001, 0.000] | 1800 |
| mvc_v1 − freevc | 0.031 [0.018, 0.047] | 0.030 [0.018, 0.046] | -0.001 [-0.001, -0.000] | 1800 |
| mvc_v1 − seedvc | -0.018 [-0.023, -0.013] | -0.018 [-0.023, -0.013] | 0.000 [-0.000, 0.001] | 1800 |
| mvc_v1 − facodec | 0.018 [0.008, 0.029] | 0.018 [0.008, 0.029] | 0.000 [-0.000, 0.001] | 1800 |
| mvc_v1_temp1 − mvc_v1 | 0.001 [-0.002, 0.004] | 0.001 [-0.002, 0.004] | -0.001 [-0.001, -0.000] | 1800 |
| mvc_v1_norelax − mvc_v1 | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | -0.000 [-0.000, 0.000] | 1800 |

### SIM_src: paired differences per stratum

| Comparison | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| mvc_v1 − knnvc, same | -0.034 [-0.049, -0.022] | -0.034 [-0.048, -0.022] | 0.000 [-0.001, 0.001] | 900 |
| mvc_v1 − knnvc, cross | -0.053 [-0.070, -0.037] | -0.052 [-0.069, -0.036] | 0.001 [0.000, 0.002] | 900 |

## Development runs

### temp: temperature 0 against 1 (pilot network, CFG 0.7, no relax); dev_s100

`p8/T0_w0.7` − `p6sweep/V_base`; loudness -25.5 [-26.3, -24.7] and -19.8 [-20.4, -19.2] LUFS.

| Quantity | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| UTMOS | 1.035 [0.900, 1.157] | 0.992 [0.858, 1.109] | -0.044 [-0.054, -0.033] | 100 |
| SIM | 0.015 [-0.005, 0.040] | 0.018 [-0.003, 0.042] | 0.002 [-0.001, 0.006] | 100 |
| SIM_src, same | -0.014 [-0.044, 0.020] | -0.011 [-0.039, 0.024] | 0.004 [-0.002, 0.009] | 50 |
| SIM_src, cross | -0.028 [-0.066, 0.004] | -0.024 [-0.061, 0.008] | 0.004 [0.001, 0.008] | 50 |

### relax: relax against none (pilot network, temperature 0, CFG 0); dev_s100

`e1/T0_w0_rx15` − `e1/T0_w0`; loudness -26.3 [-27.1, -25.6] and -26.4 [-27.1, -25.6] LUFS.

| Quantity | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| UTMOS | 0.146 [0.112, 0.184] | 0.145 [0.110, 0.183] | -0.001 [-0.004, 0.003] | 100 |
| SIM | -0.000 [-0.006, 0.004] | -0.000 [-0.006, 0.004] | 0.000 [-0.000, 0.000] | 100 |
| SIM_src, same | -0.001 [-0.011, 0.007] | -0.000 [-0.011, 0.007] | 0.000 [-0.000, 0.001] | 50 |
| SIM_src, cross | -0.004 [-0.013, 0.004] | -0.003 [-0.013, 0.005] | 0.001 [-0.000, 0.003] | 50 |

### sng_cfg0: SNG 1 against 0 (R1 200k, CFG 0); dev

`r2_3/r2_full_cfg0_w1` − `r2_3/r2_full_cfg0_w0`; loudness -31.5 [-32.0, -31.1] and -33.7 [-34.1, -33.3] LUFS.

| Quantity | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| UTMOS | 0.096 [0.055, 0.135] | 0.116 [0.075, 0.155] | 0.020 [0.012, 0.027] | 1000 |
| SIM | 0.019 [0.006, 0.037] | 0.020 [0.007, 0.037] | 0.001 [0.000, 0.002] | 1000 |
| SIM_src, same | -0.070 [-0.091, -0.051] | -0.069 [-0.090, -0.051] | 0.001 [-0.000, 0.002] | 500 |
| SIM_src, cross | -0.079 [-0.095, -0.064] | -0.078 [-0.094, -0.064] | 0.001 [-0.001, 0.002] | 500 |

### sng_cfg1: SNG 1 against 0 (R1 200k, CFG 1); dev_s100

`r2_1/r2_1_c1_w1` − `r2_1/r2_1_c1_w0`; loudness -30.1 [-31.2, -29.2] and -32.0 [-32.9, -31.2] LUFS.

| Quantity | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| UTMOS | 0.077 [0.009, 0.147] | 0.083 [0.015, 0.156] | 0.006 [-0.006, 0.016] | 100 |
| SIM | 0.006 [-0.004, 0.018] | 0.006 [-0.004, 0.019] | 0.000 [-0.001, 0.002] | 100 |
| SIM_src, same | -0.061 [-0.084, -0.039] | -0.061 [-0.083, -0.038] | 0.001 [-0.001, 0.003] | 50 |
| SIM_src, cross | -0.050 [-0.071, -0.030] | -0.050 [-0.071, -0.030] | -0.000 [-0.002, 0.002] | 50 |

### network: main network at 60k steps against the pilot network; dev_s100

`e2/r1k60_T0_w0` − `e1/T0_w0_rx15`; loudness -31.3 [-31.9, -30.5] and -26.3 [-27.1, -25.6] LUFS.

| Quantity | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| UTMOS | -0.092 [-0.202, 0.018] | -0.098 [-0.205, 0.011] | -0.006 [-0.019, 0.007] | 100 |
| SIM | 0.051 [0.025, 0.076] | 0.049 [0.023, 0.074] | -0.002 [-0.004, 0.000] | 100 |
| SIM_src, same | 0.072 [0.042, 0.107] | 0.071 [0.042, 0.106] | -0.001 [-0.004, 0.003] | 50 |
| SIM_src, cross | 0.086 [0.048, 0.121] | 0.085 [0.047, 0.120] | -0.001 [-0.003, 0.001] | 50 |

### network100: main network at 100k steps against the pilot network; dev_s100

`e3/r1k100_ns0` − `e1/T0_w0_rx15`; loudness -32.5 [-33.2, -31.8] and -26.3 [-27.1, -25.6] LUFS.

| Quantity | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |
|---|---|---|---|---|
| UTMOS | -0.088 [-0.195, 0.027] | -0.096 [-0.200, 0.018] | -0.009 [-0.021, 0.004] | 100 |
| SIM | 0.053 [0.027, 0.080] | 0.051 [0.025, 0.079] | -0.002 [-0.004, 0.000] | 100 |
| SIM_src, same | 0.078 [0.046, 0.116] | 0.078 [0.045, 0.114] | -0.001 [-0.004, 0.002] | 50 |
| SIM_src, cross | 0.092 [0.054, 0.126] | 0.091 [0.053, 0.125] | -0.001 [-0.004, 0.002] | 50 |

## Inputs

- job: `job 428936 2026-12-16 05:10:47`
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/inputs.json` sha256 4a1f1b6b548eb9f82b9c8026f2e1fa1287b2d4839270600277d486e5ba0393a3
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_e1__T0_w0.jsonl` sha256 4d2bdd6b14476dc42d0cd3a53deb50e6f2febff5e9b6e8ad2704a32ce3dc64e9
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_e1__T0_w0_rx15.jsonl` sha256 81c6565ab4692e5b3828a845010232ed8f2ac2e4921f8a6583ca3e67621ced62
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_e2__r1k60_T0_w0.jsonl` sha256 79b25334ee1c3564f6c9dea28d871be601331bd55b01edd4ec2a4790aa005b72
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_e3__r1k100_ns0.jsonl` sha256 27f73394da2602e626f81ac978b0413252c75f280a087d15cfd559e78332f95d
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_p6sweep__V_base.jsonl` sha256 774c28819c3114f8658f6e875eb5ca9f29d8e1333a4198aa763118013aea49f0
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_p8__T0_w0.7.jsonl` sha256 8417de52f8c47c92bc9c2d7192c03e4a23ab3bb89d1ef7d39235157377f5fc51
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_r2_1__r2_1_c1_w0.jsonl` sha256 c60b07a25e610b2f49306622746872d65209a476cd76ee23497e1be2c910acd6
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_r2_1__r2_1_c1_w1.jsonl` sha256 aed3dcc0236fa35892114fd5bf2d87a3f70ef0d8e9b03890494b84b41c08e2ec
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_r2_3__r2_full_cfg0_w0.jsonl` sha256 5ae791ee196329d9708f8543f044ea485402f659d67e49401c6e8594ea45cdba
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/dev_r2_3__r2_full_cfg0_w1.jsonl` sha256 d3bdbfa12b909ceabb71c1e93ac346257d305a61e00a557b800e0e507876c116
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/ltc2k_baselines.jsonl` sha256 c9f28bc45c04f4998b26417157c3ac814807f54a419f18c06a134d33a706d164
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/ltc2k_journal.jsonl` sha256 fc6c835831d16a4fce79272dcdb50cfeeaf95f308f4acca888b50b8fe33287a6
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/ltc2k_mvc.jsonl` sha256 a54ec755864b3272f5383b2f9cfa215f2a3132bb0102aaaec9af7c5910eb40aa
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/ltc2k_xmvc2.jsonl` sha256 b85bf74163dc228de75c486a6ad9d93b8ddb41cc33062485645f4a88565aa3f9
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/vctk2k_baselines.jsonl` sha256 534ec29d816bfeddd8649a4e6d51d186ca73d53704303acb77b671058b9bab80
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/vctk2k_journal.jsonl` sha256 8ca67fec9946ef9cf6a6799da8e712511e33c1b254105df12fae2688d75a8acc
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/vctk2k_mvc.jsonl` sha256 02a0046a063e833121a27385f1218a182f0bc6242644b83086bce420f0e10dfd
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc3/scores/vctk2k_xmvc2.jsonl` sha256 c16d2142699ef0e41fced9a5b66c5d3f3154a34735492295639e5fd83db593f6
- `/Users/harry/duplex/paper/mimi_vc/results/m/t1/metrics/vctk2k_30.jsonl` sha256 b84fe6fea87f051c7dc239149092cea9315bc2036dc80074c13d9ef0c332e462
- `/Users/harry/duplex/paper/mimi_vc/results/m/t1/metrics/vctk2k_30_src.jsonl` sha256 c3be713cd8b69626d08f65b13cb4eeda0c861a83bee8dc2379c41afb5351270d
- `/Users/harry/duplex/paper/journal_extension/results/v1/m/t1/metrics/vctk2k_30.jsonl` sha256 af3a938254acf692408d1c9da099337ff42ab1981bb3e8bd699c3de1831519f6; on ceai 1627300abc154bd19f5f0e6b5040c00c0f528e55b02c267b4c9b7a8c4af3c351, only the path prefix differs
- `/Users/harry/duplex/paper/journal_extension/results/v1/m/t1/metrics/vctk2k_30_src.jsonl` sha256 43be5f1d6163f60f21d2c299b1d5d92945e99c54f074051ed7f666dace6ea285; on ceai 7d5c65e573eab79c3933f2bd39160c4d2bff7c7ff398a3d3939647baee789b76, only the path prefix differs
- `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/vctk2k_30.jsonl` sha256 83aa2c300fcc6a8807203651ad8f290b4d57fc258551180c5a4d8141a08189e2
- `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/vctk2k_30_src.jsonl` sha256 4488b8990c124119100ca6cab535d0120d9328dcab1bfe672e23b2ac3c41b2e1
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/m/t1/metrics/vctk2k_30.jsonl` sha256 d3d0077f1944950aaba6a4b4f22823ec7aabaac26436c84ab28c21e23dae0179
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/m/t1/metrics/vctk2k_30_src.jsonl` sha256 b6e1ce955848eb58b0d919b8266130b575a890ecb2498cfed2e74d0456e3f1d4
- `/Users/harry/duplex/paper/mimi_vc/results/m/t2/metrics/ltc2k_30.jsonl` sha256 2384bf4277a023dd12581d6809a9d52b1c0d229ad0d68dad2f313802a9473aec
- `/Users/harry/duplex/paper/mimi_vc/results/m/t2/metrics/ltc2k_30_src.jsonl` sha256 89820ec34ef16bb320d85ea160ef4af29120a79351e3e99dbefaeacb24611282
- `/Users/harry/duplex/paper/journal_extension/results/v1/m/t2/metrics/ltc2k_30.jsonl` sha256 cffd84042dfccb27469577e83852892286a4114c4065abcf17341ecff68fc7c0; on ceai 94e7c8e1980f37dbdef2b325de33be4bf236ec27b4b4df91149a875c3f46c1dd, only the path prefix differs
- `/Users/harry/duplex/paper/journal_extension/results/v1/m/t2/metrics/ltc2k_30_src.jsonl` sha256 59c056a602b54cd054936446a11231914e755922a9e07a3a24eaaee146d7b206; on ceai 7a5b3d762c13b65d69d605f6fa3bb16157d3a7a35d5958f001a2e74c2691e217, only the path prefix differs
- `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/ltc2k_30.jsonl` sha256 bf3ef807d33d0e41503b04cb154da95ab77ee0b76cf64dc2731f4ee7ef393043
- `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/ltc2k_30_src.jsonl` sha256 9396db596d7467abaf480b5f5a34a725999870ba39fd0f4923cdabd34380d29b
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/m/t2/metrics/ltc2k_30.jsonl` sha256 49dc55019eed08fc6d5f8e807c3cc5e7a9f58faec07f0c117469f8937937c046
- `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/m/t2/metrics/ltc2k_30_src.jsonl` sha256 482b3e1c3c3f8ec124bc865879e73015fc19173b303e55da4713aef6bed4e1f6
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/p6sweep/V_base/metrics/dev_30.jsonl` sha256 271cd52c6acbcf8bb715931152d1d32df7745fd3bb563089329e63840a41b563
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/p6sweep/V_base/metrics/dev_30_src.jsonl` sha256 097b4bd2984d1f0938ed8e7998159341f2a40992ac6fa826e68a7642cc81c220
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/p8/T0_w0.7/metrics/dev_30.jsonl` sha256 c7ba4afa0b714e6e45f2796d4edd8d66589a1c03d8c04f42404fc480f6ed88a6
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/p8/T0_w0.7/metrics/dev_30_src.jsonl` sha256 54cc92c0b82008f044a70bfdf1d42dccc1a6fbd7bb875aa7bcdd442ff33fb194
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/e1/T0_w0/metrics/dev_30.jsonl` sha256 cd8d083f11c7ec2072c9f93efa61bb5c688b5227c44d4e755faecb0ca613bfcd
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/e1/T0_w0/metrics/dev_30_src.jsonl` sha256 e589735ddd45ac2c66af5d14d1d8d30305f703e69396281350339ca62c2e6f46
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/e1/T0_w0_rx15/metrics/dev_30.jsonl` sha256 85a0d83c8a7f1a9e3cb1d2f7a5475337f18847523e480b04a7205d94cb19a6bd
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/e1/T0_w0_rx15/metrics/dev_30_src.jsonl` sha256 889c6d6628e1b4acaa9aae727b254eb4dc84a7fcf4e1016f3417a1ba44b81dde
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/r2_3/r2_full_cfg0_w0/metrics/dev_30.jsonl` sha256 0e81ef5aab3ee1ab76fefc98ee556cdc46129c765cb53791be0a70c8c43850e5
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/r2_3/r2_full_cfg0_w0/metrics/dev_30_src.jsonl` sha256 347c8d785816fa1382881aac0f787e767b402e5d3aeb7d9a54947a2b5bb5e96a
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/r2_3/r2_full_cfg0_w1/metrics/dev_30.jsonl` sha256 9b890b161d7c7a3d03b09f3563be1789ace753c4105c68fbd5d91214297f827a
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/r2_3/r2_full_cfg0_w1/metrics/dev_30_src.jsonl` sha256 72c767e7d3595a5a894ec824f3eec246299380a68900914743eddb30118bda75
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/r2_1/r2_1_c1_w0/metrics/dev_30.jsonl` sha256 e44e6eb6f344c8a09d09ea744cf658ce37317c38b4226c03aa9b52bb7c5bdd72
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/r2_1/r2_1_c1_w0/metrics/dev_30_src.jsonl` sha256 4a57fea3b0aa7bfda447b358fd0e51d60b9bcba92044e491d043c448e26c30c1
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/r2_1/r2_1_c1_w1/metrics/dev_30.jsonl` sha256 1ec7151df10ee6483e027ba09d23cf96d3b907dea0e67168ae28ffc93b3318eb
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/r2_1/r2_1_c1_w1/metrics/dev_30_src.jsonl` sha256 a56f1f1783b93d872c13f48a835f5f479b5cc00256eca227bae43546b728aff3
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/e2/r1k60_T0_w0/metrics/dev_30.jsonl` sha256 cc433e146cb8a6231ec0b9dcb2afa21d1493e5214ae0534ffe4317ab39a8c8ce
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/e2/r1k60_T0_w0/metrics/dev_30_src.jsonl` sha256 cb9cbb235d6ee4f2ffa49d4ee48caa4e5efb0f35c6ec75a5473cc9088716851b
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/e3/r1k100_ns0/metrics/dev_30.jsonl` sha256 7b7c54ae0fa7c70927b121e793b8ddce0b8b7eaf631277147ba7d8515f2cec83
- `/Users/harry/duplex/paper/mimi_vc/results/dev_eval/e3/r1k100_ns0/metrics/dev_30_src.jsonl` sha256 5a8ce2ddf0440a64584954b518e395851ad7db0f063a34d082f244322e962b8b
- `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/vctk2k.jsonl` sha256 bdbf36a32b61eff625e2acaf40163835582ca9e391079c11ca72e6bf51601c1d
- `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/ltc2k.jsonl` sha256 32fc920516f0b6e4d239ddc85994cca8f746538763e5ad71ab2e208203c56e45
- `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/vctk2k_source_E.json` sha256 ccbd53dfc507ad86b814a5e2cac2f8538f2bc7ca58a5d41f0f3c86e9627cb8ea
- `/Users/harry/duplex/paper/mimi_vc/results/r1_meta/pairs/dev.jsonl` sha256 abedac9696ec5c486d2b79f2256c955ec566f669df81524bc605fa25188133b9
- `/Users/harry/duplex/mvc/pairs/dev_s100.txt` sha256 fbd7b632b2fbef37e44f2e1e8458da5b8374226da4b071fb7ffae3ba0a314a8d
- `/Users/harry/duplex/mvc/TEST_RESULTS_mvc_v1.json` sha256 7674852b93814402a2e66e7aaf136ec8c61b7c4866953bdc46504f8154f46c40
