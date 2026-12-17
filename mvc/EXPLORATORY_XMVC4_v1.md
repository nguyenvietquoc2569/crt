# Exploratory addition X-mvc-4: a second training run of MimiFlow-VC on the test sets

Written 2026-12-18T04:04:56+07:00 by `mvc/analysis/analyze_xmvc4.py` (sha256 8660244b79cafb686edeab3ec5703e40107360bdec400624a04fed82a186f0bf; analyze_xmvc1.py d6243ad735dad2f3fd7b233908a9a98f2d2b8488e69194b260f0636f24eb73aa; analyze_mvc.py 9897f7e0e99fc6dbaf09d1ac12cf9b5dbb0b63afc3685741ee74501788a5958c; stats.py a7129260b3c1af19f11cff49d1c4fb0fda9c8da80b70584912e272d2032835d6; analyze_tests.py 03f2bbf76f79338a46c0ad191b59979c6358dd1f6c7aaee908508a927cf2a933; analyze_exploratory.py ac53e40bac8ca55bf6327f3dbea3bf09268994c0d46465931b585de49a10ced3). Crossed bootstrap B = 10000, seed 20260928: VCTK-2k independent, LTC-2k linked. 66 estimates of mvc_v1 and their intervals repeat TEST_RESULTS_mvc_v1.json.

- **Exploratory (§9).** X-mvc-4 was decided on 16 Dec 2026, after the T1 results of mvc_v1 were known (DEVIATIONS_mvc_v1.md, "X-mvc-4"). It is in no hypothesis family of §5.
- **Descriptive only.** Estimates with 95 % CIs; nothing here is a test or a decision.
- **It never replaces or relabels a mvc_v1 result.** The mvc_v1 numbers below are computed from the T1 rows that TEST_RESULTS_mvc_v1.md analysed (same sha256), with the same functions and seed, and repeat it; the T1 results stand as reported there.
- **mvc_r1s1** is a second network: R1's recipe trained once more with seed 1 instead of 0 and nothing else changed, at step 200k as mvc_v1 (`/datastore/ceai/crt/mimi_vc/data_storage/mvc/runs/r1s1/ema_0200000.pt`, sha256 1c01e852641172d1a59d9bd6b82da8377f9ba55bd1e522ccce2140a1122e322c). It converts with mvc_v1's frozen inference settings, which were chosen on Dev with the first network. No snapshot or setting was chosen for it, and it was not scored on Dev.
- The bootstrap draws speakers. The intervals do not contain the variation from one training run to the next, and one further run does not estimate it.
- Δ = mvc_r1s1 − mvc_v1 (or network − other system) per pair, over the endpoint's pairs where neither conversion failed; failed conversions are counted and, where the counts differ, shown at their worst case (§5.4).

## vctk2k, 30 s

### Levels (95 % CIs)

| System | rows (failed) | capped WER % | SIM | UTMOS | SIM_src | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|---|---|
| mvc_r1s1 | 2000 (0) | 2.18 [1.34, 3.13] | 0.881 [0.867, 0.896] | 3.854 [3.779, 3.926] | 0.710 [0.670, 0.747] | 0.435 [0.405, 0.466] | 3.285 [3.258, 3.312] | 3.791 [3.737, 3.845] |
| mvc_v1 | 2000 (0) | 2.51 [1.63, 3.46] | 0.886 [0.871, 0.901] | 3.829 [3.750, 3.902] | 0.707 [0.668, 0.744] | 0.456 [0.426, 0.486] | 3.284 [3.252, 3.316] | 3.793 [3.734, 3.851] |

### mvc_r1s1 − mvc_v1, paired (95 % CIs)

| Quantity | mvc_r1s1 | mvc_v1 | Δ [95 % CI] | SE | n pairs (failed mvc_r1s1/mvc_v1) | failed conversions at their worst case: Δ [95 % CI] |
|---|---|---|---|---|---|---|
| capped WER % | 2.18 | 2.51 | -0.32 [-0.97, 0.25] | 0.3059 | 1020 (0/0) | – |
| SIM | 0.881 | 0.886 | -0.005 [-0.008, -0.001] | 0.0019 | 2000 (0/0) | – |
| UTMOS | 3.854 | 3.829 | 0.025 [-0.002, 0.051] | 0.0137 | 2000 (0/0) | – |
| ECAPA SIM | 0.435 | 0.456 | -0.021 [-0.029, -0.013] | 0.0041 | 2000 (0/0) | – |
| DNSMOS OVRL | 3.285 | 3.284 | 0.001 [-0.010, 0.013] | 0.0059 | 2000 (0/0) | – |
| DNSMOS P808 | 3.791 | 3.793 | -0.002 [-0.016, 0.012] | 0.0072 | 2000 (0/0) | – |

### Acoustic guards (95 % CIs)

| System | rows (failed) | hnr | hnr_src | voiced_kept | f0_pcc | st_sd_ratio | rms_db_diff |
|---|---|---|---|---|---|---|---|
| mvc_r1s1 | 2000 (0) | 11.919 [11.221, 12.662] | 10.930 [10.083, 11.807] | 0.931 [0.922, 0.940] | 0.750 [0.706, 0.794] | 1.028 [0.887, 1.192] | -6.940 [-8.466, -5.248] |
| mvc_v1 | 2000 (0) | 11.936 [11.199, 12.701] | 10.930 [10.083, 11.807] | 0.929 [0.919, 0.939] | 0.754 [0.711, 0.796] | 1.018 [0.881, 1.175] | -6.675 [-8.193, -4.994] |

## ltc2k, 30 s

### Levels (95 % CIs)

| System | rows (failed) | capped WER % | SIM | UTMOS | SIM_src | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|---|---|
| mvc_r1s1 | 1800 (0) | 2.15 [1.64, 2.74] | 0.928 [0.915, 0.940] | 4.040 [3.990, 4.088] | 0.696 [0.667, 0.727] | 0.626 [0.604, 0.648] | 3.315 [3.286, 3.343] | 3.858 [3.805, 3.908] |
| mvc_v1 | 1800 (0) | 2.37 [1.78, 3.03] | 0.928 [0.917, 0.940] | 4.027 [3.973, 4.079] | 0.691 [0.661, 0.724] | 0.631 [0.610, 0.652] | 3.314 [3.284, 3.343] | 3.865 [3.811, 3.915] |

### mvc_r1s1 − mvc_v1, paired (95 % CIs)

| Quantity | mvc_r1s1 | mvc_v1 | Δ [95 % CI] | SE | n pairs (failed mvc_r1s1/mvc_v1) | failed conversions at their worst case: Δ [95 % CI] |
|---|---|---|---|---|---|---|
| capped WER % | 2.15 | 2.37 | -0.22 [-0.47, 0.01] | 0.1222 | 1800 (0/0) | – |
| SIM | 0.928 | 0.928 | -0.001 [-0.003, 0.001] | 0.0010 | 1800 (0/0) | – |
| UTMOS | 4.040 | 4.027 | 0.013 [-0.009, 0.035] | 0.0114 | 1800 (0/0) | – |
| ECAPA SIM | 0.626 | 0.631 | -0.005 [-0.010, -0.000] | 0.0025 | 1800 (0/0) | – |
| DNSMOS OVRL | 3.315 | 3.314 | 0.001 [-0.008, 0.010] | 0.0044 | 1800 (0/0) | – |
| DNSMOS P808 | 3.858 | 3.865 | -0.006 [-0.018, 0.005] | 0.0058 | 1800 (0/0) | – |

### Acoustic guards (95 % CIs)

| System | rows (failed) | hnr | hnr_src | voiced_kept | f0_pcc | st_sd_ratio | rms_db_diff |
|---|---|---|---|---|---|---|---|
| mvc_r1s1 | 1800 (0) | 13.336 [12.717, 13.968] | 13.358 [12.715, 14.017] | 0.940 [0.934, 0.946] | 0.876 [0.854, 0.896] | 0.986 [0.940, 1.035] | -11.278 [-11.617, -10.916] |
| mvc_v1 | 1800 (0) | 13.438 [12.791, 14.085] | 13.358 [12.715, 14.017] | 0.940 [0.934, 0.945] | 0.878 [0.857, 0.898] | 1.002 [0.956, 1.050] | -10.820 [-11.176, -10.452] |

## Natural-level leakage NL on VCTK-2k, 30 s (§3.3, computed by analyze_mvc.nl_family)

| Stratum | pairs with P (no source E) | NL mvc_r1s1 [95 % CI] | NL mvc_v1 [95 % CI] | Δ NL [95 % CI] | n (failed mvc_r1s1/mvc_v1) |
|---|---|---|---|---|---|
| same | 491 (0) | 0.022 [-0.001, 0.044] | 0.019 [-0.001, 0.040] | 0.003 [-0.005, 0.013] | 491 (0/0) |
| cross | 489 (0) | 0.037 [0.004, 0.069] | 0.028 [-0.002, 0.056] | 0.009 [-0.001, 0.020] | 489 (0/0) |

In the tables below, *interval* is the side of zero on which the 95 % CI lies, for mvc_v1 and for mvc_r1s1. It is not a decision: the decisions of T1 come from its tests with their corrections.

## Against CRT-AL (the quantities of H1), 30 s

The intervals of both networks lie on the same side of zero, or both across it, in 6 of 6 comparisons.

| T1 id | Set | Quantity | minus | mvc_v1: Δ [95 % CI] | mvc_r1s1: Δ [95 % CI] | interval mvc_v1 / mvc_r1s1 |
|---|---|---|---|---|---|---|
| H1-1 | vctk2k | capped WER % | cand_pm18_rq | -13.75 [-17.36, -10.44] | -14.08 [-17.78, -10.66] | below / below |
| H1-2 | ltc2k | capped WER % | cand_pm18_rq | -7.96 [-9.67, -6.42] | -8.18 [-9.86, -6.64] | below / below |
| H1-3 | vctk2k | SIM | cand_pm18_rq | 0.080 [0.052, 0.109] | 0.075 [0.048, 0.104] | above / above |
| H1-4 | ltc2k | SIM | cand_pm18_rq | 0.017 [0.009, 0.026] | 0.017 [0.008, 0.025] | above / above |
| H1-5 | vctk2k | UTMOS | cand_pm18_rq | 1.201 [1.132, 1.271] | 1.226 [1.160, 1.295] | above / above |
| H1-6 | ltc2k | UTMOS | cand_pm18_rq | 1.296 [1.216, 1.374] | 1.309 [1.232, 1.388] | above / above |

## Against the baselines (the quantities of S), 30 s

The intervals of both networks lie on the same side of zero, or both across it, in 21 of 24 comparisons.

| T1 id | Set | Quantity | minus | mvc_v1: Δ [95 % CI] | mvc_r1s1: Δ [95 % CI] | interval mvc_v1 / mvc_r1s1 |
|---|---|---|---|---|---|---|
| S-knnvc-1 | vctk2k | capped WER % | knnvc | -3.73 [-5.57, -2.13] | -4.05 [-5.96, -2.40] | below / below |
| S-knnvc-2 | ltc2k | capped WER % | knnvc | -1.42 [-1.95, -0.93] | -1.64 [-2.17, -1.15] | below / below |
| S-knnvc-3 | vctk2k | SIM | knnvc | -0.009 [-0.028, 0.009] | -0.013 [-0.034, 0.005] | across / across |
| S-knnvc-4 | ltc2k | SIM | knnvc | -0.001 [-0.007, 0.006] | -0.002 [-0.008, 0.005] | across / across |
| S-knnvc-5 | vctk2k | UTMOS | knnvc | 0.165 [0.092, 0.232] | 0.190 [0.124, 0.253] | above / above |
| S-knnvc-6 | ltc2k | UTMOS | knnvc | 0.190 [0.143, 0.236] | 0.203 [0.160, 0.246] | above / above |
| S-freevc-1 | vctk2k | capped WER % | freevc | 0.48 [-0.37, 1.27] | 0.15 [-0.75, 1.00] | across / across |
| S-freevc-2 | ltc2k | capped WER % | freevc | -0.16 [-0.65, 0.30] | -0.38 [-0.79, -0.01] | across / below |
| S-freevc-3 | vctk2k | SIM | freevc | -0.001 [-0.017, 0.014] | -0.006 [-0.022, 0.009] | across / across |
| S-freevc-4 | ltc2k | SIM | freevc | 0.031 [0.018, 0.047] | 0.030 [0.018, 0.047] | above / above |
| S-freevc-5 | vctk2k | UTMOS | freevc | -0.172 [-0.245, -0.102] | -0.147 [-0.214, -0.079] | below / below |
| S-freevc-6 | ltc2k | UTMOS | freevc | 0.007 [-0.052, 0.066] | 0.021 [-0.037, 0.079] | across / across |
| S-seedvc-1 | vctk2k | capped WER % | seedvc | -0.08 [-0.90, 0.71] | -0.41 [-1.27, 0.29] | across / across |
| S-seedvc-2 | ltc2k | capped WER % | seedvc | -0.13 [-0.50, 0.22] | -0.35 [-0.70, -0.05] | across / below |
| S-seedvc-3 | vctk2k | SIM | seedvc | -0.033 [-0.042, -0.025] | -0.038 [-0.047, -0.029] | below / below |
| S-seedvc-4 | ltc2k | SIM | seedvc | -0.018 [-0.023, -0.013] | -0.019 [-0.024, -0.013] | below / below |
| S-seedvc-5 | vctk2k | UTMOS | seedvc | 0.042 [-0.017, 0.105] | 0.067 [0.001, 0.136] | across / above |
| S-seedvc-6 | ltc2k | UTMOS | seedvc | -0.045 [-0.111, 0.018] | -0.032 [-0.093, 0.026] | across / across |
| S-facodec-1 | vctk2k | capped WER % | facodec | 0.06 [-0.85, 0.95] | -0.27 [-1.25, 0.68] | across / across |
| S-facodec-2 | ltc2k | capped WER % | facodec | 0.23 [-0.17, 0.62] | 0.00 [-0.34, 0.31] | across / across |
| S-facodec-3 | vctk2k | SIM | facodec | 0.010 [-0.001, 0.021] | 0.005 [-0.006, 0.017] | across / across |
| S-facodec-4 | ltc2k | SIM | facodec | 0.018 [0.008, 0.029] | 0.017 [0.006, 0.029] | above / above |
| S-facodec-5 | vctk2k | UTMOS | facodec | 0.201 [0.115, 0.288] | 0.226 [0.146, 0.309] | above / above |
| S-facodec-6 | ltc2k | UTMOS | facodec | 0.447 [0.367, 0.516] | 0.460 [0.388, 0.521] | above / above |

## SIM_src minus knnvc per stratum (the quantities of L), 30 s

The intervals of both networks lie on the same side of zero, or both across it, in 4 of 4 comparisons.

| T1 id | Set | Quantity | minus | mvc_v1: Δ [95 % CI] | mvc_r1s1: Δ [95 % CI] | interval mvc_v1 / mvc_r1s1 |
|---|---|---|---|---|---|---|
| L1s | vctk2k | SIM_src, same | knnvc | -0.030 [-0.051, -0.009] | -0.028 [-0.051, -0.006] | below / below |
| L1c | vctk2k | SIM_src, cross | knnvc | -0.028 [-0.069, 0.014] | -0.024 [-0.067, 0.019] | across / across |
| L2s | ltc2k | SIM_src, same | knnvc | -0.034 [-0.049, -0.022] | -0.028 [-0.042, -0.015] | below / below |
| L2c | ltc2k | SIM_src, cross | knnvc | -0.053 [-0.070, -0.037] | -0.051 [-0.067, -0.035] | below / below |

## ECAPA SIM (§6.1), 30 s

The intervals of both networks lie on the same side of zero, or both across it, in 9 of 10 comparisons.

| T1 id | Set | Quantity | minus | mvc_v1: Δ [95 % CI] | mvc_r1s1: Δ [95 % CI] | interval mvc_v1 / mvc_r1s1 |
|---|---|---|---|---|---|---|
| E-cand_pm18_rq-vctk2k | vctk2k | ECAPA SIM | cand_pm18_rq | 0.295 [0.259, 0.332] | 0.274 [0.240, 0.308] | above / above |
| E-knnvc-vctk2k | vctk2k | ECAPA SIM | knnvc | -0.191 [-0.220, -0.164] | -0.212 [-0.243, -0.182] | below / below |
| E-freevc-vctk2k | vctk2k | ECAPA SIM | freevc | -0.134 [-0.174, -0.097] | -0.155 [-0.198, -0.115] | below / below |
| E-seedvc-vctk2k | vctk2k | ECAPA SIM | seedvc | -0.271 [-0.295, -0.247] | -0.292 [-0.318, -0.266] | below / below |
| E-facodec-vctk2k | vctk2k | ECAPA SIM | facodec | -0.025 [-0.053, 0.005] | -0.047 [-0.075, -0.016] | across / below |
| E-cand_pm18_rq-ltc2k | ltc2k | ECAPA SIM | cand_pm18_rq | 0.176 [0.153, 0.199] | 0.171 [0.147, 0.195] | above / above |
| E-knnvc-ltc2k | ltc2k | ECAPA SIM | knnvc | -0.034 [-0.053, -0.014] | -0.039 [-0.059, -0.018] | below / below |
| E-freevc-ltc2k | ltc2k | ECAPA SIM | freevc | 0.156 [0.126, 0.187] | 0.151 [0.120, 0.183] | above / above |
| E-seedvc-ltc2k | ltc2k | ECAPA SIM | seedvc | -0.113 [-0.130, -0.096] | -0.117 [-0.135, -0.100] | below / below |
| E-facodec-ltc2k | ltc2k | ECAPA SIM | facodec | 0.062 [0.045, 0.080] | 0.057 [0.039, 0.076] | above / above |

## DNSMOS OVRL and P808 (§6.2), 30 s

The intervals of both networks lie on the same side of zero, or both across it, in 20 of 20 comparisons.

| T1 id | Set | Quantity | minus | mvc_v1: Δ [95 % CI] | mvc_r1s1: Δ [95 % CI] | interval mvc_v1 / mvc_r1s1 |
|---|---|---|---|---|---|---|
| D-OVRL-cand_pm18_rq-vctk2k | vctk2k | DNSMOS OVRL | cand_pm18_rq | 0.459 [0.428, 0.491] | 0.460 [0.428, 0.492] | above / above |
| D-P808-cand_pm18_rq-vctk2k | vctk2k | DNSMOS P808 | cand_pm18_rq | 0.549 [0.497, 0.600] | 0.547 [0.500, 0.595] | above / above |
| D-OVRL-knnvc-vctk2k | vctk2k | DNSMOS OVRL | knnvc | 0.076 [0.046, 0.105] | 0.077 [0.050, 0.105] | above / above |
| D-P808-knnvc-vctk2k | vctk2k | DNSMOS P808 | knnvc | 0.098 [0.057, 0.133] | 0.096 [0.059, 0.130] | above / above |
| D-OVRL-freevc-vctk2k | vctk2k | DNSMOS OVRL | freevc | 0.104 [0.068, 0.142] | 0.105 [0.072, 0.141] | above / above |
| D-P808-freevc-vctk2k | vctk2k | DNSMOS P808 | freevc | 0.018 [-0.017, 0.052] | 0.016 [-0.016, 0.049] | across / across |
| D-OVRL-seedvc-vctk2k | vctk2k | DNSMOS OVRL | seedvc | 0.049 [0.029, 0.069] | 0.050 [0.031, 0.070] | above / above |
| D-P808-seedvc-vctk2k | vctk2k | DNSMOS P808 | seedvc | 0.062 [0.023, 0.105] | 0.060 [0.019, 0.105] | above / above |
| D-OVRL-facodec-vctk2k | vctk2k | DNSMOS OVRL | facodec | 0.049 [0.018, 0.081] | 0.050 [0.021, 0.082] | above / above |
| D-P808-facodec-vctk2k | vctk2k | DNSMOS P808 | facodec | 0.116 [0.082, 0.149] | 0.113 [0.077, 0.149] | above / above |
| D-OVRL-cand_pm18_rq-ltc2k | ltc2k | DNSMOS OVRL | cand_pm18_rq | 0.399 [0.360, 0.438] | 0.400 [0.362, 0.439] | above / above |
| D-P808-cand_pm18_rq-ltc2k | ltc2k | DNSMOS P808 | cand_pm18_rq | 0.256 [0.210, 0.300] | 0.250 [0.205, 0.293] | above / above |
| D-OVRL-knnvc-ltc2k | ltc2k | DNSMOS OVRL | knnvc | -0.039 [-0.056, -0.022] | -0.038 [-0.055, -0.021] | below / below |
| D-P808-knnvc-ltc2k | ltc2k | DNSMOS P808 | knnvc | -0.094 [-0.121, -0.067] | -0.100 [-0.128, -0.073] | below / below |
| D-OVRL-freevc-ltc2k | ltc2k | DNSMOS OVRL | freevc | -0.001 [-0.027, 0.025] | -0.000 [-0.025, 0.025] | across / across |
| D-P808-freevc-ltc2k | ltc2k | DNSMOS P808 | freevc | -0.051 [-0.090, -0.015] | -0.057 [-0.096, -0.022] | below / below |
| D-OVRL-seedvc-ltc2k | ltc2k | DNSMOS OVRL | seedvc | -0.031 [-0.052, -0.011] | -0.030 [-0.050, -0.012] | below / below |
| D-P808-seedvc-ltc2k | ltc2k | DNSMOS P808 | seedvc | -0.108 [-0.134, -0.084] | -0.114 [-0.139, -0.090] | below / below |
| D-OVRL-facodec-ltc2k | ltc2k | DNSMOS OVRL | facodec | -0.009 [-0.031, 0.012] | -0.008 [-0.028, 0.011] | across / across |
| D-P808-facodec-ltc2k | ltc2k | DNSMOS P808 | facodec | -0.031 [-0.059, -0.005] | -0.037 [-0.066, -0.009] | below / below |

## Inputs

- training: `job 429577 2026-12-17 21:33:34 snapshot sha256 1c01e852641172d1a59d9bd6b82da8377f9ba55bd1e522ccce2140a1122e322c`
- snapshot: `/datastore/ceai/crt/mimi_vc/data_storage/mvc/runs/r1s1/ema_0200000.pt` sha256 1c01e852641172d1a59d9bd6b82da8377f9ba55bd1e522ccce2140a1122e322c
- normalisation statistics: `/datastore/ceai/crt/mimi_vc/data_storage/mvc/runs/r1s1/stats.npz` sha256 c37b4ac2f31a7fcb31bc9d7ee86fa013a560ccf7d26643108806e6fb25482939 (the second run's own)
- changed against mvc_v1.json: {'run_dir': ['/datastore/ceai/crt/mimi_vc/data_storage/mvc/runs/r1', '/datastore/ceai/crt/mimi_vc/data_storage/mvc/runs/r1s1']}
- X-mvc-4 vctk2k: `job 453396 2026-12-18 01:28:34 snapshot sha256 1c01e852641172d1a59d9bd6b82da8377f9ba55bd1e522ccce2140a1122e322c selection sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42`
- X-mvc-4 ltc2k: `job 455735 2026-12-18 03:36:01 snapshot sha256 1c01e852641172d1a59d9bd6b82da8377f9ba55bd1e522ccce2140a1122e322c selection sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42`
- MimiFlow-VC T1 part t1: `job 6724 2026-10-28 12:13:43 selection sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42`
- MimiFlow-VC T1 part t2: `job 6761 2026-10-28 13:30:09 selection sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42`
- journal job M part t1: `job 4653 2026-10-20 06:45:22 selection sha256 9c7275f56ac5779235e5838304dbd4edfc319e53f6d4142c77fe537b938bc105`
- journal job M part t2: `job 4656 2026-10-20 08:47:37 selection sha256 9c7275f56ac5779235e5838304dbd4edfc319e53f6d4142c77fe537b938bc105`
- journal job M part t4: `job 4672 2026-10-20 08:46:29 selection sha256 9c7275f56ac5779235e5838304dbd4edfc319e53f6d4142c77fe537b938bc105`
- journal job X2: `job 5067 2026-10-21 20:11:45 selection sha256 9c7275f56ac5779235e5838304dbd4edfc319e53f6d4142c77fe537b938bc105`
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/cfg/mvc_r1s1.json` sha256 72649a751319116593aca297583e2c8cc37b273be0fba55a4b92b02a61e0835b
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/snapshot.sha256` sha256 17eab9ac30d8150d39a4a1788d360f3dce90114dc19cc0000178eb1a74114f78
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/train.done` sha256 a50401dd17aaa62eac53377fef208571e1d376c68102e69f77dc1835ff223a83
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/m/t1/metrics/vctk2k_30.jsonl` sha256 d6df408e7f8da312a19a1f4a5fe8d3175cbaf6ec1ae1c9c8e8cdce9d50698c57 (2000 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/m/t1/metrics/vctk2k_30_src.jsonl` sha256 891bc3d0dfe63c96ae9d47f978ad09a2e8811507f517fb785a5672e4e5139107 (2000 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/x2/ecapa/vctk2k_30.jsonl` sha256 15644fa84b634fdb44e3c28fa7d4e39c52c451c266ede0546a58953f3f95cb4b (2000 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/x2/ecapa/vctk2k_30_src.jsonl` sha256 278908203ba3d0a3c8a7743c8ee7a3552399ffbdd6a0dedd2e41f7e9df507f75 (2000 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/dnsmos/vctk2k_30_mvc_r1s1.jsonl` sha256 f4b9635d5a4da7ccbafeb52a23147160d2fe17d35facdd3e3d46aa237e666e20 (2000 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/guard/vctk2k_30.jsonl` sha256 07f0f7f0341cfe07d3955026f5edfa442aab63daa9e7abbb0471b434c3706787 (2000 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/m/t2/metrics/ltc2k_30.jsonl` sha256 09fec51c84f9cea2acb6c3ffd8d80a122b24fd8ce6659b68be5293c927c2d68e (1800 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/m/t2/metrics/ltc2k_30_src.jsonl` sha256 582f11ae9eedf5d539bd9227d96ea3b8cf4dbce5511941a4ca000e26a36dbeaa (1800 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/x2/ecapa/ltc2k_30.jsonl` sha256 b717edd3161909aad1f63bb7139588a2f7485733f8972c05413d3dbea1d1d276 (1800 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/x2/ecapa/ltc2k_30_src.jsonl` sha256 b1dc1907c972a90940022bb87dd1306930e1c687291fb77f1129f7c46b90fa31 (1800 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/dnsmos/ltc2k_30_mvc_r1s1.jsonl` sha256 2d72f253eb090c444dc4135904bff508ef2afe5016969f8f34fe69c652fc4369 (1800 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/guard/ltc2k_30.jsonl` sha256 c307729865646b65efc9b147328a3a9f25bb7def70c7d88ad46fff37f5da463a (1800 rows)
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/vctk2k.sha256` sha256 e934794eafbce421a604a77021b28605e3dc9381d726f76b32a0c01df2a96eba
- X-mvc-4: `/Users/harry/duplex/paper/mimi_vc/results/xmvc4/ltc2k.sha256` sha256 a7cc49c327a1dd01119b5fed9c8fdab508d40896ad12139e8163bf6279bc291e
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/vctk2k.jsonl` sha256 bdbf36a32b61eff625e2acaf40163835582ca9e391079c11ca72e6bf51601c1d
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/ltc2k.jsonl` sha256 32fc920516f0b6e4d239ddc85994cca8f746538763e5ad71ab2e208203c56e45
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/vctk2k_source_E.json` sha256 ccbd53dfc507ad86b814a5e2cac2f8538f2bc7ca58a5d41f0f3c86e9627cb8ea
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t1/metrics/vctk2k_30.jsonl` sha256 b84fe6fea87f051c7dc239149092cea9315bc2036dc80074c13d9ef0c332e462 (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t1/metrics/vctk2k_30_src.jsonl` sha256 c3be713cd8b69626d08f65b13cb4eeda0c861a83bee8dc2379c41afb5351270d (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t1/metrics/vctk2k_30.jsonl` sha256 af3a938254acf692408d1c9da099337ff42ab1981bb3e8bd699c3de1831519f6 (29960 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t1/metrics/vctk2k_30_src.jsonl` sha256 43be5f1d6163f60f21d2c299b1d5d92945e99c54f074051ed7f666dace6ea285 (29960 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/vctk2k_30.jsonl` sha256 83aa2c300fcc6a8807203651ad8f290b4d57fc258551180c5a4d8141a08189e2 (8000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/vctk2k_30_src.jsonl` sha256 4488b8990c124119100ca6cab535d0120d9328dcab1bfe672e23b2ac3c41b2e1 (8000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/vctk2k_30.jsonl` sha256 6ed3653e44d9e9945a502d162e37f7ee33c257f1b43b035adb0a734eaac6bb1d (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/vctk2k_30_src.jsonl` sha256 33cfcabed0f130c9c7245be92550710f9c2c9aeab9fc73f5645e09c035a0ab2d (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/x2/ecapa/vctk2k_30.jsonl` sha256 49ec80df5d1c15c587548a02a5341cd79ece021c4b930be0d28c68db34954054 (16980 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/x2/ecapa/vctk2k_30_src.jsonl` sha256 c05f17fb92d6530f8f434cf86904983739b2bc09877e4ed47662f77e65954ed7 (16980 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_mvc_v1.jsonl` sha256 5b4829686b56e22339e24ad9b9fc12658c318af7eb137055b0f3dad9a62dae23 (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_cand_pm18_rq.jsonl` sha256 667cee4e2a21b04ad0b462fce411384ce6e51f42347d5b3c9b3e6e2400bee7c4 (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_knnvc.jsonl` sha256 fb92bdd46abb41f52d692c5063560bfdf503710047f71185c2b427da2a03955b (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_freevc.jsonl` sha256 dbe135811d8edb3fa297991e0cd590c376322c3f3053b4bb8adaf7219af1b180 (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_seedvc.jsonl` sha256 571a66a833135d95188595b6afe4659eb00503578e955c85e007be6d4f31b1e4 (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_facodec.jsonl` sha256 b77f0d55cdd6246c59cc3da6da3afaccce699523a9103d018f4ba21a725e725c (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/guard/vctk2k_30.jsonl` sha256 fe06233f25a9604cfb259f803c11d0f33d8fbe9c172e6eff08e337eb6552fa38 (14000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t2/metrics/ltc2k_30.jsonl` sha256 2384bf4277a023dd12581d6809a9d52b1c0d229ad0d68dad2f313802a9473aec (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t2/metrics/ltc2k_30_src.jsonl` sha256 89820ec34ef16bb320d85ea160ef4af29120a79351e3e99dbefaeacb24611282 (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t2/metrics/ltc2k_30.jsonl` sha256 cffd84042dfccb27469577e83852892286a4114c4065abcf17341ecff68fc7c0 (25200 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t2/metrics/ltc2k_30_src.jsonl` sha256 59c056a602b54cd054936446a11231914e755922a9e07a3a24eaaee146d7b206 (25200 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/ltc2k_30.jsonl` sha256 bf3ef807d33d0e41503b04cb154da95ab77ee0b76cf64dc2731f4ee7ef393043 (7200 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t4/metrics/ltc2k_30_src.jsonl` sha256 9396db596d7467abaf480b5f5a34a725999870ba39fd0f4923cdabd34380d29b (7200 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/ltc2k_30.jsonl` sha256 d697cab15a11fda50c5c8cb56095ecc0411eabd72a98e3b3856583ba9b2218b8 (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/ltc2k_30_src.jsonl` sha256 085f882d7cc8c87812867d3960497ea029eb62bab4bb1fa349e55898439f7ed1 (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/x2/ecapa/ltc2k_30.jsonl` sha256 0f0349de4ed93f743e5998d9886a5fcb0a83f454b02c1611e1e816ffc02155b8 (14400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/x2/ecapa/ltc2k_30_src.jsonl` sha256 7239f200016bd4c3ea1619968487b2e1a021db86264b53c307baf2b9ce6b39de (14400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_mvc_v1.jsonl` sha256 5af011d32d9a9015e156302568ac214fa988a772b723e2ea8a4cdab7ec4faa1e (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_cand_pm18_rq.jsonl` sha256 1a3995cd9fb57c2c849469c53b9ce8a09d02f6480d550c89a1ba91721b87525d (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_knnvc.jsonl` sha256 9da29ad7e1a9e54937595cd73cdbd1537b18822658f8b77296b95599ea47a479 (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_freevc.jsonl` sha256 c57c72e9a4146725ec6f921b1107eadbaa21ad4a0e54a2dffc598bcfe2180d03 (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_seedvc.jsonl` sha256 a245df7d99639745511b650f63898d2e2c6bf918569420f2c6d13c7e4c4e30f3 (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_facodec.jsonl` sha256 2b5852a55588eef07343141722af323162334d1ac2e40b77d31a74984b665697 (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/guard/ltc2k_30.jsonl` sha256 88a9aa098bfc7f33f34a623e069fc72ac1b0a0f63dd6315dae4f2b7669a225e6 (12600 rows)
- selection record cfg and T1 results: `/Users/harry/duplex/mvc/MVC_SELECTION_RECORD_v1_cfg/mvc_v1.json` sha256 00184073f7c3caae6551e76f38f2e4d508bbdc844488fd9cb63968b04db0fbbd
- selection record cfg and T1 results: `/Users/harry/duplex/mvc/TEST_RESULTS_mvc_v1.json` sha256 7674852b93814402a2e66e7aaf136ec8c61b7c4866953bdc46504f8154f46c40
