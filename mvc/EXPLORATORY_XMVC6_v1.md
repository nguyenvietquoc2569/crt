# X-mvc-6: training ablations on Dev (exploratory)

Computed 20 Dec 2026, 20:26 by `mvc/analysis/analyze_xmvc6.py`. Dev only, exploratory: the arms clean and nospk were planned before the tests (PLAN.md R3), their details and the other runs were fixed after the test results were known. Estimates with 95 % intervals over speakers; one training run per network; no test, no decision, no adjustment for the number of comparisons, and nothing is chosen from them.

Run names are network and settings. full: mvc_v1's network (R1) after 100k steps; clean: trained on the content of the recording itself instead of a perturbed copy; nospk: trained without the speaker vector; small: the size of the pilot network; seed1: the recipe of full with another seed (X-mvc-4's network after 100k steps); pilot: the pilot network after its 60k steps, with its own data and recipe. v1: mvc_v1's inference settings; ng: the same without guidance (CFG 0, no SNG); v1_t1: the same as v1 at temperature 1. No run here is mvc_v1, which is full after 200k steps.

## Training of the arms

| arm | changed settings | steps | resumed | logged steps with R1's batch and learning rate | last training loss | R1's at that step |
|---|---|---|---|---|---|---|
| clean | train_dirs /tmp/mvc_xmvc6_clean/train-clean-100,/tmp/mvc_xmvc6_clean/train-clean-360,/tmp/mvc_xmvc6_clean/train-other-500; val_dirs /tmp/mvc_xmvc6_clean/dev-clean; content cb0 | 100000 | 0 | 1000 of 1000 | 0.3419 | 0.3507 |
| nospk | spk 0 | 100000 | 0 | 1000 of 1000 | 0.3537 | 0.3507 |
| small | d 512; layers 8; heads 8 | 100000 | 0 | 1000 of 1000 | 0.4870 | 0.3507 |

## Levels

| run | WER (points) | SIM | UTMOS | DNSMOS overall | DNSMOS P.808 | ECAPA SIM | NL same gender | NL cross gender | SIM_src same gender | SIM_src cross gender | ECAPA SIM_src same gender | ECAPA SIM_src cross gender | HNR (dB) | Level over the source (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full_v1 | 2.07 | 0.911 | 3.647 | 3.290 | 3.775 | 0.495 | -0.024 | -0.000 | 0.778 | 0.597 | 0.131 | 0.084 | 11.2 | -6.5 |
| full_ng | 1.93 | 0.893 | 3.712 | 3.324 | 3.774 | 0.373 | 0.062 | 0.092 | 0.858 | 0.687 | 0.231 | 0.126 | 10.9 | -9.5 |
| clean_v1 | 2.07 | 0.802 | 3.459 | 3.260 | 3.759 | 0.341 | 0.066 | 0.255 | 0.864 | 0.849 | 0.191 | 0.191 | 10.5 | -9.3 |
| clean_ng | 2.33 | 0.744 | 3.558 | 3.274 | 3.747 | 0.210 | 0.125 | 0.326 | 0.916 | 0.916 | 0.338 | 0.346 | 10.7 | -9.8 |
| nospk_v1 | 2.02 | 0.909 | 3.674 | 3.298 | 3.760 | 0.468 | -0.008 | 0.004 | 0.793 | 0.600 | 0.136 | 0.088 | 11.5 | -7.6 |
| nospk_ng | 1.79 | 0.885 | 3.675 | 3.318 | 3.734 | 0.339 | 0.063 | 0.095 | 0.858 | 0.690 | 0.223 | 0.123 | 11.1 | -10.6 |
| small_v1 | 3.31 | 0.908 | 3.411 | 3.229 | 3.654 | 0.487 | -0.040 | -0.048 | 0.763 | 0.554 | 0.111 | 0.074 | 9.6 | -2.8 |
| small_ng | 3.20 | 0.882 | 3.672 | 3.262 | 3.719 | 0.367 | 0.030 | 0.051 | 0.829 | 0.650 | 0.183 | 0.111 | 9.6 | -5.8 |
| seed1_v1 | 2.16 | 0.914 | 3.679 | 3.285 | 3.773 | 0.486 | -0.018 | 0.009 | 0.785 | 0.606 | 0.130 | 0.084 | 11.1 | -7.2 |
| seed1_ng | 1.73 | 0.888 | 3.677 | 3.312 | 3.767 | 0.351 | 0.066 | 0.105 | 0.862 | 0.695 | 0.226 | 0.123 | 10.9 | -10.2 |
| pilot_v1 | 4.09 | 0.853 | 3.518 | 3.204 | 3.660 | 0.412 | -0.090 | -0.106 | 0.715 | 0.499 | 0.105 | 0.073 | 10.6 | -1.3 |
| pilot_ng | 3.20 | 0.840 | 3.784 | 3.259 | 3.719 | 0.296 | -0.011 | 0.002 | 0.784 | 0.603 | 0.159 | 0.102 | 10.8 | -3.3 |
| full_v1_t1 | 2.36 | 0.913 | 3.309 | 3.086 | 3.676 | 0.506 | -0.013 | 0.006 | 0.788 | 0.600 | 0.146 | 0.099 | 10.1 | 3.0 |
| small_v1_t1 | 5.79 | 0.889 | 2.357 | 2.534 | 3.323 | 0.462 | -0.040 | -0.039 | 0.757 | 0.557 | 0.110 | 0.070 | 5.2 | 3.4 |
| pilot_v1_t1 | 5.94 | 0.845 | 2.471 | 2.595 | 3.329 | 0.392 | -0.073 | -0.084 | 0.724 | 0.517 | 0.110 | 0.072 | 5.4 | 4.1 |

## Networks against full, and the pilot against small

The differences of `seed1` show how far two training runs of one recipe lie apart here.

| id | difference | WER (points) | SIM | ECAPA SIM | UTMOS | DNSMOS overall | DNSMOS P.808 |
|---|---|---|---|---|---|---|---|
| `clean.v1` | clean_v1 − full_v1 | +0.00 [-0.65, +0.81] | -0.109 [-0.151, -0.070] | -0.155 [-0.182, -0.125] | -0.188 [-0.235, -0.142] | -0.030 [-0.052, -0.011] | -0.016 [-0.045, +0.012] |
| `clean.ng` | clean_ng − full_ng | +0.40 [-0.36, +1.20] | -0.148 [-0.194, -0.106] | -0.163 [-0.183, -0.140] | -0.154 [-0.185, -0.121] | -0.049 [-0.072, -0.031] | -0.027 [-0.047, -0.008] |
| `nospk.v1` | nospk_v1 − full_v1 | -0.06 [-0.70, +0.59] | -0.002 [-0.006, +0.003] | -0.027 [-0.035, -0.019] | +0.027 [-0.004, +0.059] | +0.008 [-0.006, +0.023] | -0.015 [-0.034, +0.004] |
| `nospk.ng` | nospk_ng − full_ng | -0.14 [-0.71, +0.32] | -0.008 [-0.016, -0.002] | -0.034 [-0.044, -0.024] | -0.037 [-0.060, -0.015] | -0.006 [-0.017, +0.004] | -0.040 [-0.057, -0.023] |
| `small.v1` | small_v1 − full_v1 | +1.24 [+0.00, +2.80] | -0.003 [-0.011, +0.005] | -0.008 [-0.028, +0.011] | -0.236 [-0.276, -0.195] | -0.061 [-0.087, -0.037] | -0.121 [-0.158, -0.088] |
| `small.ng` | small_ng − full_ng | +1.27 [-0.09, +3.25] | -0.011 [-0.021, +0.001] | -0.006 [-0.029, +0.017] | -0.040 [-0.072, -0.008] | -0.061 [-0.081, -0.043] | -0.055 [-0.082, -0.026] |
| `seed1.v1` | seed1_v1 − full_v1 | +0.09 [-0.66, +0.99] | +0.003 [-0.000, +0.007] | -0.009 [-0.019, -0.001] | +0.032 [+0.003, +0.059] | -0.005 [-0.015, +0.006] | -0.002 [-0.015, +0.012] |
| `seed1.ng` | seed1_ng − full_ng | -0.20 [-0.86, +0.47] | -0.005 [-0.011, -0.000] | -0.021 [-0.033, -0.011] | -0.035 [-0.058, -0.012] | -0.012 [-0.022, -0.001] | -0.007 [-0.018, +0.005] |
| `pilot.v1` | pilot_v1 − full_v1 | +2.02 [+0.26, +4.25] | -0.058 [-0.075, -0.043] | -0.084 [-0.112, -0.056] | -0.129 [-0.179, -0.074] | -0.085 [-0.108, -0.062] | -0.115 [-0.152, -0.084] |
| `pilot.ng` | pilot_ng − full_ng | +1.27 [-0.10, +3.27] | -0.053 [-0.069, -0.036] | -0.077 [-0.105, -0.049] | +0.072 [+0.030, +0.115] | -0.065 [-0.085, -0.046] | -0.055 [-0.082, -0.030] |
| `pilot_small.v1` | pilot_v1 − small_v1 | +0.78 [-0.29, +2.13] | -0.056 [-0.070, -0.043] | -0.076 [-0.094, -0.055] | +0.107 [+0.055, +0.163] | -0.024 [-0.054, +0.005] | +0.006 [-0.026, +0.039] |
| `pilot_small.ng` | pilot_ng − small_ng | +0.00 [-0.96, +1.04] | -0.042 [-0.053, -0.032] | -0.071 [-0.092, -0.053] | +0.112 [+0.072, +0.152] | -0.003 [-0.024, +0.016] | +0.000 [-0.023, +0.025] |

| id | difference | NL same gender | NL cross gender | SIM_src same gender | SIM_src cross gender | ECAPA SIM_src same gender | ECAPA SIM_src cross gender |
|---|---|---|---|---|---|---|---|
| `clean.v1` | clean_v1 − full_v1 | +0.090 [+0.057, +0.126] | +0.255 [+0.201, +0.303] | +0.086 [+0.056, +0.119] | +0.252 [+0.199, +0.301] | +0.059 [+0.039, +0.080] | +0.107 [+0.076, +0.137] |
| `clean.ng` | clean_ng − full_ng | +0.062 [+0.033, +0.097] | +0.235 [+0.172, +0.303] | +0.059 [+0.033, +0.089] | +0.229 [+0.167, +0.299] | +0.107 [+0.087, +0.132] | +0.220 [+0.196, +0.246] |
| `nospk.v1` | nospk_v1 − full_v1 | +0.015 [+0.007, +0.025] | +0.004 [-0.005, +0.014] | +0.015 [+0.007, +0.026] | +0.003 [-0.006, +0.011] | +0.005 [-0.006, +0.015] | +0.003 [-0.003, +0.010] |
| `nospk.ng` | nospk_ng − full_ng | +0.001 [-0.007, +0.008] | +0.004 [-0.006, +0.016] | +0.000 [-0.004, +0.005] | +0.003 [-0.004, +0.013] | -0.008 [-0.018, +0.002] | -0.003 [-0.010, +0.006] |
| `small.v1` | small_v1 − full_v1 | -0.017 [-0.032, -0.002] | -0.047 [-0.062, -0.033] | -0.015 [-0.029, -0.001] | -0.043 [-0.058, -0.029] | -0.020 [-0.035, -0.008] | -0.010 [-0.019, -0.001] |
| `small.ng` | small_ng − full_ng | -0.032 [-0.044, -0.020] | -0.041 [-0.055, -0.028] | -0.029 [-0.039, -0.019] | -0.037 [-0.047, -0.027] | -0.048 [-0.059, -0.037] | -0.015 [-0.027, -0.004] |
| `seed1.v1` | seed1_v1 − full_v1 | +0.006 [-0.000, +0.013] | +0.010 [+0.003, +0.017] | +0.007 [+0.001, +0.013] | +0.010 [+0.003, +0.017] | -0.001 [-0.008, +0.006] | -0.000 [-0.005, +0.005] |
| `seed1.ng` | seed1_ng − full_ng | +0.004 [-0.002, +0.009] | +0.013 [+0.003, +0.026] | +0.004 [-0.001, +0.009] | +0.009 [+0.000, +0.018] | -0.005 [-0.013, +0.002] | -0.003 [-0.009, +0.005] |
| `pilot.v1` | pilot_v1 − full_v1 | -0.066 [-0.090, -0.042] | -0.105 [-0.132, -0.080] | -0.063 [-0.084, -0.043] | -0.098 [-0.122, -0.075] | -0.026 [-0.044, -0.009] | -0.011 [-0.026, +0.003] |
| `pilot.ng` | pilot_ng − full_ng | -0.073 [-0.090, -0.058] | -0.089 [-0.105, -0.072] | -0.074 [-0.087, -0.061] | -0.084 [-0.098, -0.069] | -0.072 [-0.095, -0.052] | -0.024 [-0.039, -0.010] |
| `pilot_small.v1` | pilot_v1 − small_v1 | -0.049 [-0.069, -0.031] | -0.058 [-0.084, -0.033] | -0.048 [-0.068, -0.030] | -0.055 [-0.078, -0.032] | -0.006 [-0.022, +0.009] | -0.001 [-0.010, +0.008] |
| `pilot_small.ng` | pilot_ng − small_ng | -0.041 [-0.055, -0.028] | -0.048 [-0.065, -0.031] | -0.044 [-0.058, -0.031] | -0.047 [-0.064, -0.030] | -0.024 [-0.045, -0.006] | -0.009 [-0.018, -0.001] |

`PLAN.md` R3 predicted that the cross-gender SIM_src of `clean` is 0.02 to 0.05 higher, and does not say with which guidance. Measured: +0.229 [+0.167, +0.299] without guidance, +0.252 [+0.199, +0.301] with mvc_v1's settings.

## Guidance, and temperature 0 against 1

| id | difference | WER (points) | SIM | ECAPA SIM | UTMOS | DNSMOS overall | DNSMOS P.808 |
|---|---|---|---|---|---|---|---|
| `guid.full` | full_v1 − full_ng | +0.14 [-0.29, +0.59] | +0.018 [+0.006, +0.031] | +0.123 [+0.104, +0.141] | -0.065 [-0.104, -0.031] | -0.034 [-0.048, -0.020] | +0.001 [-0.022, +0.026] |
| `guid.clean` | clean_v1 − clean_ng | -0.26 [-0.95, +0.41] | +0.058 [+0.043, +0.075] | +0.131 [+0.110, +0.152] | -0.099 [-0.133, -0.066] | -0.015 [-0.026, -0.003] | +0.012 [-0.006, +0.032] |
| `guid.nospk` | nospk_v1 − nospk_ng | +0.23 [-0.33, +0.95] | +0.025 [+0.013, +0.038] | +0.129 [+0.109, +0.149] | -0.000 [-0.045, +0.042] | -0.020 [-0.037, -0.002] | +0.026 [+0.004, +0.049] |
| `guid.small` | small_v1 − small_ng | +0.12 [-1.09, +1.16] | +0.026 [+0.016, +0.036] | +0.120 [+0.097, +0.144] | -0.260 [-0.308, -0.217] | -0.034 [-0.052, -0.015] | -0.065 [-0.091, -0.036] |
| `guid.seed1` | seed1_v1 − seed1_ng | +0.43 [-0.27, +1.28] | +0.027 [+0.015, +0.041] | +0.135 [+0.114, +0.154] | +0.002 [-0.037, +0.037] | -0.027 [-0.043, -0.013] | +0.006 [-0.016, +0.026] |
| `guid.pilot` | pilot_v1 − pilot_ng | +0.89 [-0.14, +2.15] | +0.013 [-0.001, +0.026] | +0.116 [+0.090, +0.140] | -0.266 [-0.305, -0.229] | -0.055 [-0.071, -0.039] | -0.060 [-0.088, -0.035] |
| `temp.full` | full_v1 − full_v1_t1 | -0.29 [-1.17, +0.65] | -0.002 [-0.007, +0.002] | -0.010 [-0.026, +0.005] | +0.338 [+0.306, +0.371] | +0.203 [+0.187, +0.221] | +0.099 [+0.080, +0.118] |
| `temp.small` | small_v1 − small_v1_t1 | -2.48 [-5.21, -0.39] | +0.019 [+0.010, +0.028] | +0.025 [+0.004, +0.047] | +1.054 [+0.991, +1.120] | +0.695 [+0.646, +0.746] | +0.332 [+0.298, +0.365] |
| `temp.pilot` | pilot_v1 − pilot_v1_t1 | -1.84 [-4.54, +0.58] | +0.008 [-0.003, +0.018] | +0.019 [-0.003, +0.042] | +1.047 [+0.976, +1.124] | +0.610 [+0.563, +0.658] | +0.331 [+0.296, +0.368] |

| id | difference | NL same gender | NL cross gender | SIM_src same gender | SIM_src cross gender | ECAPA SIM_src same gender | ECAPA SIM_src cross gender |
|---|---|---|---|---|---|---|---|
| `guid.full` | full_v1 − full_ng | -0.086 [-0.109, -0.063] | -0.092 [-0.107, -0.076] | -0.080 [-0.102, -0.060] | -0.090 [-0.106, -0.075] | -0.099 [-0.117, -0.081] | -0.042 [-0.054, -0.028] |
| `guid.clean` | clean_v1 − clean_ng | -0.058 [-0.082, -0.038] | -0.072 [-0.106, -0.047] | -0.053 [-0.074, -0.036] | -0.067 [-0.099, -0.044] | -0.147 [-0.160, -0.134] | -0.155 [-0.174, -0.137] |
| `guid.nospk` | nospk_v1 − nospk_ng | -0.072 [-0.093, -0.051] | -0.092 [-0.110, -0.074] | -0.065 [-0.084, -0.047] | -0.090 [-0.108, -0.073] | -0.087 [-0.103, -0.069] | -0.035 [-0.047, -0.024] |
| `guid.small` | small_v1 − small_ng | -0.071 [-0.094, -0.047] | -0.098 [-0.117, -0.079] | -0.066 [-0.087, -0.045] | -0.096 [-0.112, -0.079] | -0.071 [-0.090, -0.053] | -0.037 [-0.050, -0.024] |
| `guid.seed1` | seed1_v1 − seed1_ng | -0.084 [-0.109, -0.060] | -0.096 [-0.115, -0.076] | -0.077 [-0.099, -0.057] | -0.089 [-0.104, -0.073] | -0.096 [-0.115, -0.076] | -0.039 [-0.054, -0.026] |
| `guid.pilot` | pilot_v1 − pilot_ng | -0.079 [-0.100, -0.057] | -0.108 [-0.128, -0.088] | -0.070 [-0.090, -0.051] | -0.104 [-0.121, -0.087] | -0.054 [-0.075, -0.033] | -0.028 [-0.042, -0.015] |
| `temp.full` | full_v1 − full_v1_t1 | -0.011 [-0.019, -0.002] | -0.007 [-0.017, +0.004] | -0.010 [-0.019, -0.001] | -0.004 [-0.012, +0.006] | -0.014 [-0.031, -0.001] | -0.015 [-0.027, -0.003] |
| `temp.small` | small_v1 − small_v1_t1 | -0.001 [-0.014, +0.014] | -0.009 [-0.024, +0.008] | +0.006 [-0.010, +0.021] | -0.003 [-0.017, +0.012] | +0.001 [-0.021, +0.018] | +0.004 [-0.013, +0.019] |
| `temp.pilot` | pilot_v1 − pilot_v1_t1 | -0.017 [-0.032, -0.002] | -0.022 [-0.038, -0.006] | -0.010 [-0.024, +0.005] | -0.019 [-0.032, -0.004] | -0.005 [-0.026, +0.014] | +0.001 [-0.014, +0.015] |

## Differences between these effects

| id | what differs | SIM | UTMOS | DNSMOS overall | DNSMOS P.808 | SIM_src same gender | SIM_src cross gender |
|---|---|---|---|---|---|---|---|
| `guid.clean` | guidance: clean minus full | +0.039 [+0.025, +0.056] | -0.035 [-0.081, +0.012] | +0.019 [+0.002, +0.036] | +0.011 [-0.013, +0.035] | +0.027 [+0.018, +0.037] | +0.023 [-0.008, +0.045] |
| `guid.nospk` | guidance: nospk minus full | +0.006 [+0.000, +0.014] | +0.064 [+0.029, +0.101] | +0.015 [+0.002, +0.026] | +0.025 [+0.008, +0.043] | +0.015 [+0.006, +0.025] | -0.000 [-0.008, +0.007] |
| `guid.small` | guidance: small minus full | +0.008 [-0.001, +0.016] | -0.196 [-0.234, -0.156] | +0.000 [-0.016, +0.017] | -0.065 [-0.097, -0.032] | +0.014 [+0.004, +0.023] | -0.006 [-0.018, +0.007] |
| `guid.seed1` | guidance: seed1 minus full | +0.008 [+0.003, +0.014] | +0.066 [+0.032, +0.101] | +0.007 [-0.007, +0.019] | +0.005 [-0.011, +0.021] | +0.003 [-0.003, +0.009] | +0.001 [-0.008, +0.009] |
| `guid.pilot` | guidance: pilot minus full | -0.006 [-0.016, +0.003] | -0.201 [-0.247, -0.154] | -0.021 [-0.039, -0.002] | -0.060 [-0.094, -0.028] | +0.010 [-0.002, +0.022] | -0.014 [-0.029, +0.000] |
| `temp.size` | temperature: small minus full (the size) | +0.021 [+0.013, +0.030] | +0.716 [+0.665, +0.772] | +0.491 [+0.442, +0.544] | +0.232 [+0.201, +0.264] | +0.015 [-0.001, +0.030] | +0.001 [-0.010, +0.012] |
| `temp.recipe` | temperature: pilot minus small (data, recipe and steps) | -0.011 [-0.021, -0.002] | -0.007 [-0.050, +0.038] | -0.085 [-0.115, -0.053] | -0.001 [-0.036, +0.034] | -0.015 [-0.027, -0.004] | -0.016 [-0.028, -0.004] |

## Harmonics-to-noise ratio and level

| id | difference | HNR (dB) | Level over the source (dB) |
|---|---|---|---|
| `clean.v1` | clean_v1 − full_v1 | -0.7 [-0.9, -0.4] | -2.7 [-3.2, -2.3] |
| `clean.ng` | clean_ng − full_ng | -0.2 [-0.4, +0.0] | -0.3 [-0.7, +0.1] |
| `nospk.v1` | nospk_v1 − full_v1 | +0.3 [+0.1, +0.5] | -1.1 [-1.4, -0.8] |
| `nospk.ng` | nospk_ng − full_ng | +0.2 [-0.0, +0.4] | -1.1 [-1.3, -0.8] |
| `small.v1` | small_v1 − full_v1 | -1.6 [-1.9, -1.3] | +3.7 [+3.4, +4.0] |
| `small.ng` | small_ng − full_ng | -1.3 [-1.7, -1.0] | +3.7 [+3.4, +3.9] |
| `seed1.v1` | seed1_v1 − full_v1 | -0.1 [-0.2, +0.0] | -0.7 [-0.9, -0.5] |
| `seed1.ng` | seed1_ng − full_ng | -0.1 [-0.2, +0.0] | -0.6 [-0.8, -0.5] |
| `pilot.v1` | pilot_v1 − full_v1 | -0.6 [-1.1, -0.2] | +5.2 [+4.7, +5.7] |
| `pilot.ng` | pilot_ng − full_ng | -0.2 [-0.5, +0.2] | +6.2 [+5.9, +6.4] |
| `pilot_small.v1` | pilot_v1 − small_v1 | +1.0 [+0.7, +1.2] | +1.5 [+0.9, +2.0] |
| `pilot_small.ng` | pilot_ng − small_ng | +1.2 [+1.0, +1.4] | +2.5 [+2.2, +2.8] |
| `guid.full` | full_v1 − full_ng | +0.3 [+0.0, +0.5] | +3.0 [+2.6, +3.3] |
| `guid.clean` | clean_v1 − clean_ng | -0.2 [-0.4, -0.1] | +0.5 [+0.4, +0.7] |
| `guid.nospk` | nospk_v1 − nospk_ng | +0.4 [+0.2, +0.6] | +3.0 [+2.6, +3.3] |
| `guid.small` | small_v1 − small_ng | -0.0 [-0.2, +0.2] | +3.0 [+2.6, +3.3] |
| `guid.seed1` | seed1_v1 − seed1_ng | +0.2 [+0.0, +0.4] | +2.9 [+2.6, +3.2] |
| `guid.pilot` | pilot_v1 − pilot_ng | -0.2 [-0.4, +0.0] | +2.0 [+1.7, +2.4] |
| `temp.full` | full_v1 − full_v1_t1 | +1.1 [+0.8, +1.4] | -9.5 [-9.8, -9.2] |
| `temp.small` | small_v1 − small_v1_t1 | +4.4 [+4.1, +4.7] | -6.2 [-6.5, -5.9] |
| `temp.pilot` | pilot_v1 − pilot_v1_t1 | +5.2 [+4.8, +5.7] | -5.4 [-5.7, -5.1] |

## Inputs

- `paper/mimi_vc/results/xmvc6/xmvc6.sha256` 34cd99906b45492eac44017859db894be8c0d3feedf85e5c7e67f4c3b0936177
- `paper/mimi_vc/results/xmvc6/done` 37a6c48d12e9de01b48ef30b01f512195a6f873de49e6a4db3c529c2eff5e9ea
- `paper/mimi_vc/results/xmvc6/pairs_dev.jsonl` abedac9696ec5c486d2b79f2256c955ec566f669df81524bc605fa25188133b9
- `paper/mimi_vc/results/xmvc6/cfg/full_v1.json` f6c373f2c9a88eb5eb85b61e52a7ffdb3555703f62e7a75e279c6a7eb8e290e5
- `paper/mimi_vc/results/xmvc6/cfg/full_ng.json` 7797fe7ddf5c529f63f154132bdcec41bf736e2a7c666abcbb8ed64fd9533862
- `paper/mimi_vc/results/xmvc6/cfg/clean_v1.json` 73d22f85ecc1e448717de3b99e219c74b08f9b97aeecbe338d44bbdba0162d88
- `paper/mimi_vc/results/xmvc6/cfg/clean_ng.json` 4f8e33143c3d418618081b8c25641ebfcb358321f4662c8bbf3c0b12b5dc28ad
- `paper/mimi_vc/results/xmvc6/cfg/nospk_v1.json` eb4f2c634109286847470019cccb9ce53eda285f66e53b720f60590d387c27be
- `paper/mimi_vc/results/xmvc6/cfg/nospk_ng.json` 0ee695fd6b679894f028788eed2c326523f97be5d99b26c340bdb17deffa8777
- `paper/mimi_vc/results/xmvc6/cfg/small_v1.json` 11067a26a15e24bba6ca7d89fa81d9a87241ddd2fdd7e5d57fa2b718b3a152fd
- `paper/mimi_vc/results/xmvc6/cfg/small_ng.json` fde2620dd5e9289a656c3d2645236be15dc0ef1cf3c480821c7866f953b8854f
- `paper/mimi_vc/results/xmvc6/cfg/seed1_v1.json` c1da4c4111674de21d31df3e242efd3f4a53b91d4b7d751d9eee3dd70e604a0f
- `paper/mimi_vc/results/xmvc6/cfg/seed1_ng.json` 0ff108cf528ad121d0db12cd3e7177eefda990f6f3b1013c49d43794dfa25c3c
- `paper/mimi_vc/results/xmvc6/cfg/pilot_v1.json` 41bbf4a8305c00ab2f2fdb051cb1b2961a269fe2dbf994d22cee250afbb6e96e
- `paper/mimi_vc/results/xmvc6/cfg/pilot_ng.json` a41883956c9e7a94863d635c93daac72e7ce66cff24a03247dbde34889ef910f
- `paper/mimi_vc/results/xmvc6/cfg/full_v1_t1.json` 40adc3c6a8ec49e2bc49bf1cbe84d018e82b0b3179c214e6f74b6d1f919d9580
- `paper/mimi_vc/results/xmvc6/cfg/small_v1_t1.json` 59767d581bdd2135cb182bc81e87be51c0673ed0418268626b7544b9268b144d
- `paper/mimi_vc/results/xmvc6/cfg/pilot_v1_t1.json` c41f84b13342d30a22b9a34bdbd26684fe6a504fb1056ea61841400f4a6b7d3b
- `paper/mimi_vc/results/xmvc6/metrics/dev_30.jsonl` 01c56ed0ed44e6b6f9f90d8b21331cd5210768740f5ff710db53317104552226
- `paper/mimi_vc/results/xmvc6/metrics/dev_30_src.jsonl` 65006f1a8922d1a9aa123bf74779e9b567ca57aa4374b73d36d91d3a40af8230
- `paper/mimi_vc/results/xmvc6/ecapa/dev_30.jsonl` ad4ec116a790e74e1fee81ea75c2b72ba5740f0f9319aed07a6d87b932660734
- `paper/mimi_vc/results/xmvc6/ecapa/dev_30_src.jsonl` 86433cf767732af7c13641510df6e801f1e227f5e78a07b2adf4e6baf4ebf76b
- `paper/mimi_vc/results/xmvc6/guard/dev_30.jsonl` 80237510e37ea54f7b0957a86331524f057e09203e8732874aa812c9c6925e6a
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_full_v1.jsonl` 4f20fd60d1439b940c8726f22e793498ab0d050dd354059f5acd291067a3a007
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_full_ng.jsonl` 3f05e680cd6121c34b8139e1b79c0dbfd1f4ddb1ca78db82d303b4ddb51d5697
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_clean_v1.jsonl` da4854f939ad89ed9e7bdf5dad6fa91ab57ec8cd9fa0d7b1e77f736fc9995517
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_clean_ng.jsonl` 5d35bc02ae155a93c638475c2622b57d2d18bf20865577ffeecc66480dec52b4
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_nospk_v1.jsonl` c0a77bfafd342d53e11f1b490f95b807d9628396db3e0722027d47098cd90de7
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_nospk_ng.jsonl` 50ad883940d64ba48e2465a4d6e5d80f4a08c16368fd589c5ebac73d8480694a
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_small_v1.jsonl` d1ce8c792371bdb4839d2ba9208941f6c7dd452cac7fe60fe00f8f512dc2c470
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_small_ng.jsonl` 704b2fd15bc6668cf403382c4ef8c354465a40eaf0803fae5283eadb0b4ab966
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_seed1_v1.jsonl` 93d990f4cb25cfcdbd877f7a453893c04061d52e731412be4ecdbddf084785ae
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_seed1_ng.jsonl` 5eaf579addae6c25a1a734900ebb27026291c03ce8f76e95b48010ef22c3cfa8
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_pilot_v1.jsonl` d461d5aa884bb98ec0b0552419193a8ec2eb56eb832bfb95c16e1a8fb54b303f
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_pilot_ng.jsonl` fdb9ea9a747a8028f33215bd59be7e9fdc41cbdd2151e61a1d3c0233536fedf6
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_full_v1_t1.jsonl` d2b0a7b234375d04a1577f5cf289ce7067d8202dc40b03aa0416b76b0923a04c
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_small_v1_t1.jsonl` 2dfcf84ce755331bb8371d78df71ac55680b82b27178e1f429956dd098b8291e
- `paper/mimi_vc/results/xmvc6/dnsmos/dev_30_pilot_v1_t1.jsonl` f58aaeda9ae8d75edcf6c69970feab3ce4120adbf94f1736d32b82f04ea1866c
- `paper/mimi_vc/manuscript/03_results/sources_ceai/runs/r1/args.json` 2bb570f3a5a00dbc0ec3c15e149351aa6f07085eb00406d97f023d4225e673e6
- `paper/mimi_vc/manuscript/03_results/sources_ceai/runs/r1/train.log` 1e66819f739f94978c8154157ac159f3188b7b4eccebbde80d9ad3a6f2e69e15
- `paper/mimi_vc/results/xmvc6/runs/clean/args.json` fd2b07545dd4aea19ff6623213824c7611c2880e6f50ad7106a3bf5b971229bd
- `paper/mimi_vc/results/xmvc6/runs/clean/train.log` 7ad8089ed2fc7f927280de7b7dc65940805fba82e6164e4a607fafa506f3c2a4
- `paper/mimi_vc/results/xmvc6/clean.done` bf2ec295c7a67c6daa1796dd76dd8a35eb5641d76b036a202868637e89e27d54
- `paper/mimi_vc/results/xmvc6/runs/nospk/args.json` 5a98844ece710e971e95ff9e9d289660392e8987a1155386c4f6c44a9cdc8180
- `paper/mimi_vc/results/xmvc6/runs/nospk/train.log` 06e48aa20d561df356f6fb44cb3a1902b78bdda406099228248146e44b8484c0
- `paper/mimi_vc/results/xmvc6/nospk.done` 618eeea1f76012eac574d8bf40d074b205118784fffaba16ca95f92ed0e3492c
- `paper/mimi_vc/results/xmvc6/runs/small/args.json` cfe52a4b07cdec0d8deefdea26676189d71ddbe4a78ba9b117d4c8757af00956
- `paper/mimi_vc/results/xmvc6/runs/small/train.log` 62291714dee30bd2c6ebe43ebb771b260890db184f799d52da8a839743f4ca92
- `paper/mimi_vc/results/xmvc6/small.done` 2e5bc5099b5f7a3ff00e0165357e3863ae03eb15645e1f61db19a4cd67f60d39
- `paper/mimi_vc/results/r1_meta/pairs/dev.jsonl` abedac9696ec5c486d2b79f2256c955ec566f669df81524bc605fa25188133b9
- `paper/mimi_vc/results/r2/controls_metrics_src.jsonl` 4f11b82e480630697b683ee38c5e76bf30e9a9a231587a9e2d08c78f95262289
