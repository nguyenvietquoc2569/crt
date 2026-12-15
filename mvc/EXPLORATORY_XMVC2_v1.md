# Exploratory addition X-mvc-2: mvc_v1 with one inference setting changed, on the test sets

Written 2026-12-16T05:07:34+07:00 by `mvc/analysis/analyze_xmvc2.py` (sha256 71905b2ba08c061164e287cfe13464dbe7c68331aec10d21a26642bc39d45e13; analyze_xmvc1.py d6243ad735dad2f3fd7b233908a9a98f2d2b8488e69194b260f0636f24eb73aa; analyze_mvc.py 9897f7e0e99fc6dbaf09d1ac12cf9b5dbb0b63afc3685741ee74501788a5958c; stats.py a7129260b3c1af19f11cff49d1c4fb0fda9c8da80b70584912e272d2032835d6; analyze_tests.py 03f2bbf76f79338a46c0ad191b59979c6358dd1f6c7aaee908508a927cf2a933; analyze_exploratory.py ac53e40bac8ca55bf6327f3dbea3bf09268994c0d46465931b585de49a10ced3). Crossed bootstrap B = 10000, seed 20260928: VCTK-2k independent, LTC-2k linked.

- **Exploratory (§9).** X-mvc-2 was decided on 15 Dec 2026, after the T1 results of mvc_v1 were known (DEVIATIONS_mvc_v1.md, "X-mvc-2"). It is in no hypothesis family of §5.
- **Descriptive only.** Estimates with 95 % CIs; nothing here is a test or a decision.
- **It never replaces or relabels a mvc_v1 result.** The mvc_v1 numbers below are computed from the T1 rows that TEST_RESULTS_mvc_v1.md analysed (same sha256), with the same functions and seed; the T1 results stand as reported there.
- Each variant is mvc_v1 with one inference setting changed; snapshot, code, per-pair seeds and every other setting are mvc_v1's: **mvc_v1_temp1**, starting noise of the target frames at temperature 1 instead of 0 (`temp` 0.0 → 1.0); **mvc_v1_norelax**, without the Mimi relax steps (0.15, twice) (`relax` 0.15 → 0.0).
- temp and relax were chosen on Dev with WavLM-SV and UTMOS, so ECAPA SIM and DNSMOS are the guard against tuning to these two predictors (§6.2).
- `mvc_r1_nosng` and the configurations R2 did not choose are not run on the test sets (§2.4, §9).
- Δ = variant − mvc_v1 per pair, over the endpoint's pairs where neither conversion failed; failed conversions are counted and, where the counts differ, shown at their worst case (§5.4).

## vctk2k, 30 s

### Levels (95 % CIs)

| System | rows (failed) | capped WER % | SIM | UTMOS | SIM_src | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|---|---|
| mvc_v1_temp1 | 2000 (0) | 2.46 [1.43, 3.60] | 0.887 [0.872, 0.902] | 3.681 [3.618, 3.743] | 0.703 [0.663, 0.741] | 0.471 [0.440, 0.502] | 3.140 [3.108, 3.175] | 3.713 [3.651, 3.777] |
| mvc_v1_norelax | 2000 (0) | 2.37 [1.51, 3.27] | 0.886 [0.872, 0.901] | 3.828 [3.749, 3.903] | 0.706 [0.667, 0.743] | 0.461 [0.432, 0.491] | 3.292 [3.259, 3.324] | 3.814 [3.759, 3.869] |
| mvc_v1 | 2000 (0) | 2.51 [1.63, 3.46] | 0.886 [0.871, 0.901] | 3.829 [3.750, 3.902] | 0.707 [0.668, 0.744] | 0.456 [0.426, 0.486] | 3.284 [3.252, 3.316] | 3.793 [3.734, 3.851] |

### Variant − mvc_v1, paired (95 % CIs)

| Variant | Quantity | variant | mvc_v1 | Δ [95 % CI] | SE | n pairs (failed variant/mvc_v1) | failed conversions at their worst case: Δ [95 % CI] |
|---|---|---|---|---|---|---|---|
| mvc_v1_temp1 | capped WER % | 2.46 | 2.51 | -0.04 [-0.77, 0.67] | 0.3626 | 1020 (0/0) | – |
| mvc_v1_temp1 | SIM | 0.887 | 0.886 | 0.001 [-0.004, 0.007] | 0.0030 | 2000 (0/0) | – |
| mvc_v1_temp1 | UTMOS | 3.681 | 3.829 | -0.148 [-0.211, -0.081] | 0.0331 | 2000 (0/0) | – |
| mvc_v1_temp1 | ECAPA SIM | 0.471 | 0.456 | 0.015 [0.003, 0.027] | 0.0060 | 2000 (0/0) | – |
| mvc_v1_temp1 | DNSMOS OVRL | 3.140 | 3.284 | -0.144 [-0.160, -0.128] | 0.0081 | 2000 (0/0) | – |
| mvc_v1_norelax | capped WER % | 2.37 | 2.51 | -0.14 [-0.42, 0.12] | 0.1327 | 1020 (0/0) | – |
| mvc_v1_norelax | SIM | 0.886 | 0.886 | 0.000 [-0.000, 0.001] | 0.0004 | 2000 (0/0) | – |
| mvc_v1_norelax | UTMOS | 3.828 | 3.829 | -0.000 [-0.012, 0.011] | 0.0059 | 2000 (0/0) | – |
| mvc_v1_norelax | ECAPA SIM | 0.461 | 0.456 | 0.005 [0.003, 0.007] | 0.0011 | 2000 (0/0) | – |
| mvc_v1_norelax | DNSMOS OVRL | 3.292 | 3.284 | 0.008 [0.004, 0.011] | 0.0019 | 2000 (0/0) | – |

### Acoustic guards (95 % CIs)

| System | rows (failed) | hnr | hnr_src | voiced_kept | f0_pcc | st_sd_ratio | rms_db_diff |
|---|---|---|---|---|---|---|---|
| mvc_v1_temp1 | 2000 (0) | 11.520 [10.768, 12.310] | 10.930 [10.083, 11.807] | 0.926 [0.916, 0.936] | 0.727 [0.682, 0.772] | 1.024 [0.886, 1.177] | 4.594 [3.133, 6.238] |
| mvc_v1_norelax | 2000 (0) | 11.430 [10.700, 12.196] | 10.930 [10.083, 11.807] | 0.925 [0.915, 0.935] | 0.761 [0.718, 0.803] | 0.987 [0.855, 1.140] | -6.571 [-8.084, -4.888] |
| mvc_v1 | 2000 (0) | 11.936 [11.199, 12.701] | 10.930 [10.083, 11.807] | 0.929 [0.919, 0.939] | 0.754 [0.711, 0.796] | 1.018 [0.881, 1.175] | -6.675 [-8.193, -4.994] |

## ltc2k, 30 s

### Levels (95 % CIs)

| System | rows (failed) | capped WER % | SIM | UTMOS | SIM_src | ECAPA SIM | DNSMOS OVRL | DNSMOS P808 |
|---|---|---|---|---|---|---|---|---|
| mvc_v1_temp1 | 1800 (0) | 2.40 [1.83, 3.04] | 0.930 [0.918, 0.940] | 3.699 [3.640, 3.753] | 0.686 [0.655, 0.718] | 0.637 [0.614, 0.659] | 3.167 [3.138, 3.195] | 3.802 [3.746, 3.855] |
| mvc_v1_norelax | 1800 (0) | 2.30 [1.71, 2.97] | 0.928 [0.916, 0.939] | 4.023 [3.965, 4.079] | 0.690 [0.659, 0.723] | 0.636 [0.615, 0.656] | 3.319 [3.290, 3.348] | 3.887 [3.836, 3.936] |
| mvc_v1 | 1800 (0) | 2.37 [1.78, 3.03] | 0.928 [0.917, 0.940] | 4.027 [3.973, 4.079] | 0.691 [0.661, 0.724] | 0.631 [0.610, 0.652] | 3.314 [3.284, 3.343] | 3.865 [3.811, 3.915] |

### Variant − mvc_v1, paired (95 % CIs)

| Variant | Quantity | variant | mvc_v1 | Δ [95 % CI] | SE | n pairs (failed variant/mvc_v1) | failed conversions at their worst case: Δ [95 % CI] |
|---|---|---|---|---|---|---|---|
| mvc_v1_temp1 | capped WER % | 2.40 | 2.37 | 0.02 [-0.30, 0.34] | 0.1620 | 1800 (0/0) | – |
| mvc_v1_temp1 | SIM | 0.930 | 0.928 | 0.001 [-0.002, 0.004] | 0.0015 | 1800 (0/0) | – |
| mvc_v1_temp1 | UTMOS | 3.699 | 4.027 | -0.328 [-0.365, -0.291] | 0.0186 | 1800 (0/0) | – |
| mvc_v1_temp1 | ECAPA SIM | 0.637 | 0.631 | 0.007 [-0.002, 0.015] | 0.0042 | 1800 (0/0) | – |
| mvc_v1_temp1 | DNSMOS OVRL | 3.167 | 3.314 | -0.147 [-0.165, -0.129] | 0.0091 | 1800 (0/0) | – |
| mvc_v1_norelax | capped WER % | 2.30 | 2.37 | -0.07 [-0.19, 0.05] | 0.0595 | 1800 (0/0) | – |
| mvc_v1_norelax | SIM | 0.928 | 0.928 | -0.001 [-0.001, -0.000] | 0.0003 | 1800 (0/0) | – |
| mvc_v1_norelax | UTMOS | 4.023 | 4.027 | -0.004 [-0.013, 0.005] | 0.0045 | 1800 (0/0) | – |
| mvc_v1_norelax | ECAPA SIM | 0.636 | 0.631 | 0.005 [0.004, 0.006] | 0.0006 | 1800 (0/0) | – |
| mvc_v1_norelax | DNSMOS OVRL | 3.319 | 3.314 | 0.005 [0.002, 0.009] | 0.0017 | 1800 (0/0) | – |

### Acoustic guards (95 % CIs)

| System | rows (failed) | hnr | hnr_src | voiced_kept | f0_pcc | st_sd_ratio | rms_db_diff |
|---|---|---|---|---|---|---|---|
| mvc_v1_temp1 | 1800 (0) | 12.467 [11.799, 13.146] | 13.358 [12.715, 14.017] | 0.943 [0.936, 0.950] | 0.849 [0.824, 0.871] | 1.016 [0.962, 1.074] | -0.156 [-0.370, 0.068] |
| mvc_v1_norelax | 1800 (0) | 12.967 [12.324, 13.609] | 13.358 [12.715, 14.017] | 0.938 [0.932, 0.944] | 0.880 [0.859, 0.899] | 0.989 [0.943, 1.036] | -10.751 [-11.104, -10.385] |
| mvc_v1 | 1800 (0) | 13.438 [12.791, 14.085] | 13.358 [12.715, 14.017] | 0.940 [0.934, 0.945] | 0.878 [0.857, 0.898] | 1.002 [0.956, 1.050] | -10.820 [-11.176, -10.452] |

## Natural-level leakage NL on VCTK-2k, 30 s (§3.3, computed by analyze_mvc.nl_family)

NL_g = mean over the stratum's pairs with a parallel recording P of SIM_src(system) − SIM_src(target_copy), paired per pair. Δ NL is the paired SIM_src difference variant − mvc_v1 over the same pairs; target_copy's term cancels pair by pair, so it equals NL(variant) − NL(mvc_v1) when neither system failed on the stratum's pairs.

| Stratum | pairs with P (no source E) | System | NL [95 % CI] | Δ NL [95 % CI] | n (failed variant/mvc_v1) |
|---|---|---|---|---|---|
| same | 491 (0) | mvc_v1_temp1 | 0.012 [-0.012, 0.034] | -0.008 [-0.016, 0.001] | 491 (0/0) |
| same | 491 (0) | mvc_v1_norelax | 0.019 [-0.002, 0.039] | -0.001 [-0.002, 0.000] | 491 (0/0) |
| same | 491 (0) | mvc_v1 | 0.019 [-0.001, 0.040] | – | – |
| cross | 489 (0) | mvc_v1_temp1 | 0.032 [0.002, 0.062] | 0.004 [-0.009, 0.018] | 489 (0/0) |
| cross | 489 (0) | mvc_v1_norelax | 0.027 [-0.003, 0.055] | -0.001 [-0.003, 0.001] | 489 (0/0) |
| cross | 489 (0) | mvc_v1 | 0.028 [-0.002, 0.056] | – | – |

## Inputs

- mvc_v1_temp1: `temp` 0.0 → 1.0, every other key of mvc_v1.json unchanged
- mvc_v1_norelax: `relax` 0.15 → 0.0, every other key of mvc_v1.json unchanged
- X-mvc-2 vctk2k: `job 426154 2026-12-16 02:10:51 snapshot sha256 f82d70cc9a6a66e842afe52bcb76cf10840c2bb0df77d159a49b27d026f1920b selection sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42`
- X-mvc-2 ltc2k: `job 427522 2026-12-16 04:27:16 snapshot sha256 f82d70cc9a6a66e842afe52bcb76cf10840c2bb0df77d159a49b27d026f1920b selection sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42`
- MimiFlow-VC T1 part t1: `job 6724 2026-10-28 12:13:43 selection sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42`
- MimiFlow-VC T1 part t2: `job 6761 2026-10-28 13:30:09 selection sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42`
- journal job M part t1: `job 4653 2026-10-20 06:45:22 selection sha256 9c7275f56ac5779235e5838304dbd4edfc319e53f6d4142c77fe537b938bc105`
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/cfg/mvc_v1_temp1.json` sha256 d9304a981c6796eefd4a39b33f94c21ca386733fd59ed4317517d6bf496d7dbf
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/cfg/mvc_v1_norelax.json` sha256 96907b26d50d10284243e60133b0d80853391cabe94f5de8ae3f1dc38d1a894e
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/snapshot.sha256` sha256 b7649650cba2a78dc4c8bdc687afc772aa31d0478702d06b6bcf787cff79d326
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/m/t1/metrics/vctk2k_30.jsonl` sha256 d3d0077f1944950aaba6a4b4f22823ec7aabaac26436c84ab28c21e23dae0179 (4000 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/m/t1/metrics/vctk2k_30_src.jsonl` sha256 b6e1ce955848eb58b0d919b8266130b575a890ecb2498cfed2e74d0456e3f1d4 (4000 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/x2/ecapa/vctk2k_30.jsonl` sha256 e61e87c1d5d3016ecb35b2acb772e5f2e04e5950db3694494c8f8348c337058c (4000 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/x2/ecapa/vctk2k_30_src.jsonl` sha256 4dac6a0df1612737fa1413d82c600ac111bf9045b4a77973c09f274d5007b31f (4000 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/dnsmos/vctk2k_30_mvc_v1_norelax.jsonl` sha256 2fbd4a410bceca3cb35f306afdbef96f4009dd28670edce740575f888510b176 (2000 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/dnsmos/vctk2k_30_mvc_v1_temp1.jsonl` sha256 8c0fe4c94cbfaac808b3afe7c608e58b301f058b44442d4941a4be69f872776b (2000 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/guard/vctk2k_30.jsonl` sha256 ca534c9560995eb7044c75bb593449df9f2e3f4e858197f053f969ed9600d513 (4000 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/m/t2/metrics/ltc2k_30.jsonl` sha256 49dc55019eed08fc6d5f8e807c3cc5e7a9f58faec07f0c117469f8937937c046 (3600 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/m/t2/metrics/ltc2k_30_src.jsonl` sha256 482b3e1c3c3f8ec124bc865879e73015fc19173b303e55da4713aef6bed4e1f6 (3600 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/x2/ecapa/ltc2k_30.jsonl` sha256 74009cc6498acae9ae1b6dcf9cbe15bf97b3431c0a2f4038bb80ab08c5243fae (3600 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/x2/ecapa/ltc2k_30_src.jsonl` sha256 89e97ae22b17349ec23172f35facb48761ee4e2170b09493b2a4bf3312604ece (3600 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/dnsmos/ltc2k_30_mvc_v1_norelax.jsonl` sha256 8ec1e7ec8ea07090b9deadd9b3b6a2ee649afaa7208c9cdaf630bce404092333 (1800 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/dnsmos/ltc2k_30_mvc_v1_temp1.jsonl` sha256 d4fc71c8d17d78dbd8ed82d879eba891ae0e354bf5d863eba079d44e4bfbae21 (1800 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/guard/ltc2k_30.jsonl` sha256 f89c423b8b1757c3ea6e4f12924b7e8affa48aef748c85c493ea631410e7a05f (3600 rows)
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/vctk2k.sha256` sha256 c8ef6a8ebf722a63e7e7156018079ef3dcf90d1981cab179a2c4730de363fb60
- X-mvc-2: `/Users/harry/duplex/paper/mimi_vc/results/xmvc2/ltc2k.sha256` sha256 e0895e8d026d7468664cc2ec965f9327a32b9685111a6a1bde19540259d422e6
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/vctk2k.jsonl` sha256 bdbf36a32b61eff625e2acaf40163835582ca9e391079c11ca72e6bf51601c1d
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/ltc2k.jsonl` sha256 32fc920516f0b6e4d239ddc85994cca8f746538763e5ad71ab2e208203c56e45
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/pairs/vctk2k_source_E.json` sha256 ccbd53dfc507ad86b814a5e2cac2f8538f2bc7ca58a5d41f0f3c86e9627cb8ea
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t1/metrics/vctk2k_30.jsonl` sha256 af3a938254acf692408d1c9da099337ff42ab1981bb3e8bd699c3de1831519f6 (29960 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/journal_extension/results/v1/m/t1/metrics/vctk2k_30_src.jsonl` sha256 43be5f1d6163f60f21d2c299b1d5d92945e99c54f074051ed7f666dace6ea285 (29960 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t1/metrics/vctk2k_30.jsonl` sha256 b84fe6fea87f051c7dc239149092cea9315bc2036dc80074c13d9ef0c332e462 (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t1/metrics/vctk2k_30_src.jsonl` sha256 c3be713cd8b69626d08f65b13cb4eeda0c861a83bee8dc2379c41afb5351270d (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/vctk2k_30.jsonl` sha256 6ed3653e44d9e9945a502d162e37f7ee33c257f1b43b035adb0a734eaac6bb1d (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/vctk2k_30_src.jsonl` sha256 33cfcabed0f130c9c7245be92550710f9c2c9aeab9fc73f5645e09c035a0ab2d (6000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/vctk2k_30_mvc_v1.jsonl` sha256 5b4829686b56e22339e24ad9b9fc12658c318af7eb137055b0f3dad9a62dae23 (2000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/guard/vctk2k_30.jsonl` sha256 fe06233f25a9604cfb259f803c11d0f33d8fbe9c172e6eff08e337eb6552fa38 (14000 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t2/metrics/ltc2k_30.jsonl` sha256 2384bf4277a023dd12581d6809a9d52b1c0d229ad0d68dad2f313802a9473aec (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/m/t2/metrics/ltc2k_30_src.jsonl` sha256 89820ec34ef16bb320d85ea160ef4af29120a79351e3e99dbefaeacb24611282 (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/ltc2k_30.jsonl` sha256 d697cab15a11fda50c5c8cb56095ecc0411eabd72a98e3b3856583ba9b2218b8 (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/x2/ecapa/ltc2k_30_src.jsonl` sha256 085f882d7cc8c87812867d3960497ea029eb62bab4bb1fa349e55898439f7ed1 (5400 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/dnsmos/ltc2k_30_mvc_v1.jsonl` sha256 5af011d32d9a9015e156302568ac214fa988a772b723e2ea8a4cdab7ec4faa1e (1800 rows)
- T1 and journal (inputs of TEST_RESULTS_mvc_v1): `/Users/harry/duplex/paper/mimi_vc/results/guard/ltc2k_30.jsonl` sha256 88a9aa098bfc7f33f34a623e069fc72ac1b0a0f63dd6315dae4f2b7669a225e6 (12600 rows)
- selection record cfg and T1 results: `/Users/harry/duplex/mvc/MVC_SELECTION_RECORD_v1_cfg/mvc_v1.json` sha256 00184073f7c3caae6551e76f38f2e4d508bbdc844488fd9cb63968b04db0fbbd
- selection record cfg and T1 results: `/Users/harry/duplex/mvc/TEST_RESULTS_mvc_v1.json` sha256 7674852b93814402a2e66e7aaf136ec8c61b7c4866953bdc46504f8154f46c40
