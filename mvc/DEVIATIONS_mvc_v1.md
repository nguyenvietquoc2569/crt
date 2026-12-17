# MimiFlow-VC: deviations and freeze log (analysis plan v1)

Records required by `mvc/ANALYSIS_PLAN_mvc_v1.md` §8.4 step 7 and §10. Times are +07:00.

## Freeze log

- 27 Oct 2026 16:28: the analysis plan was frozen by the corresponding author, Quoc Nguyen. The author's decisions are in §11 of the plan.
- 27 Oct 2026 16:30:29: the plan was pushed to the public repository https://github.com/nguyenvietquoc2569/crt as commit 1cf96fc on branch `mvc-v1-freeze`, with the annotated tag `analysis-plan-mvc-v1`. The plan's sha256 is 46f2b586640fb5a7fee6654343a5403a4f93e96d5e7b1558219f701755bfcd86.
- 28 Oct 2026 01:51:42: the first R2 job was submitted (R2.0, job 6625, TAG r2_0). This was after the push of the analysis-plan tag at 27 Oct 16:30:29.
- 28 Oct 2026 06:21:09: the selection record was pushed to https://github.com/nguyenvietquoc2569/crt as commit 3a2b9b6 on branch `mvc-v1-freeze`, with the annotated tag `mvc-selection-record-v1`. `MVC_SELECTION_RECORD_v1.md` has sha256 9f939ae6fb138010b46d4a2060d4c1158fd6cb2f2df7e7c7f4522b188d746a42. mvc_v1 is cfg1_w1 (fallback F). The R1 run files were hashed by R1x (job 6658) at 06:19:29, before it wrote anything.
- 28 Oct 2026 07:22:10: the first T1 job was submitted (job 6663, `job_t1_conv.slurm` with ONLY=vctk2k, through `submit_t1.sh`). This was after the push of the selection record at 06:21:09. Its checks of the push line, `mvc_selection.env` against the record, the snapshot, the describe() commit and the 21 frozen ceai files passed.

## Deviations

None so far.

## Operational notes (not deviations)

Choices on points the plan leaves open, fixed before any T1 metric exists (28 Oct 2026, about 08:45).

1. **T1 jobs** (`mvc/jobs/job_t1_{conv,metrics,ecapa}.slurm`, `t1_lib.sh`, `t1_check.py`, `submit_t1.sh`; commit 3a2b9b6).
   - `conv.done` is `$T/conv/conv.done`. It is written once every manifest has a row per pair. Remaining error rows are failed conversions (§5.4), and the job then converts nothing more.
   - Scorer drift checks (§8.3) run at the start of each metrics part (ECAPA, then WavLM-SV, UTMOS and Whisper) and again in the ECAPA job. Each writes its own file under `$T/drift/`, named by job and restart count.
     - WavLM-SV and UTMOS must be equal to the last digit.
     - "At least 31 of 32" is read as at least 31 rows on which both Whisper hypotheses (large-v3 and base) are identical.
     - The 32 ECAPA rows are X2's first 32 VCTK-2k rows without error.
   - All three jobs check `DESCRIBE_COMMIT` and the frozen files, not only the conversion job. The ECAPA job waits for the three `m.done` files (the §8.1 order).
   - `acoustic_guard.py`'s printed means go to /dev/null, and the summary file of means it writes is deleted unread.
2. **DNSMOS on the Mac** (`mvc/analysis/dnsmos_t1.py`, with tests).
   - It reads only `pair_id`, `system` and `wav` of the 30 s metric rows.
   - The journal rows on the Mac still name `/datastore/nvquoc/crt`, which moved to `/datastore/ceai/crt` on 21 Oct (benchmark/DEVIATIONS_v1.md item 4), so that prefix is mapped.
   - It copies each (set, system) batch of WAVs read-only from ceai into `MR/wav/` below its absolute ceai path, runs the frozen `dnsmos.py --norm_lufs -26`, deletes the summary file of means unread, and deletes the batch's WAVs. The Mac has about 17 GiB free, not enough for all 38,000 WAVs; ceai keeps the originals.
3. **R1x at 250k (§4.10), exploratory: the snapshot is unusable** (28 Oct 2026, 21:30).
   - **What happened.** Training had one transient loss spike at step ~239.4k: loss 1.80 over 100 steps, gradient norm 251 before clipping (normally about 0.2). The live model recovered within about 300 steps, and its validation loss stayed normal (0.320–0.334).
   - **The EMA was corrupted.** Its validation loss was 0.3147 at 238k (R1 at 200k: 0.3158), then 0.78 at 244k, 41.6 at 248k and 40.4 at 250k. It has been falling since: 0.47 at 260k, 0.35 at 266k.
   - **Result.** The Dev-S100 run of `ema_0250000.pt` (job 6885) gives WER 94–96 %, SIM 0.59–0.60 and UTMOS 1.26 at both settings. This measures the corrupted average, not longer training. It is reported as such.
   - **What stays as planned.** The 300k evaluation runs as planned. Its `val_loss_ema` is reported beside it, to show whether the EMA has recovered. No other snapshot is evaluated, and mvc_v1 is not affected: R1 had no such spike, its largest gradient norm being 2.46 during warm-up.

4. **R1x at 300k (§4.10), exploratory, and the X-mvc-1 decision** (29 Oct 2026, committed 04:18:08 as 7d4054f).
   - **Run.** R1x finished at step 300k (job 6658). Its EMA recovered from the spike of item 3: `val_loss_ema` 0.3101 at 300k (R1 at 200k: 0.3158). The Dev-S100 runs of `ema_0300000.pt` (TAG r1x300, submitted 04:10:23) give, against R1 at 200k:
     - reference setting (CFG 0, SNG 1.0): WER 2.34 → 1.75, SIM 0.903 → 0.901, UTMOS 3.874 → 3.904, SIM_src 0.689 → 0.694;
     - mvc_v1's setting (CFG 1, SNG 1.0): WER 1.46 → 2.92, SIM 0.909 → 0.905, UTMOS 3.887 → 3.949, SIM_src 0.683 → 0.686.
   - **Decision on X-mvc-1, made before any other R1x Dev number is read.** X-mvc-1 runs: R1x's 300k snapshot on VCTK-2k and LTC-2k at 30 s, with mvc_v1's frozen inference settings, after T1 is complete and recorded (done: de81e24).
     - **Why.** At the freeze the author asked to see the most this training reaches. The Dev-S100 numbers show higher UTMOS and flat SIM, and only a test-set run can tell whether that holds there.
     - **How it is reported.** Descriptively, with CIs only and in its own section. It never replaces or relabels a mvc_v1 result, as §4.10 fixes.

5. **X-mvc-1 jobs and analysis** (`mvc/jobs/job_xmvc1.slurm`, `xmvc1_check.py`, `submit_xmvc1.sh`; `mvc/analysis/dnsmos_xmvc1.py`, `analyze_xmvc1.py`; tests `mvc/tests/test_xmvc1.py`). They were written, reviewed and fixed before any X-mvc-1 output existed.
   - **Jobs.** One job per set (`ONLY=vctk2k|ltc2k`), writing only under `$MVC/xmvc1`. Each job refuses unless T1's five done files name the selection record.
   - **Settings.** The cfg is mvc_v1.json with only `run_dir` (→ `runs/r1x`) and `ckpt` (→ `ema_0300000.pt`) changed. `snapshot.sha256` holds the snapshot and `runs/r1x/stats.npz`, which must equal R1's frozen `stats.npz` (f6aae232…).
   - **Conversions.** These follow §5.4 through `$X/conv/<set>.conv.done`: retries only until every pair has been attempted.
   - **Checks before scoring.** The ECAPA smoke test, the ECAPA drift check and the WavLM/UTMOS/Whisper drift check all run first, as in T1. The scorer commands are T1's.
   - **Outputs.**
     - Per-set ECAPA savedirs and guard scratch folders; the guard means are deleted unread; `ECAPA_RESCORE=1` as in T1.
     - A copy list `$X/<set>.sha256` is written before the done line, which reads `job <id> <date> snapshot sha256 <sha> selection sha256 <record>`.
   - **On the Mac.** DNSMOS runs with `dnsmos_t1.py`'s code, checked by sha256, and its rows are copied back to ceai. The analysis is descriptive, with CIs only and no p values or Holm, and writes `mvc/EXPLORATORY_XMVC1_v1.{md,json}`.

## After the T1 analysis (28 Oct 2026, 23:20)

The analysis ran once, 22:42:57–22:43:30 (log `analyze_mvc_run.log`, sha256 cf406e19…). Its output was committed unchanged as de81e24 (`TEST_RESULTS_mvc_v1.md` d2a7cace…, `.json` 7674852b…).

An independent check followed. It recomputed every level and difference from the rows, re-derived every decision from the plan, and audited the inputs; each candidate problem then had an adversarial re-check. It found no difference in any number or decision, and re-running `analyse()` in memory reproduces the JSON exactly. The results file is not regenerated. Its notes are recorded here.

1. **Order of DNSMOS (§8.1, §8.2).** DNSMOS ran on the Mac, as §3.7 and the selection record fix, so it ran after the copy of the T1 tree to the Mac and not before it as the §8.1 list has it.
   - Copy: 21:05, 74 files, list `t1_copy.sha256` sha256 47e667f3f667a1dedef804d2a67c1c8b7b494ee8ecd7548b0492b578e26d65f3, every entry verified.
   - Driver `dnsmos_t1.py` (sha256 bfd93a3d…), frozen `dnsmos.py` (330b1d35…), `--norm_lufs -26`, 21:06–22:40; 38,000 rows, 0 errors (log sha256 6dd8ce17…).
   - Environment: uvx, Python 3.13.13, numpy 2.5.4, soundfile 0.14.0, soxr 1.1.0, librosa 1.0.0, onnxruntime 1.31.1, pyloudnorm 0.2.0. These versions were read back at 23:15 from the same cached environment.
   - The scored WAVs were deleted on the Mac after each batch; ceai keeps them.
   - The 40 DNSMOS files (rows and inputs) were copied back to ceai `$T/dnsmos/` with identical sha256 (list `dnsmos.sha256`, sha256 fd6ce481743fa5127497949b60011bb3611b03716c6e412ab110d9474a97fec0, in `$T/mac_logs/` with the two logs and the copy list).
2. **Done markers.** `analyze_mvc.py` checks the `m.done` files of parts t1–t3. It does not read the MimiFlow-VC `x2/x2.done` or `guard/guard.done`. Both name the record sha256 9f939ae6… (job 6841, 16:16:44 and 16:36:06).
3. **Dev counterparts of family RB (§4.6).** The results file gives no Dev value beside the RB rows. §4.6 names the full-Dev numbers at 3, 30 and 180 s as RB's Dev counterparts, while §4.9 asks for Dev-900 values beside test numbers, and Dev-900 exists only at 30 s. `analyze_mvc.py` left them out by design (its tests, commit bb925c7). They are in the selection record (`rb_dev_counterparts`), cfg1_w1 on full Dev at 3 / 30 / 180 s:
   - WER 1.90 / 1.84 / 2.05;
   - SIM 0.879 / 0.912 / 0.918;
   - UTMOS 3.801 / 3.865 / 3.861.
   The paper shows them labelled "full Dev, selected on Dev".
4. **Wording for the paper (§7.2, §5.2).**
   - The leakage sentence names the strata as test IDs; the paper writes "same-gender and cross-gender".
   - As §7.2 requires, angle 4 of PLAN §6.2 is presented as a measurement.
   - The Wilcoxon p and r_rb of NL, L and NI are in the JSON only.
5. **Erratum of times.** Operational notes 1–2 say "about 08:45"; they were committed at 08:34:59 (e9eab38), after the first T1 jobs had started (07:22) and before any T1 metric existed. Item 3 of the operational notes says "21:30"; it was committed at 21:05:32 (b724a21).

## X-mvc-1 (29 Oct 2026, exploratory, §4.10)

- **Jobs.** On ceai: job 6996 (VCTK-2k, submitted 05:12:55, done 06:27:35) and job 7002 (LTC-2k, submitted 06:17:57, done 07:30:13).
  - 3,800 conversions, 0 failed, 0 scoring errors.
  - Every ECAPA and WavLM/UTMOS/Whisper drift check passed exactly.
  - Snapshot sha256 e668c87e…, stats.npz R1's (f6aae232…).
- **Copy and DNSMOS.** The copy to the Mac (22 files) matches both per-set sha256 lists. DNSMOS: 3,800 rows, 0 errors. The rows were copied back to ceai `$MVC/xmvc1/dnsmos/` (list `dnsmos.sha256` 16e679d5…, verified there).
- **Analysis.** `analyze_xmvc1.py` ran at 07:59:15 and wrote `EXPLORATORY_XMVC1_v1.md` (sha256 5d9beb4e74a82f56983ab1cf0fec9b96c6f77ba4171a3ba3761e171f254a5afb) and `.json` (21100ecaeff5613b3597c058d443038dd37d613564087d5814cd7184b14af6ad), committed unchanged. Its UTMOS, SIM and DNSMOS OVRL differences were recomputed independently from the rows and match.

## X-mvc-2 (15 Dec 2026, exploratory, §9)

- **Decision** (the author, 15 Dec 2026, 12:14, at Gate 1 of the paper; logged here before any output exists). X-mvc-2 runs two variants of mvc_v1 on VCTK-2k and LTC-2k at 30 s:
  - `mvc_v1_temp1`: starting noise of the target frames at temperature 1 instead of 0 (`temp` 0.0 → 1.0);
  - `mvc_v1_norelax`: without the Mimi relax steps (`relax` 0.15 → 0.0).

  Each changes that one key of the record's mvc_v1.json. The snapshot, the code, the pairs, the seed of each pair and every other setting are mvc_v1's. The comparator is mvc_v1 as T1 converted and scored it.
  - **Why.** The paper reports both settings as part of the method. Their effect has been measured only on Dev-S100, where they were chosen, and with the 29.7M-parameter pilot p6_V: UTMOS 2.49 → 3.52 from temp 1 to temp 0 (CFG 0.7), and 3.63 → 3.77 from relax (temp 0, CFG 0).
  - **What §9 allows.** A later test-set run of another variant is exploratory. It is logged before any of its output exists, changes no decision of §7 and is never promoted to the headline. `temp` and `relax` were fixed before R2 (§0.3 row 2), so neither variant is a configuration that R2 tried and did not choose, and neither is one of PLAN.md's R3 ablations.
  - **What is not run.** The author had also accepted a run without source-negative guidance (CFG 1, SNG 0). That is R2.1's `cfg1_w0`, and §2.4 and §9 keep every configuration that R2 did not choose off the test sets, as they do `mvc_r1_nosng`. §0.3 row 16 has the run without SNG on full Dev only. The proposal put to the author quoted the sentence of §9 on later runs but not the one before it. The effect of SNG is therefore reported from full Dev.
  - **What was known when this was decided.** All T1 results of mvc_v1, and X-mvc-1.
  - **How it is reported.** Descriptively, with 95 % CIs only and in its own section. It never replaces or relabels a mvc_v1 result.
- **Jobs and analysis** (`mvc/jobs/job_xmvc2.slurm`, `xmvc2_check.py`, `submit_xmvc2.sh`; `mvc/analysis/dnsmos_xmvc2.py`, `analyze_xmvc2.py`; tests `mvc/tests/test_xmvc2.py`). They are X-mvc-1's (operational note 5) for two systems, with T1's scorer commands and the frozen scripts unchanged. What differs:
  - One job per set converts and scores both variants and writes only under `$MVC/xmvc2`. It refuses unless the log on ceai has this section.
  - **Reconversion control.** mvc_v1 was converted on 28 Oct. So each job first converts the set's first 16 pairs again with mvc_v1.json. They must have T1's conv_cfg, and either T1's audio exactly or a difference at least 40 dB below the signal. Otherwise nothing is converted.
  - `$X/conv/<set>.<variant>.conv.done` applies §5.4 to each variant: no retry once every pair has been attempted.
  - **Check of the analysis on real rows.** With X-mvc-1's rows in place of `mvc_v1_temp1` and mvc_v1's T1 rows in place of `mvc_v1_norelax`, `analyze_xmvc2.py` gives every level, guard, difference and NL of `EXPLORATORY_XMVC1_v1.json`, and differences of exactly 0.
- **Runs (16 Dec 2026).** On ceai: job 426154 (VCTK-2k, started 15 Dec 23:56, done 16 Dec 02:10:51) and job 427522 (LTC-2k, submitted 02:11:16, done 04:27:16).
  - 7,600 conversions, 0 failed, 0 scoring errors, no step failed.
  - The reconversion control gave T1's audio exactly on 16 of 16 pairs in both jobs. Every ECAPA and WavLM/UTMOS/Whisper drift check passed exactly.
  - Snapshot sha256 f82d70cc…, stats.npz R1's (f6aae232…).
- **Copy and DNSMOS.** The copy to the Mac matches both per-set sha256 lists (24 files). DNSMOS: 7,600 rows, 0 errors. The rows were copied back to ceai `$MVC/xmvc2/dnsmos/` (list `dnsmos.sha256` 8f15a530…, verified there).
- **Analysis.** `analyze_xmvc2.py` ran on 16 Dec at 05:07:34 and wrote `EXPLORATORY_XMVC2_v1.md` (sha256 afc995448ddf53867dc81b68cf73553a7dbf281ad75bd63060b063155abccd76) and `.json` (0540f85fcd34fbb64fefcfc69d4f385fb5bbd1700e40be4c6b2d6d391bcf4d8f), committed unchanged. A second program, written separately and with its own random numbers, gives the same 20 paired differences and 8 values of NL from the rows; the ends of its intervals differ by at most 3.5 % of their width.
- **What it shows (descriptive).** The gain from temperature 0 on Dev-S100 is there on both test sets, but it is smaller: temperature 1 changes UTMOS by −0.148 (VCTK-2k) and −0.328 (LTC-2k) and DNSMOS OVRL by −0.144 and −0.147, with no clear change of WER, SIM or NL; ECAPA SIM is 0.015 [0.003, 0.027] higher at temperature 1 on VCTK-2k. The gain from relax on Dev-S100 is not there: without relax UTMOS changes by −0.000 and −0.004, and DNSMOS OVRL (+0.008 and +0.005) and ECAPA SIM (+0.005 on both sets) are slightly higher. The outputs at temperature 0 are also about 11 dB quieter than at temperature 1; X-mvc-3 scores both at equal loudness. The paper reports this next to the Dev effects.

## X-mvc-3 (16 Dec 2026, exploratory, §9)

- **Decision** (16 Dec 2026, 02:05, made by Claude while the paper was being written, under the author's mandate of 25 Oct 2026 to run this paper's experiments without asking; logged here before any output exists). X-mvc-3 scores speech that exists already once more with UTMOS and WavLM-SV: every clip as it is and at −26 LUFS. It converts nothing.
  - **Why.** §3.1 scores every clip at its own level, neither model normalises its input, and the systems differ in level (§3.8). mvc_v1 is the quietest: 3.7 dB (CRT-AL) to 15.6 dB (knnvc) below the other systems on VCTK-2k and 7.5 dB (CRT-AL) to 13.3 dB (knnvc) below them on LTC-2k. On Dev-S100, scaling p6_V's output up by 3.3 dB to the level of its source (`r5pre/T0_w0_rms`) changed UTMOS by −0.013, so a quieter clip can score slightly higher. DNSMOS, which is computed at −26 LUFS (§3.7), does not follow UTMOS against knnvc on LTC-2k (§6.2). The runs compared on Dev differ in level too.
  - **What is expected.** In both models the first convolution has no bias, and each of its channels is normalised over the clip (GroupNorm with one group per channel). A constant gain therefore acts only through the small constant of that normalisation. The effect should be small, and larger for quieter clips.
  - **What was known when this was decided.** All T1 results, X-mvc-1, the levels above and the Dev result. X-mvc-2's rows for VCTK-2k had just been written on ceai and had not been read.
  - **Added 16 Dec 2026, 02:26, with X-mvc-3 still waiting for X-mvc-2 and none of its output in existence.** UTMOS was trained on speech whose volume had been normalised (Saeki et al., Interspeech 2022, §4.1; the paper gives no level). Scoring at the clips' own level, as §3.1 fixes, therefore departs from the training condition of the predictor for every system, and the scores at −26 LUFS are nearer to it. §9 still applies: the scores of §3.1 stand, and those at equal loudness stay exploratory whatever their direction.
  - **What §9 allows.** The analysis is exploratory. It changes no decision of §7 and is never promoted to the headline; the scores of §3.1 stand.
  - **How it is reported.** Descriptively, with 95 % CIs only, in its own section and whatever its direction: for every comparison the difference at the clips' own level, the difference at −26 LUFS and the change between the two.
- **What is scored** (`mvc/jobs/xmvc3_loudness.py`, `work()`): 37,980 clips.
  - On VCTK-2k and LTC-2k at 30 s: mvc_v1, CRT-AL, the four baselines, the natural source, X-mvc-2's two variants and, on VCTK-2k, the natural recording P behind NL.
  - On Dev: the ten runs behind the paper's statements on temperature, relax, source-negative guidance and the size of the network.
  - Each clip is loaded as T1 loaded it. Its scores at its own level must repeat the stored ones within 0.001 on every row, or the job stops. The clip at −26 LUFS is the same clip times one constant gain (`normalize_lufs` of the frozen `dnsmos.py`).
  - The reference recordings behind SIM and SIM_src keep their own level. WER and ECAPA are not scored again.
- **Jobs and analysis** (`mvc/jobs/job_xmvc3.slurm`, `submit_xmvc3.sh`; `mvc/analysis/analyze_xmvc3.py`; tests `mvc/tests/test_xmvc3.py`).
  - One job, after X-mvc-2. It writes only under `$MVC/xmvc3` and refuses unless the log on ceai has this section.
  - The intervals come from the frozen `stats.compare`, with the pairs, bootstrap and seed of T1.
  - **Check of the analysis on real rows.** With the stored scores as the scores at the clips' own level, `analyze_xmvc3.py` gives the UTMOS and SIM differences of families H1 and S, family L and NL1s/NL1c of `TEST_RESULTS_mvc_v1.json` with their CIs, and the Dev differences of the paper.
- **Run (16 Dec 2026).** On ceai: job 428936, submitted 04:31:41, done 05:10:47. 37,980 clips; the scores at the clips' own level are identical to the stored ones on every row (largest difference 0); no silent clip. The copy to the Mac matches `files.sha256` (19 files).
- **Change of the analysis before any output (16 Dec 2026, 05:14).** The first start of `analyze_xmvc3.py` (05:12:29) refused in its input check, before it read a score or wrote anything. The journal's metric files of parts t1 and t2 on ceai, which the job read for CRT-AL, the natural source and P, are not byte-identical to the Mac's copies that T1 analysed.
  - **Cause.** On 21 Oct `move_paths.py` rewrote the path prefix `/datastore/nvquoc/crt` to `/datastore/ceai/crt` in the rows on ceai (benchmark/DEVIATIONS_v1.md item 4). With this prefix changed, the Mac's four files have exactly the sha256 of the files the job read. The scores are the same.
  - **Change.** `check_inputs` accepts a metric file that differs in this prefix only, and the report lists both sha256. Any other difference is still refused. `analyze_xmvc3.py` 80406893… → a5cd847fe5009ec32b64f85dc5fb5c06d760c20a65f8630b0e38939b05d21585; `test_xmvc3.py` 8da5268d… (17 tests, one new). No estimate is computed differently. No score of X-mvc-3 had been read.
- **Analysis.** `analyze_xmvc3.py` ran on 16 Dec at 05:14:31, after the change above had been pushed (commit dbb0ef7). It wrote `EXPLORATORY_XMVC3_v1.md` (sha256 322249ebe19575fb70ac0c5cb904953da202d3d4477e67bd4a1cbe16317654de) and `.json` (510d31d5f483bac202f47eef05a1dab10556bf2a56b2b1dd9e31db1e436c5ed3), committed unchanged. Its own-level differences, NL and L of mvc_v1 repeat `TEST_RESULTS_mvc_v1.json` exactly. A second program, written separately and with its own random numbers, gives the same differences; the ends of its intervals differ by at most 3.3 % of their width.
- **What it shows (descriptive).** Equal loudness changes little, and no difference changes its side of zero on the test sets or on Dev.
  - UTMOS on the test sets: the largest change is against knnvc on VCTK-2k, where the advantage of mvc_v1 falls from 0.165 to 0.116 (change −0.049 [−0.063, −0.036]). knnvc is the loudest system (−16 LUFS). Every other change is below 0.016.
  - SIM: all changes are below 0.002. SIM_src, NL and L: below 0.003.
  - Temperature 0 against 1, equally loud: 0.158 on VCTK-2k and 0.318 on LTC-2k in UTMOS (0.148 and 0.328 at their own level). On Dev-S100 the effect falls from 1.035 to 0.992.

## X-mvc-4 (16 Dec 2026, exploratory, §9)

- **Decision** (16 Dec 2026, 02:56, made by Claude while the paper was being written, under the author's mandate of 25 Oct 2026 to run this paper's experiments without asking; logged here before any output exists). X-mvc-4 trains R1's recipe once more with seed 1 instead of 0 and converts VCTK-2k and LTC-2k at 30 s with that network, `mvc_r1s1`.
  - **Why.** Every mvc_v1 result comes from one training run. The bootstrap of §5.3 draws speakers, so its intervals say nothing about how much the numbers change from one training run to the next. The snapshot and the inference settings of mvc_v1 were also chosen on Dev with that network (R2) or with p6_V.
  - **What is fixed.** Exactly one further run, with every setting of R1's frozen args.json except `seed` and `out`. The network is its EMA snapshot at 200k steps, as for mvc_v1. It converts with the record's mvc_v1.json, in which only `run_dir` changes. No snapshot or setting is chosen for it, it is not scored on Dev, and both test sets are scored whatever its losses are. A job that stops is resumed from `last.pt`, and the resumption is noted here. If the run cannot be completed, that is reported here and no other seed is run in its place.
  - **What is expected.** The seed sets the initial weights, the order and pairing of the training data, the noise, the replaced content tokens and the frames behind the normalisation statistics. The differences from CRT-AL are large and should keep their direction. Comparisons whose interval reaches close to zero may change sides.
  - **What was known when this was decided.** All T1 results and X-mvc-1. No metric of X-mvc-2 had been read, and X-mvc-3 had not started.
  - **What §9 allows.** The analysis is exploratory. It changes no decision of §7 and is never promoted to the headline.
  - **How it is reported.** Descriptively, with 95 % CIs only, in its own section and whatever its direction: the differences `mvc_r1s1` − mvc_v1, and every comparison that T1 made for mvc_v1 at 30 s with the second network in its place, beside mvc_v1's. One further run shows whether a result repeats. It does not estimate the variance between runs, and the two networks are not averaged.
- **Training** (`mvc/jobs/job_xmvc4_train.slurm`, `xmvc4_check.py`, `submit_xmvc4.sh`).
  - One job with R1's resources, about 40 h, after X-mvc-3. It writes only `$MVC/runs/r1s1` and `$MVC/xmvc4`. It refuses unless the log on ceai has this section and the training code and R1's args.json have the sha256 of `FREEZE_mvc_v1.sha256`.
  - **Training control.** `mimi_io.py`, `model.py` and `train.py` were last edited on 26 and 27 Oct 2026, after R1 had started (26 Oct, 09:41). `train.py` gained four options in that time (`init_ckpt`, `null_noise_prompt`, `rewarm`, `rewarm_from`), all off by default. So the job first runs the frozen code for 300 steps with R1's settings and R1's seed. At steps 100, 200 and 300 the batch and the learning rate must be R1's and the training loss within 0.002 of R1's, and the normalisation statistics must be R1's exactly. Otherwise nothing is trained. For comparison, R1's own token probe, which ran without the codebook initialisation and the replaced tokens, was 0.005 away at step 200 and 0.021 at step 300.
- **Test sets and analysis** (`mvc/jobs/job_xmvc4.slurm`; `mvc/analysis/dnsmos_xmvc4.py`, `analyze_xmvc4.py`; tests `mvc/tests/test_xmvc4.py`).
  - The job is X-mvc-2's for one system: T1's scorer commands, the reconversion control and the drift checks are unchanged. It refuses unless the training has finished, and it converts only with the snapshot whose sha256 the training job wrote down.
  - The analysis uses the frozen `stats.py`, with the pairs, bootstrap and seed of T1. It stops unless the 66 estimates of mvc_v1 that it computes and their CIs repeat `TEST_RESULTS_mvc_v1.json`.
  - **Check of the analysis on real rows.** With X-mvc-1's rows in place of the second network's, `analyze_xmvc4.py` gives every level, guard, difference and NL of `EXPLORATORY_XMVC1_v1.json`. With mvc_v1's own rows in their place, every difference is exactly 0.
- **Training run.** Job 429577, submitted 16 Dec 2026, 05:35:50, started 05:35:52 on h200node01. The training control passed: at steps 100, 200 and 300 batch and learning rate were R1's, the largest difference in loss was 3.7e-07, and the normalisation statistics were the same. Seed 1 trained from 05:51:13 to 17 Dec 2026, 21:33:32, to step 200,000, in one go without a restart (39.62 h by the log; R1 40.07 h). The job ended with exit code 0. The snapshot `ema_0200000.pt` has sha256 1c01e852641172d1a59d9bd6b82da8377f9ba55bd1e522ccce2140a1122e322c. The validation loss of the averaged weights at that step is 0.3153 (R1: 0.3158). Written on 17 Dec 2026, 21:36, before the network converted any test pair.
- **Test runs (18 Dec 2026).** On ceai: job 453396 (VCTK-2k, submitted 17 Dec 21:40:59, started 18 Dec 00:11:02, done 01:28:34) and job 455735 (LTC-2k, submitted 01:31:00, done 03:36:01).
  - 3,800 conversions, 0 failed, 0 scoring errors, no step failed.
  - The reconversion control gave T1's audio of mvc_v1 exactly on 16 of 16 pairs in both jobs. Every ECAPA and WavLM/UTMOS/Whisper drift check passed exactly.
  - Snapshot sha256 1c01e852…, stats.npz the second run's own (c37b4ac2…).
- **Copy and DNSMOS.** The copy to the Mac matches both per-set sha256 lists (20 entries). DNSMOS: 3,800 rows, 0 errors. The rows were copied back to ceai `$MVC/xmvc4/dnsmos/` (list `dnsmos.sha256` 4dce3349…, verified there).
- **Analysis.** `analyze_xmvc4.py` ran on 18 Dec at 04:04:56 and wrote `EXPLORATORY_XMVC4_v1.md` (sha256 c2642395c64978d318d5b456e08256e8c066bb6c4c05056dce45fbcaa9f3c230) and `.json` (a97121a34dc702c3f8c7a8f1b61cbfbc42897880d9740921b9d999a2bf37f1a9), committed unchanged. Its 66 estimates of mvc_v1 and their intervals repeat `TEST_RESULTS_mvc_v1.json`. A second program, written separately and with its own random numbers, gives the same 78 estimates from the rows; the ends of its intervals differ by at most 2.7 % of their width.
- **What it shows (descriptive).** The second network behaves much like the first.
  - `mvc_r1s1` − mvc_v1 on VCTK-2k and LTC-2k: WER −0.32 [−0.97, 0.25] and −0.22 [−0.47, 0.01] points, SIM −0.005 [−0.008, −0.001] and −0.001 [−0.003, 0.001], UTMOS +0.025 [−0.002, 0.051] and +0.013 [−0.009, 0.035], DNSMOS OVRL +0.001 on both. ECAPA SIM is lower: −0.021 [−0.029, −0.013] and −0.005 [−0.010, −0.000].
  - NL on VCTK-2k is 0.022 [−0.001, 0.044] in same-gender and 0.037 [0.004, 0.069] in cross-gender pairs (mvc_v1: 0.019 [−0.001, 0.040] and 0.028 [−0.002, 0.056]). In cross-gender pairs the interval of the second network lies above zero, which that of mvc_v1 does not.
  - In 60 of the 64 comparisons with the other systems both intervals lie on the same side of zero or both across it: 6 of 6 against CRT-AL, 21 of 24 against the baselines in WER, SIM and UTMOS, 4 of 4 of family L, 9 of 10 with ECAPA and 20 of 20 with DNSMOS. In the other four the interval of mvc_v1 includes zero and that of the second network does not: it has a lower WER than Seed-VC and FreeVC on LTC-2k (−0.35 [−0.70, −0.05] and −0.38 [−0.79, −0.01] points), a higher UTMOS than Seed-VC on VCTK-2k (+0.067 [0.001, 0.136]) and a lower ECAPA SIM than FACodec on VCTK-2k (−0.047 [−0.075, −0.016]). No comparison goes from one side of zero to the other.
  - The T1 results stand, and no claim is added from the second network. The paper reports it in its own section, with the leakage result.

## X-mvc-5 (16 Dec 2026, exploratory, Dev only)

- **Decision** (16 Dec 2026, 06:16, made by Claude while the paper was being written, under the author's mandate of 25 Oct 2026; logged here before any output exists). X-mvc-5 measures on Dev-S100 where the effects of temperature 0 and of relax come from. It converts no test pair.
  - **Why.** With the pilot network p6_V, temperature 0 instead of 1 raised UTMOS on Dev-S100 by 1.04, and relax raised it by 0.15. With mvc_v1 on the test sets X-mvc-2 found +0.15 and +0.33 for temperature 0, and nothing for relax. The two comparisons differ in the network, its training, the guidance and the pairs, so the paper cannot say why the effects shrank. It also has only a conjecture why the start noise costs naturalness.
  - **The questions.**
    1. How large are the two effects with mvc_v1's network on Dev-S100, and with the pilot network under mvc_v1's settings?
    2. Do they shrink as mvc_v1's network is trained longer?
    3. Does the average of several samples at temperature 1 score like one sample at temperature 0? If it does, the loss at temperature 1 lies in the part that changes with the noise.
    4. How does mvc_v1 depend on the temperature between 0 and 1, the number of Euler steps and the speaker vector? `PLAN.md` R3 lists the last two among the ablations without training, and they were not run for mvc_v1's network.
  - **What is fixed.** The 40 runs listed as `SCORED` in `mvc/jobs/xmvc5_run.py`, on the 100 pairs of Dev-S100 with 30 s of reference:
    - the pilot network and mvc_v1's network after 20k, 60k, 100k, 150k and 200k steps, each with mvc_v1's settings at temperature 0, at temperature 1 and without relax (18 runs);
    - the pilot network and mvc_v1's after 60k and 200k steps, each under the pilot's settings (CFG 0.7, no SNG, no relax) at temperatures 0 and 1 (6 runs);
    - mvc_v1 at temperatures 0.2, 0.4, 0.6 and 0.8, with 1, 2, 4, 8 and 32 steps, and with every speaker vector set to zero, as training does when it drops the vector (10 runs);
    - the average of the first 2, 4 and 8 of eight samples at temperature 1, taken on the latents before relax and decoding, for the pilot comparison and for mvc_v1 (6 runs).
  - **What is expected.** The effects of mvc_v1's network on Dev-S100 should be close to those on the test sets. They should shrink with training. The average of eight samples should score about like temperature 0. Each of these can turn out wrong.
  - **What it cannot show.** The two networks differ in size, training data, batch size, learning-rate schedule and the distribution of the flow time, all at once. These runs do not tell which of them matters. 60k steps of the two are not the same amount of training either, because mvc_v1's batches hold twice as many tokens.
  - **What was known when this was decided.** All results of T1, X-mvc-1, X-mvc-2, X-mvc-3 and the review checks. The second network of X-mvc-4 had trained for less than one hour.
  - **Status under the plan.** §9 restricts runs on the test sets, and this is none. It is exploratory all the same. It changes no decision of §7, no setting of mvc_v1 and no choice of R2, and nothing is chosen from it.
  - **§4.9 of the plan** says that no Dev number is used to explain a test result. The paper keeps to this for every result of T1. X-mvc-5 bears on X-mvc-2, whose two effects on the test sets are exploratory: the paper will set them beside the Dev runs to say where the difference may come from. The rule itself is not changed (§10). The paper calls this comparison post hoc, and says the same of its present remark that the pilot's output at temperature 1 left more to gain.
  - **How it is reported.** Every run and every difference, whatever its direction, with 95 % CIs, without p-values and without adjustment for the number of comparisons. The paper labels the numbers as exploratory Dev results. It counts these 40 runs apart from the 141 Dev runs of the development and the selection (§4.8 of the plan: 123 before the selection, 18 in it); 5 of the 40 repeat one of those.
- **Job** (`mvc/jobs/job_xmvc5.slurm`, `xmvc5_run.py`, `submit_xmvc5.sh`): one GPU slice, about 3 h, after the jobs of X-mvc-4. It writes only under `$MVC/xmvc5` and refuses unless the log on ceai has this section and the code, the record and the frozen ceai files are those of T1.
  - The plain runs use the frozen `run_mvc.py`. The run without speaker vectors and the averages change one method each of the frozen adapter, in `xmvc5_run.py`. The eight samples of a pair have seeds that follow from the pair; the first is the seed of the plain run.
  - **Controls.** Before anything is converted, the first 16 pairs must come out with the audio of R2.1's run `r2_1/r2_1_c1_w1`, which has mvc_v1's settings, to within 40 dB below the signal. The average of one sample must give the plain run's audio to the same precision. T1's drift checks of the scorers run before any row is scored. Four further runs repeat Dev runs of October made with older code; their audio and scores are compared and reported, and nothing depends on the result.
  - The scorers are those of the Dev evaluation in October (`eval_dev.sh`: WavLM-SV, UTMOS and Whisper large-v3), with ECAPA and the acoustic guards in addition.
- **Analysis** (`mvc/analysis/dnsmos_xmvc5.py`, `analyze_xmvc5.py`; tests `mvc/tests/test_xmvc5.py`).
  - Levels, 33 differences between two runs and 17 differences between two such effects, with the frozen `stats.py`: linked bootstrap over the 20 Dev speakers, B = 10,000, seed 20260928.
  - For the averaged samples also statistics of the latents: the variance between samples at both temperatures, the distance between the two expected outputs (from separate halves of the samples, since samples at the two temperatures share their seeds), and the variance over time.
  - **Check of the analysis on real rows.** With the October rows of the pilot's two runs, `analyze_xmvc5.py` gives the published effect of temperature in seven quantities, with the same CIs and pair counts (`03_results/dev_paired.json` of the paper).
- Files: `mvc/jobs/xmvc5_run.py` (0893a4b75db6b502590e5c477f0ac3707740936fd545385fc3a7e1a437619518), `mvc/jobs/job_xmvc5.slurm` (4da6f618504cd2a4ad4a46031580e04563653eb90f84500b4fe2cb363083265e), `mvc/jobs/submit_xmvc5.sh` (7c8833a9c57e181a54c56af2b3ce8101ab45e7ef8f1ad815566f21440c574d8e), `mvc/analysis/dnsmos_xmvc5.py` (e5e56dead403b5878bc61f6d5c6de496e6bb97e6e19177cd0ca9e0ea371d365a), `mvc/analysis/analyze_xmvc5.py` (ddb8bbbac36a1ba18fb0dbd104b00fd1fcde0236ff1f826f35c257312a52b70b), `mvc/tests/test_xmvc5.py` (12bdb913d13f5de22f3042fa7d8f1b64438dc898d6592d82103dfeef3410962f).
- **Run (18 Dec 2026).** Job 457371 on ceai, submitted 04:13:59, started 04:14:03 on h200node01 and done 05:41:42 (1 h 28 min). It ended with exit code 0 and no failed step. The six files above were unchanged.
  - 4,000 conversions (40 runs of 100 pairs), 0 failed, 0 scoring errors. ECAPA scored 4,000 rows without error, and the acoustic guards measured all 4,000.
  - **Controls.** The first 16 pairs gave the audio of R2.1's run `r2_1/r2_1_c1_w1` exactly. For both networks, the average of one sample gave the audio of the plain run at temperature 1 exactly on 100 of 100 pairs, and the first of the samples at temperature 0 that of the plain run at temperature 0. The ECAPA and WavLM/UTMOS/Whisper drift checks passed exactly.
  - The run with mvc_v1's settings and the four runs that repeat Dev runs of October (`e4/r1k100_w1_ns1.0`, `e5/r1k150_w1_ns1.0`, `p6sweep/V_base`, `p8/T0_w0.7`) gave identical audio on 100 of 100 pairs and identical scores.
- **Copy and DNSMOS.** The copy to the Mac matches the job's list `xmvc5.sha256` (56 files). DNSMOS: 4,000 rows, 0 errors. The rows were copied back to ceai `$MVC/xmvc5/dnsmos/` (list `dnsmos.sha256` 73d087fc…, verified there).
- **Analysis.** `analyze_xmvc5.py` ran on 18 Dec at 06:03:09 and wrote `EXPLORATORY_XMVC5_v1.md` (sha256 fd6c9b5c60a8c12c25310700c0204ad2476f24be5e7078cc58fc4a4adeecc1fd) and `.json` (7d2b821d67bf1a38a982c61443c902b6bb3c5267f028469a3a4ff479e17c5cb8), committed unchanged. A second program, written separately and with its own random numbers, computes the same 803 estimates from the rows: 400 levels, 330 differences, 51 gaps and 22 statistics of the latents. The estimates agree to within 1e-14, and the ends of its intervals differ by at most 6.2 % of their width.
- **What it shows (descriptive, Dev-S100).** Differences are in UTMOS unless another measure is named.
  - With mvc_v1's network and settings, temperature 0 minus 1 was +0.256 [0.159, 0.346]. This lies between the two effects of X-mvc-2 on the test sets (+0.148 and +0.328). With the pilot network it was +1.059 [0.951, 1.173] under mvc_v1's settings and +1.035 [0.900, 1.157] under its own, which repeats the published value. So the size of the effect goes with the network. Pilot minus mvc_v1's network: +0.803 [0.656, 0.957] under mvc_v1's settings, and +0.635 [0.477, 0.815] with both at 60k steps. Using the pilot's settings instead of mvc_v1's changed the effect by −0.024 [−0.136, 0.069] with the pilot network and by −0.165 [−0.278, −0.061] with mvc_v1's.
  - Both effects shrank as mvc_v1's network trained.
    - Temperature: +1.976 at 20k steps, then +0.425, +0.344, +0.298 and +0.256 at 60k, 100k, 150k and 200k. 60k minus 200k: +0.169 [0.014, 0.330].
    - Relax: +0.151, +0.065, +0.022, +0.001 and −0.001 [−0.025, 0.023] at the same lengths, against +0.185 [0.145, 0.221] with the pilot network. At 200k steps relax lowered DNSMOS P.808 by 0.020 [0.006, 0.035]. With relax, ECAPA SIM was lower by 0.006 to 0.010 for every network and length; only at 20k steps does the interval include zero.
  - Against what was expected, the averages did not score like temperature 0.
    - Pilot: eight samples raised UTMOS over one by +0.654 [0.499, 0.792], and stayed 0.382 [0.290, 0.478] below temperature 0.
    - mvc_v1: eight samples did not raise it (−0.003 [−0.108, 0.102]; DNSMOS overall +0.099 [0.059, 0.140]), and stayed 0.259 [0.147, 0.364] below temperature 0.
    - The expected outputs at the two temperatures differ by about the same squared distance in both networks: 0.044 and 0.042 per dimension of the standardised latent. At temperature 1 the variance between samples is 0.247 and 0.139.
  - Other settings of mvc_v1.
    - Temperatures 0.2 and 0.4 gave a higher UTMOS than 0: +0.091 [0.025, 0.169] and +0.088 [0.004, 0.183]. DNSMOS does not confirm this (overall −0.019 [−0.040, 0.001] and −0.034 [−0.065, −0.001]), and the output is louder by 1.7 and 4.0 dB.
    - One Euler step instead of 16 lowered UTMOS by 1.507 [1.286, 1.695], more than the start noise does with this network. Two, four and eight steps lowered it by 0.312, 0.200 and 0.117. 32 steps raised it by 0.039 [0.011, 0.069].
    - Without speaker vectors, UTMOS changed by +0.010 [−0.063, 0.085], SIM by −0.009 [−0.016, −0.003] and ECAPA SIM by −0.043 [−0.059, −0.027].
  - Nothing is chosen from these runs, and no setting of mvc_v1 changes. The paper qualifies two statements. First, the start noise had the largest effect among the settings tried on Dev before the selection, not among all settings tried on Dev. Second, its proposed test of averaging samples has now been run, with the result above.

## X-mvc-6 (16 Dec 2026, exploratory, Dev only)

- **Decision** (16 Dec 2026, 08:35, made by Claude while the paper was being written, under the author's mandate of 25 Oct 2026; logged here before any output exists). X-mvc-6 makes training ablations of mvc_v1 and scores them on Dev. It converts no test pair.
  - **Why.** `PLAN.md` R3, frozen on 27 Oct 2026, lists three training ablations for the paper ("Dev only; can run after T1"). None has been run, and the paper draft says that it therefore does not show what each part contributes. Two of these parts are the perturbed content and the speaker vector. The draft also says that the pilot network p6_V and mvc_v1's network differ in size, training data and training settings, and that training the pilot architecture on the full data would separate size from data.
  - **The questions.**
    1. What does training on the content of perturbed copies change, compared with the content of the recording itself (A1 of R3)? `PLAN.md` predicted that clean content raises the cross-gender SIM_src by 0.02 to 0.05.
    2. What does the CAM++ speaker vector add to the prompt (A2)?
    3. How much of the difference between the pilot network and mvc_v1's comes from the size, in leakage and in the effect of temperature 0?
    4. Does guidance act alike on these networks?
  - **What is fixed.** Three networks are trained, each with every setting of R1's frozen args.json and one change:
    - `clean`: the CB0 tokens and the Whisper features come from the recording itself, not from a perturbed copy. The Whisper features are computed anew by the frozen `whisper_feats.py` without perturbation;
    - `nospk`: no speaker vector (`--spk 0`);
    - `small`: the size of the pilot network, 512 dimensions, 8 layers and 8 heads, 29.7M parameters instead of 121.8M.

    They stop after 100,000 steps, the length that R3 gives, while the learning-rate schedule stays R1's, which is constant up to step 160,000. R1's own snapshot of step 100,000 is the reference, `full`. The seed is R1's, so all four networks see the same batches in the same order. Two more networks are scored with them: `seed1`, X-mvc-4's network after 100,000 steps, which differs from `full` in the seed only, and `pilot`, p6_V after its 60,000 steps.
    - Each of the six networks converts the 1,000 pairs of Dev with 30 s of reference, with mvc_v1's settings and with the same settings without guidance (CFG 0, no SNG). `full`, `small` and `pilot` also convert at temperature 1. These are the 15 runs listed as `RUNS` in `mvc/jobs/xmvc6_run.py`.
    - All arms are scored whatever their losses are, in one job after the last training, so that no arm's result can change another arm. An arm that stops is resumed from `last.pt` and noted here; from there on it sees other batches than R1. An arm that cannot be finished is reported here.
  - **What differs from R3.** `small` is not in R3; it is there for question 3. A2 is run without CAM++, not with AAM in its place. A3 (single-utterance prompts) is not run: the sampler of `train.py` for it draws 32 pairs per batch instead of filling a batch of 32,000 tokens, so this arm would also change the amount of data per step. R3 does not name the inference settings.
  - **What is expected.** `clean` leaks more of the source speaker, above all without guidance. `nospk` is less similar to the target speaker. The leakage of `small` lies between that of the pilot and that of `full`. Each of these can turn out wrong.
  - **What it cannot show.** Each network is trained once. `seed1` gives one example of what the seed alone changes, and the intervals over speakers do not contain this variation. All networks but the pilot stop at 100,000 steps, so no number here is one of mvc_v1, which has 200,000.
  - **What was known when this was decided.** All results of T1, X-mvc-1, X-mvc-2, X-mvc-3 and the review checks. X-mvc-4's network had trained for about 2.5 hours; X-mvc-5 and X-mvc-7 had not started. On Dev a pilot comparison of perturbed and clean tokens, without Whisper features and on 50 pairs, had been inconclusive, and R1 had leaked more than the pilot network.
  - **X-mvc-4's entry says that its network is not scored on Dev.** This was so that nothing could be chosen for it. X-mvc-6 scores its snapshot of step 100,000, which X-mvc-4 does not use, and its job refuses to start before both test sets of X-mvc-4 are scored. Nothing in X-mvc-4 depends on it.
  - **Status under the plan.** §9 keeps the ablations of R3 off the test sets, and they stay off. The arms A1 and A2 and their length were planned before the tests; `small`, the settings and the analysis were fixed today, with the test results known. So X-mvc-6 is exploratory. It changes no decision of §7, no setting of mvc_v1 and no choice of R2, and nothing is chosen from it. Its numbers explain no result of T1 (§4.9).
  - **How it is reported.** Every run and every difference, whatever its direction, with 95 % CIs, without p-values and without adjustment for the number of comparisons. The paper labels the numbers as exploratory Dev results and counts the 15 runs apart, like the 40 of X-mvc-5.
- **Training** (`mvc/jobs/job_xmvc6_train.slurm`, `xmvc6_run.py`, `submit_xmvc6.sh`): one job per arm with R1's resources, after the jobs of X-mvc-4, X-mvc-5 and X-mvc-7; about 22 h for `clean` with its features, 20 h for `nospk` and 8 h for `small`. A job writes only under `$MVC/xmvc6` and refuses unless the log on ceai has this section and the training and feature code and R1's args.json have the sha256 of `FREEZE_mvc_v1.sha256`.
  - **Control of the batches.** `train.py` runs unchanged; `xmvc6_run.py` ends it once the snapshot of step 100,000 is written. At every logged step (each 100th) the number of sequences, the sequence length and the learning rate must be R1's. The first step where they are not ends the job with an error.
  - **Control of the features.** In every shard the new Whisper features must be nearest to those of the perturbed copy at the same frame, compared with up to 5 frames before and after, and must differ from them.
- **Evaluation** (`mvc/jobs/job_xmvc6.slurm`): one job, about 4 h, with the scorers of X-mvc-5 and T1's drift checks. Before anything is converted, 16 pairs with mvc_v1 itself must come out with the audio of R2.1's run `r2_1/r2_1_c1_w1`, to within 40 dB below the signal.
- **Analysis** (`mvc/analysis/dnsmos_xmvc6.py`, `analyze_xmvc6.py`; tests `mvc/tests/test_xmvc6.py`): levels, 21 differences between two runs and 7 differences between two such effects, with the frozen `stats.py`: linked bootstrap over the 20 Dev speakers, B = 10,000, seed 20260928.
  - Leakage is given as NL, on the pairs with a parallel recording, and as SIM_src on all pairs of a stratum, the measure of R3's prediction, by WavLM-SV and by ECAPA.
  - **Check of the analysis on real rows.** With the October rows of R2.3's two runs with and without SNG, `analyze_xmvc6.py` gives the published effect of SNG on the full Dev set in seven quantities, with the same CIs and pair counts (`03_results/dev_paired.json` of the paper).
- **§4.9 of the plan, once more.** It asks for the Dev-900 value wherever a Dev number stands beside a test number. Beside the two exploratory effects of X-mvc-2 on the test sets, the paper shows the same effects on Dev as they were measured in development, with the pilot network and on the pairs of those runs, because Dev-900 values exist only for three configurations, none of them without these two settings. The rule is not changed (§10); the paper names the pairs in each place.
- Files: `mvc/jobs/xmvc6_run.py` (03cab92e022e700e4b4f3a22cd1a580192454444db0eb4d803a07dbecf6c215e), `mvc/jobs/job_xmvc6_train.slurm` (40fb7051b88f0ba890f2f67643a8da8d80baeac0f53f092ea40ef3b4b45e2043), `mvc/jobs/job_xmvc6.slurm` (3a31461e0eab1b7ee1ccb405f928a4e5a574864742cede35cb5ab25dd11f97f7), `mvc/jobs/submit_xmvc6.sh` (51f8f106838b9fa33976ba54757cba3749a465d5cd2944be95c735d58bb01d73), `mvc/analysis/dnsmos_xmvc6.py` (98ae692dc396edeb7463df97db623888f107f6b7016d5d2796f43145508b3c20), `mvc/analysis/analyze_xmvc6.py` (16965e73d22f10367b7e837c18f082d2f4626742410bb8d5a90ca07cfd05e1ca), `mvc/tests/test_xmvc6.py` (22c4cb29ed26e90855e2c708268d1aa9c3c5aed36930517639235b7538e24637).
- **Change before any job of X-mvc-6 was submitted (16 Dec 2026, 09:24).** No output of X-mvc-6 exists. X-mvc-4's second network was still in training, and X-mvc-5 and X-mvc-7 had not started.
  - **Reason.** The storage quota of the cluster account, which two other projects share. On 16 Dec, 08:53 to 09:14, `du` gave about 1,115 GiB for the account. Its limit of 1.2 TB is 1,117.6 GiB if the unit is decimal, as it was for two earlier limits; the system shows neither the limit nor the use. The first version would have added the Whisper features of the recordings (35 GiB) and the snapshots of every 10,000 steps of each arm (4 GiB per arm) to `$MVC/xmvc6`.
  - **Change.** `clean` writes its features to the compute node's own disk (`/tmp/mvc_xmvc6_clean`), checks first that this disk has room for them, and removes the folder when the job ends. If the arm has to be resumed, the features are computed again, unless a killed job has left them on that node. An arm keeps `last.pt` and the snapshot of step 100,000; no earlier snapshot was to be used.
  - **What stays.** The settings, the batches, the networks, the runs, the controls and the analysis. No rule, threshold or result is affected.
  - Files: `mvc/jobs/xmvc6_run.py` 03cab92e… → 1da12909a8058cd2c7373291aa70f613ba1cd9682ad340c6926deb5326f3bf18; `mvc/jobs/job_xmvc6_train.slurm` 40fb7051… → 2654f521b269da446b94c19530c6050d22a5a6117212f0e41c4f794efabb6ef0; `mvc/tests/test_xmvc6.py` 22c4cb29… → 2af64110b3ad0aa30752df4cc52a154d5645f73c56879b0548bb039c8a9cc7db (26 tests, one new). The other four files are unchanged.

## X-mvc-7 (16 Dec 2026, exploratory, test sets)

- **Decision** (16 Dec 2026, 08:35, made by Claude while the paper was being written, under the author's mandate of 25 Oct 2026; logged here before any output exists). X-mvc-7 turns the test-set outputs of the other converters, and the source recordings, into Mimi tokens and back, and scores what comes out. It runs before X-mvc-6; the numbers follow the order in which the two were planned.
  - **Why.** The paper motivates MimiFlow-VC with dialogue models that read Mimi tokens. The output of any converter can be encoded by Mimi as well. The draft says that the two ways were not compared. The review of the draft that Claude had made names this among the first questions of a referee.
  - **The questions.**
    1. What does the passage through Mimi's tokens cost each converter, with the 32 codebooks of the codec and with the first 8, which are all that the dialogue model Moshi reads and writes?
    2. How do the tokens of mvc_v1 compare with the encoded outputs of the four baselines, at the same number of codebooks?
    3. How does this cost compare with that of natural speech?
  - **What is fixed.** VCTK-2k and LTC-2k with 30 s of reference, all pairs. 13 new systems:
    - `<system>_e32` and `<system>_e8` for `knnvc`, `freevc`, `seedvc`, `facodec`, `mvc_v1` and `source_copy`: the audio files that T1 scored are read at 24 kHz, encoded by Mimi, decoded from the tokens of the first 32 or 8 codebooks and cut to the length of the input. No baseline converts anything again. `source_copy` is the source recording;
    - `mvc_v1_q8`: mvc_v1 on its token route, like T1's `mvc_v1_q32`, with the decoder given the first 8 codebooks only. Mimi's residual quantiser is greedy, so these 8 are the tokens that an encoder with 8 codebooks would give.
  - **The comparisons** per set: tokens minus waveform for each system and both numbers of codebooks (14), and mvc_v1's tokens minus the encoded output of each baseline and of mvc_v1 itself (10), in six quantities: capped WER (large-v3), SIM, UTMOS, similarity by ECAPA, DNSMOS OVRL and DNSMOS P.808.
  - **What is expected.** The baselines lose naturalness with 32 codebooks, as natural speech did, and every system loses more with 8. Their differences from mvc_v1 should keep their direction. Each of these can turn out wrong.
  - **What it cannot show.** No dialogue model reads the tokens. The scores are those of the speech decoded from them, and they say nothing about delay or computing time. The baselines write 16 kHz (kNN-VC, FreeVC, FACodec) or 22.05 kHz (Seed-VC), so their way into Mimi also contains a resampling to 24 kHz.
  - **What was known when this was decided.** All results of T1, X-mvc-1, X-mvc-2, X-mvc-3 and the review checks, among them the token route of mvc_v1 with 32 codebooks (family Q) and the copies of the source recordings through 32 codebooks in 16-bit precision (`mimi_copy_src`), which lost 0.245 and 0.093 in UTMOS. In the probe P1 of October, copies of natural development recordings decoded from the first 8 codebooks had a UTMOS 0.29 lower than from 32. No output of a converter had been encoded, and on the test sets nothing had been decoded from 8 codebooks.
  - **Status under the plan.** Exploratory and post hoc (§9, §10). It changes no decision of §7 and no flag, it is in no family of §5, and `mvc_v1_q8` is not promoted to the headline. The two numbers of codebooks are fixed by the codec and by Moshi; nothing is chosen from the results.
  - **How it is reported.** Every level and every difference, whatever its direction, with 95 % CIs, without p-values and without adjustment for the number of comparisons; the paper says higher and lower, not better and worse. Leakage (NL) is not computed. SIM_src is reported instead, without a claim.
- **Job** (`mvc/jobs/job_xmvc7.slurm`, `xmvc7_tokens.py`, `submit_xmvc7.sh`): one GPU slice, about 5.5 h, after the jobs of X-mvc-4 and X-mvc-5. It writes only under `$MVC/xmvc7` and refuses unless the log on ceai has this section, T1 and the journal's tests are finished, and the code, the record and the frozen ceai files are those of T1.
  - **Controls.** Before anything else is converted, 16 pairs of `mvc_v1_q32` on each set go through the wrapper that makes `mvc_v1_q8`, with 32 codebooks, and must give T1's audio to within 40 dB below the signal. T1's drift checks of the scorers run before any row is scored. Every encoded row keeps the path of the file it was made from, and the analysis stops unless T1 scored that file.
  - The scorers and their commands are T1's, without MCD, F0, SECS and the WER by Whisper base.
- **Analysis** (`mvc/analysis/dnsmos_xmvc7.py`, `analyze_xmvc7.py`; tests `mvc/tests/test_xmvc7.py`): the frozen `stats.py` with the pairs, bootstrap and seed of T1. The rows of the waveforms are the ones that T1 read (same sha256).
  - **Check of the analysis on real rows.** With T1's rows of the baselines and of mvc_v1 in place of the new ones, `analyze_xmvc7.py` gives the 54 published differences of mvc_v1 from the four baselines and of `mvc_v1_q32` from mvc_v1, with the same CIs and pair counts.
- Files: `mvc/jobs/xmvc7_tokens.py` (6be067aff58b4e19099b73f853ecd60eaf90dfdcc30c866096d9db64928109ce), `mvc/jobs/job_xmvc7.slurm` (ca394b79bc44cb7e42f9f933a84446e8e6702bfdcbe75c0c5d9702040b06fb38), `mvc/jobs/submit_xmvc7.sh` (d3f1b26d2050326f52691d50fb303c3a954d1649c95d1c348f710b097bca0441), `mvc/analysis/dnsmos_xmvc7.py` (eed50d10cc2d0da3133cc5dd581b8af744e33971fdae160ce19e8c2710d4e87a), `mvc/analysis/analyze_xmvc7.py` (5218eabe4ff76acec0c8916597fe554e5a37fd0d7f00ec44aaff712adebf71a6), `mvc/tests/test_xmvc7.py` (994874974e5547bacef3b586624db3fc38b0772a9bc037f5848fe6f13595feb7).
- **Change of a test file before any job of X-mvc-7 was submitted (16 Dec 2026, 09:35).** The made-up rows of `mvc/tests/test_xmvc7.py` were entered in a table of `test_xmvc1.py` and taken out again, which also removed that table's own entry for mvc_v1. Six tests of X-mvc-4 then stopped with an error when they ran after it in one process; alone they pass. The table is now restored. `mvc/tests/test_xmvc7.py` 99487497… → 9a773f88d4d3021a5a51d1ad2ce0de8baab5a6a20bc6bb74ee9d2166fba17544; the code of the jobs and of the analysis is unchanged.

## Checks made during the review of the paper (16 Dec 2026, after T1; no decision changed)

A statistical review of the paper draft, with its own recomputation, asked for numbers that T1 does not give. `mvc/analysis/review_checks.py` computes them from the rows that T1 and X-mvc-1 read (same sha256), with the frozen `stats.py` and the functions of `analyze_mvc.py`. It stops unless the 72 decisions with their p-values, the NL of every system, the unpaired NL, the shares and the agreement of WavLM-SV and ECAPA repeat `TEST_RESULTS_mvc_v1.json`. The checks are descriptive, they were decided with all results known, and they change no decision, flag or claim of §7.

- **A descriptive measure of the plan was missing from the paper draft.** The plan asks for SECS and SECS_src, the similarities by a third speaker model, Resemblyzer (§3.1, §5.7). T1 gives their levels. The draft neither reported them nor said that it left them out; now it does report them, with the paired differences.
  - By Resemblyzer, mvc_v1 is less similar to the target speaker than each of the four baselines on both sets. On LTC-2k this contradicts two differences in SIM that family S decided in favour of mvc_v1: against FreeVC −0.054 [−0.065, −0.043] and against FACodec −0.061 [−0.072, −0.050]. ECAPA agrees with SIM there.
  - It also gives mvc_v1 the lower similarity to the source speaker against each baseline in every stratum.
  - CRT-AL was trained with Resemblyzer embeddings, so for that comparison the model is no independent check.
- **Bootstrap seed.** The 72 decisions of §5 were computed again with the seeds 1 to 400 instead of 20260928. 70 of them are the same with every seed. The other two:
  - NI-seedvc-1 (WER against Seed-VC on VCTK-2k): p = 0.0046 with the plan's seed, below the threshold of 0.0050. With the other seeds p lies between 0.0029 and 0.0077, and 29.0 % of them reject. The 4 million replicates of all these seeds together give p = 0.0054, above the threshold. The decision of the plan's seed stays as it is; the paper reports this check and rests no claim on the decision.
  - Q-6 (UTMOS of the 32-code against the continuous route on LTC-2k): not rejected with the plan's seed, rejected with 1.5 % of the others. Pooled p = 0.0132, above the threshold of 0.0100.
- **Leakage with 3 s and 180 s of reference**, which the plan does not ask for. With 3 s the NL of mvc_v1 is +0.026 [−0.000, 0.054] (same gender) and +0.054 [0.020, 0.090] (cross gender); with 180 s it is +0.019 [−0.003, 0.040] and +0.024 [−0.006, 0.050].
- **Also there:** the differences of the other descriptive metrics of §5.7 (mvc_v1 has the higher mel-cepstral distortion against each baseline), the NL without pairing of every system at each length (T1 gives it for mvc_v1 with 30 s only), the standard error of NL when sentences are drawn too, the agreement of the speaker models without FAISS, and the pairs on which the cap of the WER acts.
- Files: `mvc/analysis/review_checks.py` (e9e2746c7bf6a6f6870a98dc73f250e993665a0cd7319a34c84e0738ba2ea393), `mvc/tests/test_review_checks.py` (0c6a44485dd47c5239a2de5b26963b5814f39f8640d11e174d5d8a7633d17a43), `mvc/REVIEW_CHECKS_mvc_v1.json` (6d3a41207bf07d61c3f9ea3df73c3d9ad378d7a53bd58e95b2a5f645bda20a38).

## Errata of the frozen texts (15 and 16 Dec 2026; no rule affected)

Found while the inputs of the paper were checked against the code and the job logs. The author agreed on 15 Dec 2026 at 12:14 to log items 1 and 2 here; items 3 and 4 are of the same kind. The frozen files are not edited. No rule, decision or number of R2, T1 or X-mvc-1 changes.

1. **Precision of the 32-code route (plan §2.1 and §2.2, PLAN.md §2.1).** `mvc_v1_q32` decodes its 32 codes in fp32, not in fp16. The adapter loads one Mimi, in fp32 (`encode_mimi.py:101`), and `decode_codes` (`mimi_io.py`) uses it as it is. The journal's Mimi copies do decode in fp16 (`benchmark/run_conversions.py:328`).
   - Family Q therefore compares continuous and 32-code decoding at the same precision.
   - The Q32 route does not measure the difference between fp32 and fp16, as §2.1 says it does. `mvc_copy_latent` against `mimi_copy_src` changes the precision and the quantisation together.
2. **Speakers of R1's training data (plan §2.1, PLAN.md §3.1).** No 20 speakers were held out. R1 trained on train-clean-100, train-clean-360 and train-other-500 without the utterances excluded by the A0 audit, and its validation loss is on dev-clean (`val_dirs` in its `args.json`). The log of job 5876 counts 2,292 training speakers; 2,274 of them have at least 2 utterances, and only those are sampled (`data.py:36`). §0.3 row 15 gives the second number. None of the 2,292 is an evaluation speaker.
3. **Perturbation of the training content (PLAN.md §2.2).** The formant ratio is drawn from U(1.12, 1.4) and the ratio of the median F0 from U(1.25, 2), each inverted with probability 0.5 (`perturb.PRESET`). PLAN.md has U(1, 1.4) and U(1, 2) with near-identity draws skipped. The lower bounds were in the code before the first training shard was perturbed (25 Oct, 04:18), so they hold for all of R1's training data.
4. **Gain of temp 0 (plan §0.3 row 2).** The "Dev-S100 UTMOS +1.14" is the change from temp 1 and CFG 0.7 to temp 0 and CFG 0. Temperature alone, at CFG 0.7, gives +1.04 (2.49 → 3.52).
5. **SIM_src on the pairs with a parallel recording (plan §3.3).** Added on 16 Dec 2026, found in the review of the paper. On VCTK-2k the SIM_src of the earlier systems is 0.017 to 0.040 higher on these pairs, and not 0.021 to 0.040. The lower end is FreeVC's. The reason for the paired NL holds with the corrected range.

Not an error but a rounding, noted on 16 Dec 2026: 32 instead of 16 steps changed UTMOS on Dev-S100 by +0.0252, which the plan gives as +0.02 (§0.3 row 3). The paper writes 0.03.

## Listening test (mvc/LISTENING_ADDENDUM_mvc_v1.md, §13 step 6)

- **30 Oct 2026, 03:02:36: freeze.** The addendum was frozen and pushed to https://github.com/nguyenvietquoc2569/crt as commit 2b82187 on branch `mvc-v1-freeze`, with the annotated tag `listening-addendum-mvc-v1`. The tag on the remote peels to the same commit.
  - Addendum sha256: 45f5b428dd622b508199289ffcefcfd6109f97a81bbf6bff1ccc1aa9b8486356. Design sha256: 6a1cb8fa…3b5. The 36 frozen hashes are in `mvc/LISTENING_FREEZE_mvc_v1.sha256`.
  - The author delegated the remaining §16 decisions to Claude on 30 Oct 2026. Ethics stays pending until UIT answers, and no rater takes part before that.
- **03:02:52–03:02:54: the one draw** (§12 step 4), with the tagged builder and design and seed string `'20260928:mvc_v1'`.
  - 32 items, 3 practice items and 167 pairs passed over.
  - `$D/private/items.json`, sha256 9cc329548e1a224225aae3a209129330652df499bf9ecbf51556ca30805d4094. Nobody has opened it.
- **03:03:18–03:03:39: the build** (§12 step 5).
  - 231 clips; 162 MOS, 194 SMOS and 3 practice trials.
  - The package is in `$D/package` (30 MB). The key is in `$D/private/`.
  - The manifest is `mvc/LISTENING_BUILD_mvc_v1.json`, sha256 a60994fdc872064d81cb47c8d6263e75c9f51b585ba715d7687d545a57f2ce92, committed with this entry (§12 step 6).
  - The manifest holds no condition mapping. `lt_data.json` names only opaque clip ids. The key and the item list have not been opened.
- **03:10: build check, then the cache deleted.** All 231 clip hashes and the hashes of `lt_data.json`, `key.json` and `items.json` match the manifest. The audio cache `$D/private/cache` (60 MB, paths naming the systems) was then deleted (§11.5). The originals stay on ceai.
- **31 Oct 2026: deviation of the consent template (§14).**
  - The author opened a public demo of mvc_v1 at vc.betaschool.edu.vn, with its API at vc-api.betaschool.edu.vn, and decided that people who use it are excluded from rating. Its pages label outputs as MimiFlow-VC.
  - So the exclusion sentence of `mvc/mos/consent_template_v1.html` ("Who can take part", VI and EN) now also names the demo's users. Screening and analysis are unchanged.
  - The template's frozen sha256 in `LISTENING_FREEZE_mvc_v1.sha256` is superseded by this commit; the filled consent's sha256 is logged before the pilot, as §13 says.
- **1 Nov 2026: §12 step 7, start of the pilot.**
  - **Ethics (Decision 26).** The author reported that UIT has approved the study. The author gave no reference number and decided that the website does not mention the approval. So the filled consent has no [ETHICS_NOTE] paragraph in either language; that is a deviation from §11.5.
  - **03:52–03:55, tunnel (operational change, §14).** The MOS tunnel now runs under `mvc/tools/tunnel_supervise.sh`, which restarts cloudflared when the public URL answers 530 while the local server is up. `mvc/mos/README.md` says so. The reason: on 31 Oct a network event left another tunnel connected only on paper.
  - **03:54, fresh database (step 7.2).** The server and the tunnel were stopped. The sample-mode database (`mos.sqlite`, -wal, -shm), its daily backups and `old_sample_v1_20261029/` were moved out of `$D` to `~/mos_data_archive_sample_20261101/`.
  - **Restart on 127.0.0.1 without sample mode.** Open registration was turned off and the code cap set to 43; status showed 0 codes issued.
  - **Consent (step 7.4).** The filled consent `$D/consent_v1.html` was saved with sha256 c7feb0b1442c8616257c0e37443a7c104b4f49c97e9058c866be5d09be0ba0cd. It is the template with contact Nguyễn Việt Quốc, nvquoc@uit.edu.vn, retention date 31 Dec 2027, and without the [ETHICS_NOTE] paragraphs. The status page reports no problem.
  - **Package import (step 7.5).** Package id 2d923ba8271f26c4: 231 stimuli; 3 practice, 162 MOS and 194 SMOS trials. The footer contact is nvquoc@uit.edu.vn.
  - **03:55:24, pilot codes (§6.3).** Three codes with prefix PILOT were issued: R001 (half A), R002 (half B), R003 (half A).
  - **03:56, tunnel reopened under the supervisor.** Public check: open, not sample mode, registration closed (403).
- **1 Nov 2026, about 04:05: deviation, the sound check shortened (§6.1, §8 rule 1; §14).**
  - The author asked for a sound check of 3 rounds instead of 6. Claude set the pass rule to 3 of 3 correct, with 2 attempts as before.
    - A random guess passes one attempt with probability 1/27 ≈ 0.037; under 5 of 6 it was 13/729 ≈ 0.018.
    - A listener who is right 95 % of the time passes within two attempts about 98 % of the time.
  - `config.headphone_check` of `$D/package/lt_data.json` changed from {trials 6, pass 5, attempts 2} to {trials 3, pass 3, attempts 2}.
    - The sha256 of `lt_data.json` went from 1a0759535aa4e690845c484a6b738ea27dfe19087df235af831d282181b7f6a6, as in `mvc/LISTENING_BUILD_mvc_v1.json`, to 21b42a6dc827d3873d32d793121da3b2e584c2fc0ebf4779935e599853cce2f4. The original is kept as `$D/private/lt_data.v1-original.json`.
    - The stimuli, trials and every other setting are unchanged.
  - The package was imported again as id f32d4bb12c0574a4 (it was 2d923ba8271f26c4). No answer existed yet: R001 had agreed but not started the sound check. Under the new package the three pilot raters start from the consent.
  - The screening of §8 applies the new rule: a rater fails who does not get 3 of 3 in either of 2 attempts.
- **1 Nov 2026, about 04:40: deviation, the sound check changed again; this replaces the 3-round change above (§6.1, §8 rule 1; §14).**
  - The author asked for 6 rounds with only 2 choices per round.
  - Each round now plays two tones in a seeded random order: 'quiet' (6 dB down, in phase) and 'antiphase' (full level, right channel inverted). The rater picks the quieter, and 'quiet' is correct. Over loudspeakers the antiphase tone partly cancels and seems quieter, so loudspeaker listeners keep choosing wrong.
  - Pass rule as frozen: 5 of 6, 2 attempts.
    - A random guess passes with probability 10.9 % per attempt, 20.7 % within 2 attempts. Under the frozen 3-tone rule it was 1.8 %.
    - The attention and gold items of §8 still screen guessers.
    - A listener who is right 95 % of the time passes within 2 attempts 99.9 % of the time.
  - **Code.** The frozen `mvc/mos` code gained an optional `headphone_check.options` (2 or 3; default 3 keeps the old 3-tone rounds bit for bit, checked against a snapshot) and 2-tone texts in VI and EN. The admin status now shows the sound-check settings. The page files carry version stamps. An independent review found no must-fix defect; bun 73/73 and node 36/36 tests pass.
  - **Package.** The server was restarted at 04:37 (no rater was in a session) and `config.headphone_check` set to {trials 6, pass 5, attempts 2, options 2}.
    - `lt_data.json` sha256 went from 21b42a6d… to 813c518077a0f18ab745408d0bc9209aa6721db4ec1c5858c77afcbc9d3d2ef0. Backup: `$D/private/lt_data.v2-3rounds.json`.
    - Imported as package 23e5c246deb05ba3. No answer existed, and the three pilot raters start again from the consent.
  - Screening (§8): a rater fails who does not get 5 of 6 in either of 2 attempts.
- **6–8 Nov 2026: operational, the site was down for about 56 h (§11, §14). No rule changed.**
  - The Mac restarted three times: 6 Nov 15:56 and 17:33, and 8 Nov 16:52. The macOS reset report of 8 Nov lists an undervoltage fault, i.e. a power cut; the Mac is set to start again after one. The server and the tunnel ran in Terminal tabs and did not come back.
  - The last daily copy of the database before the outage is `$D/backup/mos-20261106.sqlite` (6 Nov 07:43). None was made on 7 Nov.
  - 8 Nov, about 23:40: the server (`bun run start`, real mode) and the supervised tunnel (`mvc/tools/tunnel_supervise.sh ~/.cloudflared/mos.yml …`) were restarted by hand in new Terminal tabs. At start the server copied the database to `$D/backup/mos-20261108.sqlite`. No code, package, consent or setting changed.
  - The database records no rater activity after 3 Nov 20:19 UTC (the latest `last_seen`; no answer was read). Whether anyone tried to reach the site during the outage is not known.
- **10–12 Nov 2026: operational, the site was down for about 35 h (§11, §14). No rule changed.**
  - 10 Nov 16:28: the Claude desktop app updated itself after an idle timeout (its log: 16:28:03) and, while quitting, ended every process of its Terminal tabs at 16:28:05, the server and the supervised tunnel among them. The Mac did not restart.
  - The last daily copy of the database before the outage is `$D/backup/mos-20261110.sqlite` (10 Nov 07:40).
  - 11 Nov, about 02:06: the server (`bun run start`, real mode) was restarted by hand in a new Terminal tab; it made its daily copy `$D/backup/mos-20261111.sqlite` at 07:06. 12 Nov, 03:39: the author restarted the supervised tunnel (`mvc/tools/tunnel_supervise.sh ~/.cloudflared/mos.yml …`); it connected at 03:40, and the public address answered 200 when checked at 03:44. The author stopped it at 03:46:46 and started it again in the same tab at 03:47:12; it connected at 03:47:15, so the site was without its tunnel for 29 s. No code, package, consent or setting changed.
  - The database records no rater activity after 3 Nov 20:19 UTC (the latest `last_seen` of its 3 raters; no answer was read). Whether anyone tried to reach the site during the outage is not known.
  - The server and the tunnel again run in Terminal tabs of the app, so another update of the app would stop them the same way.
- **12–13 Nov 2026: operational, the site was down for about 19 h (§11, §14). No rule changed.**
  - 12 Nov 20:56: the Claude desktop app updated itself again after an idle timeout (its log: 20:56:30) and, while quitting, ended 11 Terminal-tab process trees at 20:56:32, the server and the supervised tunnel among them. The app updated twice more on 13 Nov (03:10 and 11:20). The Mac did not restart.
  - The last daily copy of the database before the outage is `$D/backup/mos-20261112.sqlite` (12 Nov 07:06).
  - 13 Nov, about 15:50: the server (`bun run start`, real mode) was restarted in a new Terminal tab; at start it copied the database to `$D/backup/mos-20261113.sqlite`. About 15:51: the supervised tunnel (`mvc/tools/tunnel_supervise.sh ~/.cloudflared/mos.yml …`) was restarted in another tab, and the public address answered 200 when checked at 15:51:50. No code, package, consent or setting changed.
  - The database records no rater activity after 3 Nov 20:19 UTC (the latest `last_seen` of its 3 raters; no answer was read). Whether anyone tried to reach the site during the outage is not known.
  - The server and the tunnel still run in Terminal tabs of the app; moving them to services that survive the app's updates waits for the author's decision.
- **14–15 Nov 2026: operational, the site was down for about 7 h 24 min (§11, §14). No rule changed.**
  - 14 Nov 20:21: the Claude desktop app updated itself again after an idle timeout (its log: 20:21:20) and, while quitting, ended 10 Terminal-tab process trees at 20:21:22, the server and the supervised tunnel among them. The public address had answered 200 when checked at 20:10:17. The Mac also restarted at 02:08 on 15 Nov, during the outage (no software update was installed then).
  - The last daily copy of the database before the outage is `$D/backup/mos-20261114.sqlite` (14 Nov 07:50).
  - 15 Nov, 03:45:16: the server (`bun run start`, real mode) was restarted in a new Terminal tab. It made no copy at start, because the copy for the current UTC date (14 Nov) already existed. 03:45:29: the supervised tunnel (`mvc/tools/tunnel_supervise.sh ~/.cloudflared/mos.yml …`) was restarted in another tab; it connected at 03:45:30, and the public address answered 200 when checked at 03:46:04. No code, package, consent or setting changed.
  - The database records no rater activity after 3 Nov 20:19 UTC (the latest `last_seen` of its 3 raters; no answer was read). Whether anyone tried to reach the site during the outage is not known.
  - The server and the tunnel still run in Terminal tabs of the app; moving them to services that survive the app's updates waits for the author's decision.
- **19–26 Nov 2026: operational, the site was down for about 7 days 19.5 h (§11, §14). No rule changed.**
  - 19 Nov 04:20: the Claude desktop app updated itself again after an idle timeout (its log: 04:20:06) and, while quitting, ended 11 Terminal-tab process trees at 04:20:09, the server and the supervised tunnel among them. It updated again on 21 Nov (05:23 and 07:34) and 25 Nov (07:45) while the site was down. The Mac did not restart. The outage was noticed on 26 Nov, when the voice-conversion demo, which ran in the same tabs, failed.
  - The last daily copy of the database before the outage is `$D/backup/mos-20261118.sqlite` (18 Nov 07:45).
  - 26 Nov, 23:49:30: the server (`bun run start`, real mode) was restarted in a new Terminal tab; at start it copied the database to `$D/backup/mos-20261126.sqlite`. 23:49:43: the supervised tunnel (`mvc/tools/tunnel_supervise.sh ~/.cloudflared/mos.yml …`) was restarted in another tab; it connected at 23:49:44, and the public address answered 200 when checked at about 23:50. No code, package, consent or setting changed.
  - The database records no rater activity after 3 Nov 20:19 UTC (the latest `last_seen` of its 3 raters; no answer was read). Whether anyone tried to reach the site during the outage is not known.
  - The server and the tunnel still run in Terminal tabs of the app; moving them to services that survive the app's updates waits for the author's decision.
- **27 Nov–15 Dec 2026: operational, the site was down (§11, §14). No rule changed.**
  - 27 Nov 15:58: the Mac was shut down and restarted (`last`). The server and the supervised tunnel ran in Terminal tabs of the Claude desktop app and did not come back. The Mac restarted twice more on 2 Dec, at 13:00 and 15:57, each time after a crash or a loss of power (`last`: "crash").
  - The last daily copy of the database before the outage is `$D/backup/mos-20261127.sqlite` (27 Nov 07:49).
  - The outage was noticed on 15 Dec at about 12:00, when the public address answered 530. The restart is logged below, with the change of hosting.
  - The database records no rater activity after 3 Nov 20:19 UTC (the latest `last_seen` of its 3 raters; no answer was read). Whether anyone tried to reach the site during the outage is not known.
- **15 Dec 2026, 12:14: deviation, collection closes on 31 Jan 2027 instead of 15 Dec 2026 (§7.1, §12 step 9, §16 item 17; §14). A rule is affected: the date of the close.**
  - **Decision.** The author decided it on 15 Dec 2026 at 12:14, before the original close (15 Dec 2026 at 23:59).
  - **Reason.** The main collection never started: no pilot session was finished, and the site was down for about 733 of the 1,064 hours since the pilot began, as the outage entries above show.
  - **What existed.** The items were drawn and the package built on 30 Oct. Three pilot codes were issued on 1 Nov (R001–R003). At the last count, on 5 Nov (numbers of answers only), one pilot rater had given 12 answers and none had finished; no rater has been active since. No main code was issued, and open registration has been off since the consent was saved. No screening status was computed, and nobody has read a rating.
  - **New rule.** Collection closes when both halves have at least 10 screened, complete raters, counted over both routes, or on 31 Jan 2027 at 23:59 +07:00, whichever comes first. The grace period stays 3 days. The paper is still not submitted before the close (Decision 34).
  - **Unchanged.** The target and the minimum of raters (§7.1), the screening (§8), the analysis (§9) and the retention date (31 Dec 2027). The consent names no closing date, so its text and sha256 (c7feb0b1…) stay as they are. No file other than this log changes.
- **15 Dec 2026: ethics (Decision 26).** The author reported that the approval logged on 1 Nov was given by a Vice President of UIT. No written decision with a number and a date is on file yet; one is needed before the paper is submitted. The filled consent is unchanged and still does not mention the approval (the deviation of 1 Nov).
- **15 Dec 2026, 12:17: deviation, the test moves to the CEAI server, and anyone can register there with name, student ID and e-mail address (§6.1, §6.3, §7.1, §7.3, §11, §12 steps 7–9, Decisions 17, 19, 24; §14). Rules are affected, as listed. This also ends the outage above.**
  - **Decision.** The author decided it on 15 Dec 2026 at 12:17: the site is hosted on the server behind ceai.uit.edu.vn, it is open for everyone, and a tester enters name, student ID and e-mail address and gets a code for the next visit, with the request to remember it. The details below were worked out by Claude within that decision.
  - **Reason.** The site on the author's Mac was down for about 733 of the 1,064 hours since the pilot began (the outage entries above), and the main collection had not started.
  - **What existed.** The same as in the entry on the close, above: the items drawn, the package built, three pilot codes, no finished session, no main code, no screening status computed, no rating read by anybody. The new site's database held no code when its cap and its consent were set.
  - **Changed rules.**
    - Hosting (§11.1): https://ceai.uit.edu.vn/listening-test/, on the CEAI group's server at UIT, behind UIT's front servers, which end TLS. There is no tunnel and no Cloudflare. The admin page and its API answer only on the server itself (through ssh); at the public address the admin API is 404, and `/admin` is the organiser page (below).
    - Access and data (§7.3, §11.2, §11.3): the open route is no longer anonymous. The site stores name, student ID (or that there is none) and e-mail address in a table of their own, tied to the rest by the rater ID only. They are in no export, no raters list, no status answer and no log line, and they never enter the analysis. They are used only to let each person take the test once, to give a new code for a lost one, and to find the answers when a rater asks to see or delete them. So the organiser can learn who registered, which §7.3 excluded; the rule that taking part is never linked to marks, and that invitations do not go through course announcements, stays. The site still stores no IP address.
    - One registration per person: a second one with the same student ID or e-mail address is refused. A rater who writes from the registered address can get a new code for a lost one; the old code stops working, the answers and the half stay, and the new code does not count against the cap. The same holds when the answer to a registration is lost on its way: the same form sent again, within 24 hours, before the sound check begins and at most five times, gets a new code for the same rater.
    - Deletion (§11.5): the list of people is deleted within 30 days after the collection closes, earlier than the rest. The database and its copies are deleted at publication, at the latest on 31 Dec 2027, as before. A request to see or delete answers can come from the registered address or with the code; after the list is deleted, with the code only.
    - Order (§6.1 step 1): information and consent, then the details, then the code. Nothing is stored before the rater has agreed and asked for the code. Everything from the sound check on is unchanged, except that an iPhone in silent mode now plays the check's tones, as it plays the clips, and that two of its instructions no longer speak of a computer.
    - Pilot (§6.3): there is no separate pilot, because the test is open to everyone at once. Its check of the site is replaced by the automated tests and by one complete session in a real browser (15 Dec, 19:55-20:01), with made-up details, on a separate data folder and with the real package: the sound check failed once and then passed, 183 answers to 183 different trials in both languages, every clip played to its end (muted, at 16 times the speed, so it says nothing about the session length), both breaks, a change of device with the code, a reload in the middle, the six questions and the end. The export held all 183 answers and none of the made-up details. A second complete session ran in WebKit, Safari's engine, at the size of an iPhone (15 Dec, 20:54-20:58, the same way; the sound check and the first trials with real taps at normal speed). A third one, in WebKit with the version that went live after the review except for its last three small fixes (21:26-21:30), also went through an ended sign-in in the middle of the test. The folders are deleted. No session has been run on a real phone. Its fixed rule, two sittings if the median session is over 60 min, is not applied; instead every rater reads before registering that the test takes about an hour and can be taken in one or two sittings. Session length is read from the raters list of the main raters.
    - Cap (§7.1): 500 codes over both routes, instead of 40 (43 with the pilot). It was set with 0 codes issued, and counts every code ever issued, as before. Invite codes are not used: the consent text describes registration only.
    - Limits (§11.2): 200 registrations per 10 minutes from all visitors together, instead of 30, so that a whole class can register at once, and at most half of them from one address; 1,000 wrong codes per address in 10 minutes, instead of 100, because a campus can share one address. Wrong codes and registrations are counted apart. The visitor's address now comes from the X-Real-IP header of the server's proxy, and is still held in memory only.
    - Organiser page (§11.4; the author asked for it on 15 Dec 2026 at about 20:03): `/listening-test/admin` at the public address, with a fixed password instead of the admin token. It shows whether registration is on, the codes issued and the cap, per half the raters registered, finished and with a failed sound check, and per rater, by rater ID and without names, the progress and the times. It turns registration on and off, and gives a new code to the rater with a given e-mail address, as long as the test is not over for that rater. About people it tells only whether an address is registered and whether the test is over; it shows no name, no rating, no background answer and no screening result. The list of people, the export, deletion, the consent, the package and the cap stay on the admin page of §11.4, with the token and through ssh. The password is in a file on the server, not in the repository. Limits: 5 wrong passwords per address in 15 minutes, 30 from all addresses in an hour, and 60 look-ups in 24 hours. Every look-up and every new code leaves a line in the server's log, by rater ID.
    - End (§12 step 9): the site on the server is stopped after the grace period, where the addendum stops the tunnel.
  - **Unchanged.** The package, the trials and their order, the sound check, the rule for the halves, the target and the minimum of raters, who may take part (§7.2), the screening (§8), the analysis (§9), the close (31 Jan 2027) and its grace period, and the retention date.
  - **Pilot data.** The Mac's database with R001–R003 stays in `$D` as it was and is not part of the main data. The pilot raters do not take part (§7.2), and their codes do not work on the new site. The Mac's server and tunnel are not started again.
  - **Consent.** The template was rewritten for the new hosting, the registration and the two-part storage, in both languages. The text in force was saved on the server at 22:03:17 with sha256 f5ea6cdfc35cf99a9d4b261758652432fb9b4d622a82539ef729f4edb52b28bc. It replaced the first one (13:04:04, sha256 9fa723e5e23e72d31b5162b6f797e47a60c6b5d8aaae7f9519e05ee77c2a2d16) after the review below: it now says when the code is shown, which times are stored, and what the browser keeps. Nobody had registered by then, so nobody has agreed to the first one. It is the template with contact Nguyễn Việt Quốc, nvquoc@uit.edu.vn, retention date 31 Dec 2027, and without the [ETHICS_NOTE] paragraphs, as on 1 Nov. Filling the template again gives the same sha256.
  - **Start (§12 steps 7 and 8, 15 Dec).**
    - 13:03: code and package copied to the server, each file's sha256 compared with the original; a fresh database. The condition key and the item list stay on the Mac; the installer refuses a folder that holds them.
    - 13:04:04: open registration turned off, the cap set to 500, the footer contact and the consent saved. 13:04:05: package imported as 23e5c246deb05ba3, the same id as on the Mac.
    - **13:04:38: open registration turned on.** Checks at the public address: page and consent served, a registration with wrong details and a login with a wrong code refused, the admin page 404. No code was issued by the checks.
    - 13:04:59: the homepages of ceai.uit.edu.vn (Vietnamese and English) invite people to take part. The invitation stands above the Lab demo and says that people who have used the demo cannot take part.
    - 19:50: visitors from the public internet reach the server through a second front server of UIT, which the server's proxy did not trust yet, so they all shared one address in the limits. Fixed; no registration existed and no limit had been reached.
    - 15 Dec, afternoon and evening: an independent review (a second Claude, with its own reproductions) of the server, the page and the installer. Fixed before the test was announced, the code with tests that fail without the fixes:
      - the answer to a registration lost on its way left the rater without a code and unable to register again;
      - a second rater on the same page, without a reload, did not see the instructions and breaks, and found the first rater's background choices preselected (nothing wrong was stored without their own "Continue");
      - one visitor could use up the registrations of all visitors for 10 minutes;
      - a page left open after somebody else had signed in in the same browser could store its ratings for the other rater;
      - after a sign-in with a new code, the break screens could still show the old one;
      - a registered rater who closed the tab before noting the code lost it;
      - an error page of UIT's front server counted as an answer of the test's server, and stopped the page instead of letting the rating wait;
      - the information text did not name every time that is stored, nor what the browser keeps;
      - an unfinished daily copy could outlast the deletion of a rater, and free pages of the database could keep a trace of one;
      - the installer took a folder that was no package, and did not see a condition key behind a link.
    - 15 Dec, 20:33-21:01: the reviewer checked these fixes and the organiser page a second time. Fixed as well, each with a test that fails without the fix:
      - one registration form, sent again and again, told which student IDs and addresses were registered, and could use up the registrations of all visitors;
      - the organiser page showed the name, student ID and address of a person found by either, and gave a new code for a rater who had answered everything but whose last message had not arrived;
      - a slow answer on the organiser page could show the code of one person under another one, and a double click could close the registration and open it again;
      - a rater deleted while the disk was full stayed in the database's log until the server started again;
      - a code that had not been noted was no longer shown once the sign-in had ended (24 hours);
      - the next person at the same computer could not leave the code screen of the one before;
      - after a new sign-in in the middle of the test, the next recording did not play until the page was reloaded;
      - a rater whose sign-in arrived without the rest of the answer went on without having seen a code.
    - 15 Dec, 21:26-21:54: the reviewer checked the fixes of the second round and found them working, in real Chrome as well. Three small points were fixed afterwards, each with a test that fails without the fix:
      - a request without an answer blocked the organiser page until it was reloaded;
      - asking for a new code for an address that nobody has registered left no line in the server's log;
      - a code screen left open until the sign-in had ended stopped with an error instead of asking for the code.
    - Known and left as it is: wrong passwords sent from several addresses can keep the organiser page locked for as long as they go on; the admin page through ssh is not affected. A rater whose sign-in arrives without the code, and who then closes the tab, goes on without having seen a code, and has to write for one to continue on another device.
    - 22:03:16: the reviewed version put on the server. No code had been issued and nobody had registered until then. 22:03:17: its information text saved. Checks through both front servers of UIT: every file as in the repository, the new text, and every request without a sign-in refused; one wrong password on the organiser page. Nothing was stored by the checks.
  - **Files.** The frozen sha256 of these files in `LISTENING_FREEZE_mvc_v1.sha256`, and later ones logged above, are superseded. New sha256:
    - `mvc/mos/README.md`: 73c85d3d3d81864f0286577416c30afc025c1a921dffc9b2364f9f87330041d9
    - `mvc/mos/consent_template_v1.html`: 828a688665bc758b03e5c8869b9116456661400c41c25e4700ffeeed05eb2bdf
    - `mvc/mos/public/admin.html`: 0e3ac813e4555712abd7dbb762767cd09e73d9a4c2f048ff6388347bf015821e
    - `mvc/mos/public/admin.js`: 848483ef6f8ee0019d95eec4e48a95a61adef93b29475a17b3ce38dd6e3f6af0
    - `mvc/mos/public/i18n.js`: 5d7ba93305c3e2757d4a22f37ade3b277f55edd64ab0304fb8d1d58dd4aefe11
    - `mvc/mos/public/i18n.test.js`: cca4c8ac16b19f175ba62d799e578c841cf774aa46e364599eddf2d93d645d9f
    - `mvc/mos/public/index.html`: ff9ebaa462f332997471b5d9a811bb13e3b513474077b9f53ccc4f07fd9ed322
    - `mvc/mos/public/lt_app.js`: b2efc1155b69f772558fccaddf97b10a997da09fa513c64ddf9e88671397cc57
    - `mvc/mos/public/organiser.html`: 04bdda48a5e32adc33efc2d6a08041c28c721b82f4fb7622369386fc41ee7567 (not on the freeze list)
    - `mvc/mos/public/organiser.js`: 844e54b1b93d88a713b2e920123986645e278ed58d7ae702e987321398fc45c3 (not on the freeze list)
    - `mvc/mos/public/style.css`: bdf5ca0c7262145d5c5420cd1960423043f3d5be07c95ad4c8a74f3ce494d0f7
    - `mvc/mos/server/admin.test.ts`: f6677f45e96f7d7910b10e3fd3d1c8cad2d77ce61bd7cd993ba934fee6da0a74
    - `mvc/mos/server/app.ts`: f22d8c5d61bd336c5a3d0333f446915cea8438d69ee249ba597648d85d5f0544
    - `mvc/mos/server/core.ts`: 7d99e56200c2d61b3104f582ab57fcd6c9d96ef7bc98bd88c097cd8fafaab506
    - `mvc/mos/server/db.ts`: dc2f442853edd6e9139555fcd335fbaf45515a22184ec2d82118e63645915349
    - `mvc/mos/server/fake_page.ts`: 298f023f99d8374daa1834521045f9fbbbb26020e8bd7eaa742e79d948bfaf2a
    - `mvc/mos/server/hosting.test.ts`: 44dcbb1aa5e16de0543e617267a74ab28e75ce12a5a11509b76f889dfdd9ed4b (not on the freeze list)
    - `mvc/mos/server/main.ts`: 706f36500b84b19c3d760c69c28e339251d60f2b55cf915cb1865285abe1f3af
    - `mvc/mos/server/organiser.test.ts`: 9356ba57abe20124722831c461577353aad46d4dedce9bfcba8ff6c014b15b74 (not on the freeze list)
    - `mvc/mos/server/page.test.ts`: 82d0e3ab0e7f55b793b0a87718b6bde6a210913fc0544ccbe9e998e9ed045bd8
    - `mvc/mos/server/rater.test.ts`: eeab5cd8b2d3e3faaa94564297974ef0a73bdbb03246a39c9cf5eb91955c4e99
    - `mvc/mos/server/register.test.ts`: fbf4c95c7fc867c3c08a0dc1125f9cddc4df6cc05a56cb141a1af2bc171eaf48 (not on the freeze list)
    - `mvc/mos/server/test_util.ts`: ec6499562d891c95fdba9927b427d180f60bb7470ceaaf193934d6eaeea5949a
- **15 Dec 2026: erratum to the entry of 1 Nov, about 04:40 (§14). No rule changed.**
  - That entry compares two different rates. A random guess passes the 2-tone check with probability 10.9 % per attempt and 20.7 % within 2 attempts. Under the frozen 3-tone rule it was 1.8 % per attempt and 3.5 % within 2 attempts.
  - It does not give the new sha256 of the files it changed (commit 86bad27), which §14 asks for. They were:
    - `mvc/mos/README.md`: 25b26087f1f5e16cbb669c1e1300e200f680f008cbeae4b25f86ef891b5d64b1
    - `mvc/mos/public/admin.html`: e176010b0baa1ef826886b8439dfd681b4b0874bbad034abc17a310316b982c9
    - `mvc/mos/public/admin.js`: 7d323211ec84d14dc4cf13f31eae53a08525522fc068bb9fe069ca9c9833d310
    - `mvc/mos/public/i18n.js`: f6ee295cb9024a892a6eced1a9e72d847d6a949a2cddf0e86d925b9978b2fdcf
    - `mvc/mos/public/i18n.test.js`: 3b68d08e0c46ca4af1b7a3ced3faa80893fc99e95cce57dccc0f64f17e7cd784
    - `mvc/mos/public/index.html`: d12637569859c5ef6a8ae1ab54bb149e44bebd2fc007f3a8c57f1255f863ea5f
    - `mvc/mos/public/lt_app.js`: 9643e68e0b5d4fb266cf8814f1498c95738100b006d81b422cbee04b0dacaa53
    - `mvc/mos/public/lt_core.js`: bd4e7e4865ead62fe6756edc0e5bd22edb495ff26403da30ba761c4431546578
    - `mvc/mos/public/lt_core.test.js`: 2cf325eac0b6e65467eb6e20a501ed5292e28198005dbe8dfd3bdc928757d4dd
    - `mvc/mos/server/admin.test.ts`: 27a7c29351c4ea1ed46402455194c51c8486cc32579a41e5d70ad52b0e7e2dcc
    - `mvc/mos/server/app.ts`: c4a953af50c85ad28ca4d63afcf73628f9e027357451048024e6d3177689621e
    - `mvc/mos/server/core.ts`: 14e7201219fc17de3c56bcdb3f5a8a1dcbd4b64cc4547b670bed4723f1385f7d
    - `mvc/mos/server/fake_page.ts`: c66633f60d11d46232c3d898bbdad8e4e1f6020310642aa7b12eeb3f72176114
    - `mvc/mos/server/page.test.ts`: 42926f599c460a3f43cdda2790269e896da4c57b5e469d4ed2717f45893e7ec1
    - `mvc/mos/server/rater.test.ts`: a5af4b233cc70319fc869dfbf690330156da011959319dfffb5547427cf46dad
    - `mvc/mos/server/stimuli.test.ts`: ce8162388725c3f4cb0371ea5a454e8934f78a6c7c2abdc9576133e138f088a3
    - `mvc/mos/server/test_util.ts`: f872647f06f97846770bcee756522ba33267e125149abde462502ced572e456a
  - Later entries supersede the sha256 of the files that changed again.
- **16 Dec 2026, 01:17: the screening and analysis script of §9.5 is written, reviewed and committed, before anybody has read an answer (§9.5, §13 item 6; §14).**
  - **State.** The server has issued no access code and has no rater (organiser status at 01:15). No screening was run, no rating was read, and the real key and item list were not opened. Everything was tried on made-up raters. The complete run used a package made by the real builder and answers collected by the server program on the author's Mac. `get_export.sh` has not yet run on the real server.
  - **Review.** A second Claude that had not written the script checked it against the frozen text on 15 and 16 Dec, with its own computation of the estimand, the bootstrap, Holm, the mixed model and every table. The numbers agreed, apart from p-values with replicates of exactly 0. It found faults in the rest, and more in two further looks at the corrections. All are corrected, each fault in the code with a test that fails without the correction. The last changes, which give the `.json` and the report the same number of decimals, came after the third look. They were checked with tests, with the reviewer's own attempt to recover ratings and with a complete run, but not by the reviewer. The main faults:
    - the numbers of the two sensitivity analyses that leave raters out by their answers to the six questions (§9.4), set beside the published ratings, could show which raters had been left out;
    - the report gave a checksum for each rater's results file: the list told who had stopped, and the file of somebody who left at once can be guessed from its checksum;
    - the ratings file held the answers of raters who had stopped, which the information text says are not used;
    - the `.json` gave every number with all its decimals. After a withdrawal, the results from before it and the published ratings of the others would have given back all 176 ratings of the rater who withdrew. It now has the decimals of the report: 2, and 4 for p-values;
    - the 8-per-half rule was judged again inside each sensitivity analysis;
    - the script did not ask for the time of the close. It analysed sessions begun after it, and accepted an export from before the end of the grace period and an early close without 10 kept raters in each half. Once it did ask, a time that was too early left raters out with only a line in the report;
    - a replicate that is exactly 0 could come out as 4e-16 and then counted on one side of the p-value only;
    - the command that fetches the answers left a copy on the server when a step failed.
  - **Departures from §9.3 and §9.4, for the privacy of the raters (§11.5).**
    - The two sensitivity analyses that leave raters out by their answers (hearing, English or device; earlier test) are reported as decisions only, without Δ, interval, p-value or number of raters.
    - The answers about hearing are not counted in any report. The information text says that they are used only to check whether the results change without the raters who report a problem.
    - The other background counts, the session length and the plays per trial are given over at least 10 kept raters, and by access route only if both routes have 10. They are written to a file beside the ratings and not into the report, and only the last version is published: two versions, from before and after a withdrawal, would show the answers of the rater who withdrew.
  - **What can still be learnt about a rater.**
    - From one version of the results: in the reviewer's simulations, one of the two variants left out one of 20 raters. Its two decisions, together with the published ratings, left only that rater possible in 4 of 600 data sets, and in none of the 300 with a true difference of 0.5 or more. In 13 others, two to four raters stayed possible.
    - After a withdrawal, from the two versions that Decision 31 asks for and the published ratings of the others: the half and the route of the rater who withdrew, how far the rater got, and whether the rater was kept or by which rules not. For a kept rater also the mean rating of each condition per set and a few single ratings, at most 16 of 176 in the reviewer's simulations. These used the means of the conditions only. Whether the differences between conditions make a few more ratings certain was not checked.
    - If the decision of a variant changed because of the rater who withdrew, the counts of the last version can also show that this rater answered Yes to the question about earlier tests (6 of 90 made-up data sets).
  - **Where the addendum leaves room.**
    - There is no pilot mode (§9.5 item 8), because there is no pilot (the entry of 15 Dec, 12:17, above).
    - The 8-per-half rule is judged once, on the kept raters, and holds for the sensitivity analyses too.
    - Screening rules 2–4 are applied to raters who completed both blocks. A rater who stopped is excluded by rule 5 alone, or with rule 1.
    - The draws of a replicate come in this order: raters of half A, raters of half B, then the items of the strata VCTK-2k A, VCTK-2k B, LTC-2k A and LTC-2k B. All 10,000 replicates of one of these are drawn before the next. An analysis of one set or one gender stratum draws its own items.
    - Estimates and replicates are rounded to 10 decimals, so that a replicate of 0 counts on both sides of the p-value.
    - The mean over all ratings (§9.4) is reported twice: with the unstratified bootstrap and with the stratified one of §9.1.
    - The mixed model has one difference per rater and item, so its rater × item variance and its residual are reported as one sum.
    - A coverage replicate is left out only if the natural target and the source have exactly the same mean. How many are left out is printed.
    - Raters whose code was disabled are kept, and the report gives their rater IDs.
    - The final run asks for the time of the close, with the time of day. It refuses a close after 31 Jan 2027, 23:59, an earlier time after which somebody registered, an export made while registration was on or before the 3 days of grace were over, and an early close without 10 kept raters in each half. In the last rule deleted codes make up for missing raters, because a rater who has withdrawn may have been among the 10. The script cannot tell when a code was deleted. When the rule needs deleted codes, the report gives the number of missing raters and says that they may have withdrawn. Sessions that began after the close are left out, and their number is printed.
  - **What is published (§11.5).** The ratings file holds the ratings of the raters who passed the sound check and answered every trial, with rater ID, route, half, whether the rater was kept and by which rules not, the position, the trial and its condition. It holds no number of plays and no response time. The report gives the sha256 of every input, and one for all results files together.
  - **Where the answers are.** The script reads the export as a stream from the server, so no copy of it is written on the author's Mac. An export for a screening run is deleted from the server at once; the final one stays there until the paper is published (§11.5). The ratings and the file about the listeners are written outside the repository, which is public, until then, because a rater can withdraw until then.
  - **Files.**
    - `mvc/mos/analyse_listening.py`: a75482ef1dda5f4855d9a77fed9082a46f147ed27f544a918de3207a1c38ef1a
    - `mvc/mos/get_export.sh`: 82a28048e68e8e5f220776229a1e6c70a9b31b180c031ddbe6fd9603e02c0a85
    - `mvc/mos/tests/test_analyse_listening.py`: a88871e26da7f373e8151cee7b435b306f8016b9cc41fc9705d9e373d97de801
    - `mvc/mos/README.md`: dfa597837e59493c201a54ece3e14c154dc37d123f1aa245c9b6c51c5d5279ea (replaces the sha256 logged on 15 Dec at 12:17)
- **Next: collection (§12 step 8).** The author announces the test. During the collection only the script's screening mode is run, for the stopping rule of §7.1; it shows no rating.
