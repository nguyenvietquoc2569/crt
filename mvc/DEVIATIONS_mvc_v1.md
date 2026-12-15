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
- **Next (15 Dec 2026): §12 step 7.6, the pilot,** with the restarted site. The screening and analysis script of §9.5 is written, reviewed and committed before any answer is read, the pilot's included.
