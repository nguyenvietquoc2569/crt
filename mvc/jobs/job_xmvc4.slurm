#!/bin/bash
#SBATCH --job-name=mvc_xmvc4
#SBATCH --output=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc4_%j.out
#SBATCH --error=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc4_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
# X-mvc-4, the test sets (DEVIATIONS_mvc_v1.md, "X-mvc-4"; mvc/ANALYSIS_PLAN_mvc_v1.md §9 on later test-set runs),
# exploratory and descriptive: mvc_r1s1, the network that job_xmvc4_train.slurm trained with R1's recipe and seed 1, at
# 200k steps, with mvc_v1's frozen inference settings, on one set per submission (ONLY=vctk2k or ONLY=ltc2k) at the 30 s
# budget only. The comparators are T1's mvc_v1 and the systems of the journal, which are not converted or scored again.
# It is job_xmvc2.slurm for one system of another run: it writes only under X=$MVC/xmvc4, runs the T1 commands of
# t1_lib.sh (whose $T is pointed at $X here) and refuses to start for the same reasons, and also unless $DEVIATIONS holds
# the X-mvc-4 decision (§9: logged before any output exists) and $X/train.done is there. Then, in this order:
#   - $X/cfg/mvc_r1s1.json (xmvc4_check.py cfg: mvc_v1.json with only run_dir changed) and $X/snapshot.sha256
#     (xmvc4_check.py snapshot: the snapshot $X/train.done names and that run's own stats.npz);
#   - the reconversion control: the set's first 16 pairs converted again with mvc_v1.json into $X/repro/<job>/ and
#     compared with T1's audio (xmvc2_check.py repro). If it fails, nothing is converted;
#   - run_mvc.py at 30 s into $X/conv/<set>/30/mvc_r1s1/ and the row check, with $X/conv/<set>.mvc_r1s1.conv.done as
#     job_xmvc1.slurm uses conv.done: retries only until every pair has been attempted, the error rows that remain are
#     failed conversions (§5.4), no conversion once $X/m/<part> exists;
#   - the drift checks of §8.3 (ECAPA, then WavLM-SV, UTMOS and Whisper); if one fails, nothing is scored;
#   - lab_rows.py, metrics.py, score_ecapa.py and acoustic_guard.py with T1's commands:
#     $X/m/<part>/{rows,metrics}/<set>_30{,_src}.jsonl, $X/x2/ecapa/<set>_30{,_src}.jsonl and $X/guard/<set>_30.jsonl;
#     acoustic_guard.py's means are deleted unread (§8.3).
# When every step and row check passed, $X/<set>.sha256 (the files to copy to the Mac) and then $X/<set>.done are
# written, in job_xmvc1.slurm's form. A job that stopped is resubmitted unchanged; ECAPA_RESCORE=1 as there. Prints
# counts, never a metric value.
#   submit_xmvc4.sh submits it (slot_wait.sh, then submit_ceai.sh with --export=ALL,ONLY=vctk2k and ONLY=ltc2k)
case ${ONLY:-} in
  vctk2k) PART=t1 ;;
  ltc2k) PART=t2 ;;
  *) echo "ERROR: ONLY=${ONLY:-} is not vctk2k or ltc2k (--export=ALL,ONLY=vctk2k)"; exit 1 ;;
esac
source /datastore/ceai/crt/mimi_vc/mvc/jobs/env.sh
source $WORK_DIR/mvc/jobs/t1_lib.sh
SET=$ONLY
NAME=mvc_r1s1
RUN=$MVC/runs/r1s1
SNAP=$RUN/ema_0200000.pt
T1_TREE=$T                        # the T1 tree of §8.2: its done files and mvc_v1's conversions are read
X=$MVC/xmvc4
T=$X                              # t1_lib.sh's helpers (t1_score, the drift checks) write under $T: here $X
ECAPA_SAVEDIR=$X/x2/ecapa_model_$SET
OUT=$X/m/$PART
X1_CHECK=$C/jobs/xmvc1_check.py
X2_CHECK=$C/jobs/xmvc2_check.py
X_CHECK=$C/jobs/xmvc4_check.py
grep -q '^## X-mvc-4 ' $DEVIATIONS \
  || { echo "ERROR: $DEVIATIONS has no section X-mvc-4: log the decision first (§9): nothing run"; exit 1; }
t1_selection $RECORD_CFG || { echo "ERROR: selection or frozen-file check failed: nothing run"; exit 1; }
for f in m/t1/m.done m/t2/m.done m/t3/m.done x2/x2.done guard/guard.done; do
  t1_done_ok $T1_TREE/$f || { echo "ERROR: $T1_TREE/$f missing or written under another record: T1 of mvc_v1 is" \
                                   "not done: nothing run"; exit 1; }
done
[ ! -e $X/$SET.done ] || { echo "ERROR: $X/$SET.done exists: X-mvc-4 on $SET is done; nothing run"; exit 1; }
[ -e $X/train.done ] || { echo "ERROR: $X/train.done missing: the second network is not trained; nothing run"; exit 1; }
t1_journal_done || { echo "ERROR: nothing run"; exit 1; }
t1_ecapa_env || { echo "ERROR: X2's speechbrain site folder does not import: nothing run"; exit 1; }
case ${ECAPA_RESCORE:-} in
  '') ;;
  1) for f in $X/x2/ecapa/${SET}_30{,_src}.jsonl; do
       [ ! -e $f ] || { rm -f $f && echo " ECAPA_RESCORE=1: deleted $f unread (log it as an operational change)"; }
     done ;;
  *) echo "ERROR: ECAPA_RESCORE=$ECAPA_RESCORE is not 1"; exit 1 ;;
esac
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1
mkdir -p $X/cfg
TIMES=$X/timings_${SET}_$SLURM_JOB_ID.tsv

stamp "cfg and snapshot"
python -u $X_CHECK cfg --src $RECORD_CFG/$CFG_MVC_V1 --run_dir $RUN --out $X/cfg/$NAME.json \
  || { echo "ERROR: the cfg is not mvc_v1.json with run_dir changed: nothing converted"; exit 1; }
python -u $X_CHECK snapshot --snapshot $SNAP --stats $RUN/stats.npz --train_done $X/train.done \
    --out $X/snapshot.sha256 || { echo "ERROR: nothing converted"; exit 1; }
SNAP_SHA=$(head -n 1 $X/snapshot.sha256 | cut -d' ' -f1)
x_done_line() { echo "job $SLURM_JOB_ID $(date '+%F %T') snapshot sha256 $SNAP_SHA selection sha256 $RECORD_SHA256"; }

stamp "reconversion control"
REPRO=$X/repro/$(t1_run)
python -u $C/run_mvc.py --journal $J --pairs $J/pairs/$SET.jsonl --set $SET --budget 30 --name mvc_v1 \
    --cfg "$(cat $RECORD_CFG/$CFG_MVC_V1)" --out_dir $REPRO --max_pairs 16 --device cuda
python -u $X2_CHECK repro --new $REPRO/$SET/30/mvc_v1/manifest.jsonl --n 16 --min_snr 40 \
    --ref $T1_TREE/conv/$SET/30/mvc_v1/manifest.jsonl \
  || { echo "ERROR: mvc_v1.json does not give T1's audio any more: nothing converted; find the cause and log it"
       exit 1; }

CONV_DONE=$X/conv/$SET.$NAME.conv.done
if [ -e $CONV_DONE ]; then
  grep -q "snapshot sha256 $SNAP_SHA selection sha256 $RECORD_SHA256\$" $CONV_DONE \
    || { echo "ERROR: $CONV_DONE was written under another snapshot or record: nothing run"; exit 1; }
  echo " $CONV_DONE exists: every pair has been attempted, no more conversion (§5.4); the manifest is checked again"
else
  [ ! -e $OUT ] || { echo "ERROR: $OUT exists without $CONV_DONE: no conversion once a metric may exist (§5.4)"; exit 1; }
  stamp "$SET 30 s: $NAME"
  python -u $C/run_mvc.py --journal $J --pairs $J/pairs/$SET.jsonl --set $SET --budget 30 --name $NAME \
      --cfg "$(cat $X/cfg/$NAME.json)" --out_dir $X/conv --device cuda
  echo "  run_mvc.py exit $?"
fi
python -u $X1_CHECK conv --manifest $X/conv/$SET/30/$NAME/manifest.jsonl --pairs $J/pairs/$SET.jsonl --set $SET \
    --name $NAME --cfg $X/cfg/$NAME.json --snapshot_sha $X/snapshot.sha256 --commit $DESCRIBE_COMMIT \
  || { echo "ERROR: the manifest does not pass its check: nothing scored; resubmit unchanged while $CONV_DONE does" \
            "not exist (run_mvc.py retries error rows until every pair has been attempted, §5.4)"; exit 1; }
[ -e $CONV_DONE ] || x_done_line > $CONV_DONE

stamp "ECAPA smoke"
t1_score_ecapa --smoke || { echo "ERROR: the ECAPA smoke test failed: nothing scored"; exit 1; }
stamp "ECAPA drift check"
t1_drift_ecapa xmvc4_$SET || { echo "ERROR: the ECAPA drift check failed: nothing scored; find the cause and log it" \
                                    "as a deviation (§8.3)"; exit 1; }
stamp "scorer drift check"
t1_drift_m xmvc4_$SET || { echo "ERROR: the scorer drift check failed: nothing scored; find the cause and log it as a" \
                                "deviation (§8.3)"; exit 1; }
mkdir -p $OUT/rows $OUT/metrics   # metrics.py appends to its output and creates no folder
t1_score $OUT $SET 30 $NAME

mkdir -p $X/x2/ecapa
for k in '' _src; do
  stamp "ECAPA ${SET}_30$k"
  t1_score_ecapa --systems $NAME --rows $OUT/rows/${SET}_30$k.jsonl --out $X/x2/ecapa/${SET}_30$k.jsonl
  echo "  score_ecapa.py exit $?"
done
python -u $T1_CHECK ecapa --rows_dir $OUT/rows --ecapa_dir $X/x2/ecapa --g ${SET}_30 --pairs $J/pairs/$SET.jsonl \
    --systems $NAME
st $? ecapa_$SET

stamp "guards $SET"
GIN=$X/guard/input/${SET}_30.jsonl
GTMP=$X/tmp/guard_$SET            # outside $X/guard, so the other set's guard check never sees its summary file
python -u $T1_CHECK guard_rows --out $GIN --src $OUT/rows/${SET}_30.jsonl=$NAME
S=$?
st $S guard_input_$SET
if [ $S -eq 0 ]; then
  rm -rf $GTMP $X/guard/${SET}_30.jsonl           # a stopped or earlier run's output, unread
  python -u $C/acoustic_guard.py --rows $GIN --out $GTMP/${SET}_30.jsonl --workers ${SLURM_CPUS_PER_TASK:-8} > /dev/null
  S=$?
  rm -f $GTMP/${SET}_30.summary.json              # acoustic_guard.py's means: deleted unread (§8.3)
  [ $S -ne 0 ] || mv $GTMP/${SET}_30.jsonl $X/guard/${SET}_30.jsonl || S=1
  rm -rf $GTMP
  st $S guard_$SET
  python -u $T1_CHECK guard --guard $X/guard/${SET}_30.jsonl --pairs $J/pairs/$SET.jsonl --systems $NAME
  st $? guard_rows_$SET
fi
stamp "done"
du -sh $X
if [ -z "$FAILED" ]; then
  python -u $X1_CHECK files --root $X --out $X/$SET.sha256 cfg/$NAME.json snapshot.sha256 \
      conv/$SET.$NAME.conv.done m/$PART/{rows,metrics}/${SET}_30{,_src}.jsonl \
      x2/ecapa/${SET}_30{,_src}.jsonl guard/${SET}_30.jsonl
  st $? sha256_$SET
fi
echo " finished X-mvc-4 on $SET, failed steps:${FAILED:- none}: $(date)"
[ -z "$FAILED" ] && x_done_line > $X/$SET.done
[ -z "$FAILED" ]
