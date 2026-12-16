#!/bin/bash
#SBATCH --job-name=mvc_xmvc6
#SBATCH --output=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc6_%j.out
#SBATCH --error=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc6_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --mem=48G
#SBATCH --time=24:00:00
# X-mvc-6, the evaluation (DEVIATIONS_mvc_v1.md, "X-mvc-6"): the 15 runs of xmvc6_run.py (RUNS) on the 1,000 pairs of
# Dev at 30 s. It converts no test pair; the only rows of a test set it reads are the 32 of T1's drift checks. It
# writes only under X=$MVC/xmvc6 and refuses to start unless $DEVIATIONS holds the X-mvc-6 section, the three arms are
# trained, X-mvc-4 is done (its network is scored on Dev only after its test sets), and the code, the record and the
# frozen ceai files are those of T1. Then:
#   - cfg, pair lists and snapshot sha256 (xmvc6_run.py setup);
#   - the reconversion control: 16 pairs with mvc_v1 itself against the audio of r2_1/r2_1_c1_w1, the Dev run with these
#     settings that R2.1 read on 28 Oct 2026. If it fails, nothing is converted;
#   - the runs, through the frozen run_mvc.py;
#   - T1's drift checks of the scorers; if one fails, nothing is scored;
#   - lab_rows.py, metrics.py with eval_dev.sh's options, score_ecapa.py and acoustic_guard.py.
# When every step and row check passed, $X/xmvc6.sha256 (the files to copy to the Mac) and $X/done are written. A job
# that stopped is resubmitted unchanged. Prints counts, never a metric value.   submit_xmvc6.sh submits it.
source /datastore/ceai/crt/mimi_vc/mvc/jobs/env.sh
source $WORK_DIR/mvc/jobs/t1_lib.sh
X=$MVC/xmvc6
T=$X                              # t1_lib.sh's helpers write under $T: here $X
ECAPA_SAVEDIR=$X/x2/ecapa_model
R6=$C/jobs/xmvc6_run.py
G=dev_30
grep -q '^## X-mvc-6 ' $DEVIATIONS \
  || { echo "ERROR: $DEVIATIONS has no section X-mvc-6: log the decision first: nothing run"; exit 1; }
for f in $X/{clean,nospk,small}.done $MVC/xmvc4/{train,vctk2k,ltc2k}.done; do
  [ -e $f ] || { echo "ERROR: $f missing: nothing run"; exit 1; }
done
t1_selection $RECORD_CFG || { echo "ERROR: selection or frozen-file check failed: nothing run"; exit 1; }
[ ! -e $X/done ] || { echo "ERROR: $X/done exists: X-mvc-6 is done; nothing run"; exit 1; }
t1_journal_done || { echo "ERROR: nothing run"; exit 1; }
t1_ecapa_env || { echo "ERROR: X2's speechbrain site folder does not import: nothing run"; exit 1; }
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1
TIMES=$X/timings_$SLURM_JOB_ID.tsv

stamp "setup"
python -u $R6 setup --src $RECORD_CFG/$CFG_MVC_V1 --pairs $J/pairs/dev.jsonl --ids $C/pairs/dev_s100.txt --out $X \
  || { echo "ERROR: nothing converted"; exit 1; }
PAIRS=$X/pairs_dev.jsonl
convert() {  # convert <name> <cfg> <pairs> <out_dir>
  python -u $C/run_mvc.py --journal $J --pairs $3 --set dev --budget 30 --name $1 --cfg "$(cat $2)" --out_dir $4 \
      --device cuda
}
man() { echo $1/dev/30/$2/manifest.jsonl; }          # man <conv dir> <run>

stamp "reconversion control"
REPRO=$X/repro/$(t1_run)
convert mvc_v1 $RECORD_CFG/$CFG_MVC_V1 $X/pairs_control.jsonl $REPRO
python -u $C/jobs/xmvc5_run.py same --new $(man $REPRO mvc_v1) --ref $(man $MVC/eval/r2_1/r2_1_c1_w1/conv r2_1_c1_w1) \
    --n 16 --min_snr 40 \
  || { echo "ERROR: mvc_v1.json does not give the Dev audio of R2.1 any more: nothing converted; find the cause and" \
            "log it"; exit 1; }

RUNS=$(python $R6 runs)
for NAME in $RUNS; do
  stamp "$NAME"
  convert $NAME $X/cfg/$NAME.json $PAIRS $X/conv
  st $? conv_$NAME
done
[ -z "$FAILED" ] || { echo "ERROR: failed steps:$FAILED: nothing scored; resubmit unchanged"; exit 1; }
python -u $R6 conv --conv_dir $X/conv --pairs $PAIRS || { echo "ERROR: nothing scored; resubmit unchanged"; exit 1; }

stamp "ECAPA smoke"
t1_score_ecapa --smoke || { echo "ERROR: the ECAPA smoke test failed: nothing scored"; exit 1; }
stamp "ECAPA drift check"
t1_drift_ecapa xmvc6 || { echo "ERROR: the ECAPA drift check failed: nothing scored; find the cause and log it"; exit 1; }
stamp "scorer drift check"
t1_drift_m xmvc6 || { echo "ERROR: the scorer drift check failed: nothing scored; find the cause and log it"; exit 1; }

mkdir -p $X/rows $X/metrics $X/ecapa $X/guard       # metrics.py appends to its output and creates no folder
stamp "rows"
python -u $J/lab_rows.py --pairs $J/pairs/dev.jsonl $(for s in $RUNS; do echo "--manifest $(man $X/conv $s)"; done) \
    --out $X/rows/$G.jsonl || { echo "ERROR: lab_rows.py failed: nothing scored"; exit 1; }
stamp "metrics"
python -u $J/metrics.py --in_jsonl $X/rows/$G.jsonl --out_jsonl $X/metrics/$G.jsonl --metrics wer,sim,utmos \
    --whisper_models large-v3 --wavlm_model $WAVLM --device cuda
st $? metrics
stamp "metrics, source speaker"
python -u $J/metrics.py --in_jsonl $X/rows/${G}_src.jsonl --out_jsonl $X/metrics/${G}_src.jsonl --metrics sim \
    --wavlm_model $WAVLM --device cuda
st $? metrics_src
python -u $T1_CHECK metrics --dir $X --g $G --pairs $PAIRS --systems ${RUNS// /,}
st $? checks
for k in '' _src; do
  stamp "ECAPA $G$k"
  t1_score_ecapa --systems ${RUNS// /,} --rows $X/rows/$G$k.jsonl --out $X/ecapa/$G$k.jsonl
  st $? ecapa$k
done
python -u $T1_CHECK ecapa --rows_dir $X/rows --ecapa_dir $X/ecapa --g $G --pairs $PAIRS --systems ${RUNS// /,}
st $? ecapa_check
stamp "guards"
python -u $C/acoustic_guard.py --rows $X/rows/$G.jsonl --out $X/guard/$G.jsonl --workers ${SLURM_CPUS_PER_TASK:-8} > /dev/null
st $? guard
rm -f $X/guard/$G.summary.json                       # acoustic_guard.py's means: deleted unread, as in T1
python -u $T1_CHECK guard --guard $X/guard/$G.jsonl --pairs $PAIRS --systems ${RUNS// /,}
st $? guard_check
stamp "done"
du -sh $X
if [ -z "$FAILED" ]; then
  python -u $C/jobs/xmvc1_check.py files --root $X --out $X/xmvc6.sha256 $(printf 'cfg/%s.json ' $RUNS) snapshots.sha256 \
      pairs_dev.jsonl {clean,nospk,small}.done runs/{clean,nospk,small}/{args.json,train.log} \
      {rows,metrics,ecapa}/${G}{,_src}.jsonl guard/$G.jsonl
  st $? sha256
fi
echo " finished X-mvc-6, failed steps:${FAILED:- none}: $(date)"
[ -z "$FAILED" ] && echo "job $SLURM_JOB_ID $(date '+%F %T') selection sha256 $RECORD_SHA256" > $X/done
[ -z "$FAILED" ]
