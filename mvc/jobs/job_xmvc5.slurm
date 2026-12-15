#!/bin/bash
#SBATCH --job-name=mvc_xmvc5
#SBATCH --output=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc5_%j.out
#SBATCH --error=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc5_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --mem=48G
#SBATCH --time=10:00:00
# X-mvc-5 (DEVIATIONS_mvc_v1.md, "X-mvc-5"), exploratory and on Dev only: the effect of the start noise and of relax by
# network, training length and guidance, the average of several samples, and four inference settings of mvc_v1, on the
# 100 pairs of Dev-S100 at 30 s. The runs are SCORED of xmvc5_run.py. It converts no test pair; the only rows of
# a test set it reads are the 32 of T1's drift checks. It writes only under X=$MVC/xmvc5 and refuses to start unless
# $DEVIATIONS holds the X-mvc-5 section and the code, the record and the frozen ceai files are those of T1. Then:
#   - cfg, pair list and snapshot sha256 (xmvc5_run.py setup);
#   - the reconversion control: the first 16 pairs with mvc_v1's settings against the audio of r2_1/r2_1_c1_w1, the
#     Dev-S100 run with these settings that R2.1 read on 28 Oct 2026. If it fails, nothing is converted;
#   - the plain runs (run_mvc.py, frozen), the run without speaker vectors and the samples (xmvc5_run.py). The samples
#     go to a folder of this attempt, because their averages need all samples of a pair in memory;
#   - the audio of the averages of one sample against the plain runs (must be equal to 40 dB), and of the five runs that
#     repeat earlier Dev runs against those ($X/same.jsonl; reported, since the code of three of them was older);
#   - T1's drift checks of the scorers; if one fails, nothing is scored;
#   - lab_rows.py, metrics.py with eval_dev.sh's options, score_ecapa.py and acoustic_guard.py on the 40 scored runs.
# When every step and row check passed, $X/xmvc5.sha256 (the files to copy to the Mac) and $X/done are written. A job
# that stopped is resubmitted unchanged. Prints counts, never a metric value.   submit_xmvc5.sh submits it.
source /datastore/ceai/crt/mimi_vc/mvc/jobs/env.sh
source $WORK_DIR/mvc/jobs/t1_lib.sh
X=$MVC/xmvc5
T=$X                              # t1_lib.sh's helpers write under $T: here $X
ECAPA_SAVEDIR=$X/x2/ecapa_model
RUN=$C/jobs/xmvc5_run.py
X1_CHECK=$C/jobs/xmvc1_check.py
G=dev_30
grep -q '^## X-mvc-5 ' $DEVIATIONS \
  || { echo "ERROR: $DEVIATIONS has no section X-mvc-5: log the decision first: nothing run"; exit 1; }
t1_selection $RECORD_CFG || { echo "ERROR: selection or frozen-file check failed: nothing run"; exit 1; }
[ ! -e $X/done ] || { echo "ERROR: $X/done exists: X-mvc-5 is done; nothing run"; exit 1; }
t1_journal_done || { echo "ERROR: nothing run"; exit 1; }
t1_ecapa_env || { echo "ERROR: X2's speechbrain site folder does not import: nothing run"; exit 1; }
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1
mkdir -p $X
TIMES=$X/timings_$SLURM_JOB_ID.tsv

stamp "setup"
python -u $RUN setup --src $RECORD_CFG/$CFG_MVC_V1 --pairs $J/pairs/dev.jsonl --ids $C/pairs/dev_s100.txt --out $X \
  || { echo "ERROR: nothing converted"; exit 1; }
PAIRS=$X/pairs_s100.jsonl
conv_plain() {  # conv_plain <run> <out_dir> [run_mvc.py arguments]
  python -u $C/run_mvc.py --journal $J --pairs $PAIRS --set dev --budget 30 --name $1 --cfg "$(cat $X/cfg/$1.json)" \
      --out_dir $2 --device cuda "${@:3}"
}
man() { echo $1/dev/30/$2/manifest.jsonl; }          # man <conv dir> <run>

stamp "reconversion control"
REPRO=$X/repro/$(t1_run)
conv_plain m200_v1_t0 $REPRO --max_pairs 16
python -u $RUN same --new $(man $REPRO m200_v1_t0) --ref $(man $MVC/eval/r2_1/r2_1_c1_w1/conv r2_1_c1_w1) --n 16 \
    --min_snr 40 \
  || { echo "ERROR: mvc_v1.json does not give the Dev audio of R2.1 any more: nothing converted; find the cause and" \
            "log it"; exit 1; }

for NAME in $(python $RUN plain); do
  stamp "$NAME"
  conv_plain $NAME $X/conv
  st $? conv_$NAME
done
stamp "m200_v1_nospk"
python -u $RUN nospk --journal $J --pairs $PAIRS --cfg_dir $X/cfg --out_dir $X/conv
st $? conv_nospk
SAMPLES=$X/samples/$(t1_run)
for BASE in p60_pl m200_v1; do
  [ ! -e $X/samples/$BASE.done ] || continue
  stamp "samples $BASE"
  python -u $RUN samples --base $BASE --journal $J --pairs $PAIRS --cfg_dir $X/cfg --out_dir $SAMPLES/conv \
      --stats_dir $SAMPLES/stats \
    && python -u $RUN same --new $(man $SAMPLES/conv ${BASE}_mean1) --ref $(man $X/conv ${BASE}_t1) --min_snr 40 \
        --log $SAMPLES/stats/$BASE.same.jsonl \
    && python -u $RUN same --new $(man $SAMPLES/conv ${BASE}_first_t0) --ref $(man $X/conv ${BASE}_t0) --min_snr 40 \
        --log $SAMPLES/stats/$BASE.same.jsonl \
    && cp $SAMPLES/stats/$BASE.json $SAMPLES/stats/$BASE.same.jsonl $X/samples/ \
    && mkdir -p $X/conv/dev/30 \
    && for k in 2 4 8; do ln -sfn $SAMPLES/conv/dev/30/${BASE}_mean$k $X/conv/dev/30/${BASE}_mean$k; done \
    && echo "job $SLURM_JOB_ID $(date '+%F %T') $SAMPLES" > $X/samples/$BASE.done
  st $? samples_$BASE
done
[ -z "$FAILED" ] || { echo "ERROR: failed steps:$FAILED: nothing scored; resubmit unchanged"; exit 1; }
python -u $RUN conv --conv_dir $X/conv --pairs $PAIRS || { echo "ERROR: nothing scored; resubmit unchanged"; exit 1; }

stamp "earlier Dev runs"
rm -f $X/same.jsonl
while read -r NAME OLD; do
  python -u $RUN same --new $(man $X/conv $NAME) --ref $(man $MVC/eval/$OLD/conv ${OLD#*/}) --log $X/same.jsonl
  st $? same_$NAME
done < <(python $RUN stored)

stamp "ECAPA smoke"
t1_score_ecapa --smoke || { echo "ERROR: the ECAPA smoke test failed: nothing scored"; exit 1; }
stamp "ECAPA drift check"
t1_drift_ecapa xmvc5 || { echo "ERROR: the ECAPA drift check failed: nothing scored; find the cause and log it"; exit 1; }
stamp "scorer drift check"
t1_drift_m xmvc5 || { echo "ERROR: the scorer drift check failed: nothing scored; find the cause and log it"; exit 1; }

mkdir -p $X/rows $X/metrics $X/ecapa $X/guard       # metrics.py appends to its output and creates no folder
SYSTEMS=$(python $RUN scored)
stamp "rows"
python -u $J/lab_rows.py --pairs $J/pairs/dev.jsonl $(for s in $SYSTEMS; do echo "--manifest $(man $X/conv $s)"; done) \
    --out $X/rows/$G.jsonl || { echo "ERROR: lab_rows.py failed: nothing scored"; exit 1; }
stamp "metrics"
python -u $J/metrics.py --in_jsonl $X/rows/$G.jsonl --out_jsonl $X/metrics/$G.jsonl --metrics wer,sim,utmos \
    --whisper_models large-v3 --wavlm_model $WAVLM --device cuda
st $? metrics
stamp "metrics, source speaker"
python -u $J/metrics.py --in_jsonl $X/rows/${G}_src.jsonl --out_jsonl $X/metrics/${G}_src.jsonl --metrics sim \
    --wavlm_model $WAVLM --device cuda
st $? metrics_src
python -u $T1_CHECK metrics --dir $X --g $G --pairs $PAIRS --systems ${SYSTEMS// /,}
st $? checks
for k in '' _src; do
  stamp "ECAPA $G$k"
  t1_score_ecapa --systems ${SYSTEMS// /,} --rows $X/rows/$G$k.jsonl --out $X/ecapa/$G$k.jsonl
  st $? ecapa$k
done
python -u $T1_CHECK ecapa --rows_dir $X/rows --ecapa_dir $X/ecapa --g $G --pairs $PAIRS --systems ${SYSTEMS// /,}
st $? ecapa_check
stamp "guards"
python -u $C/acoustic_guard.py --rows $X/rows/$G.jsonl --out $X/guard/$G.jsonl --workers ${SLURM_CPUS_PER_TASK:-8} > /dev/null
st $? guard
rm -f $X/guard/$G.summary.json                       # acoustic_guard.py's means: deleted unread, as in T1
python -u $T1_CHECK guard --guard $X/guard/$G.jsonl --pairs $PAIRS --systems ${SYSTEMS// /,}
st $? guard_check
stamp "done"
du -sh $X
if [ -z "$FAILED" ]; then
  python -u $X1_CHECK files --root $X --out $X/xmvc5.sha256 $(printf 'cfg/%s.json ' $SYSTEMS) snapshots.sha256 \
      pairs_s100.jsonl same.jsonl samples/{p60_pl,m200_v1}.{json,same.jsonl,done} {rows,metrics,ecapa}/${G}{,_src}.jsonl \
      guard/$G.jsonl
  st $? sha256
fi
echo " finished X-mvc-5, failed steps:${FAILED:- none}: $(date)"
[ -z "$FAILED" ] && echo "job $SLURM_JOB_ID $(date '+%F %T') selection sha256 $RECORD_SHA256" > $X/done
[ -z "$FAILED" ]
