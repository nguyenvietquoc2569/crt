#!/bin/bash
#SBATCH --job-name=mvc_xmvc7
#SBATCH --output=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc7_%j.out
#SBATCH --error=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc7_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --mem=48G
#SBATCH --time=12:00:00
# X-mvc-7 (DEVIATIONS_mvc_v1.md, "X-mvc-7"), exploratory and descriptive: the T1 outputs of the four baselines and of
# mvc_v1 at 30 s on both sets and the source recordings, encoded by Mimi and decoded from the tokens of 32 and of 8
# codebooks, and mvc_v1's own tokens cut to 8 codebooks (xmvc7_tokens.py, NEW). It writes only under X=$MVC/xmvc7 and
# refuses to start unless $DEVIATIONS holds the X-mvc-7 section (§9: logged before any output exists), T1 and job M are
# done under their records, and the code, the record and the frozen ceai files are those of T1. Then:
#   - per set, the control: 16 pairs of mvc_v1_q32 converted again, through the wrapper that mvc_v1_q8 uses, against
#     T1's audio (xmvc2_check.py repro). If it fails, nothing is converted;
#   - mvc_v1_q8, and the encoded outputs of each system and recordings;
#   - T1's drift checks of the scorers; if one fails, nothing is scored;
#   - lab_rows.py, metrics.py (WER with large-v3, SIM, UTMOS) and score_ecapa.py.
# When every step and row check passed, $X/xmvc7.sha256 (the files to copy to the Mac) and $X/done are written. A job
# that stopped is resubmitted unchanged. Prints counts, never a metric value.   submit_xmvc7.sh submits it.
source /datastore/ceai/crt/mimi_vc/mvc/jobs/env.sh
source $WORK_DIR/mvc/jobs/t1_lib.sh
T1_TREE=$T
X=$MVC/xmvc7
T=$X                              # t1_lib.sh's helpers write under $T: here $X
ECAPA_SAVEDIR=$X/x2/ecapa_model
X7=$C/jobs/xmvc7_tokens.py
grep -q '^## X-mvc-7 ' $DEVIATIONS \
  || { echo "ERROR: $DEVIATIONS has no section X-mvc-7: log the decision first (§9): nothing run"; exit 1; }
t1_selection $RECORD_CFG || { echo "ERROR: selection or frozen-file check failed: nothing run"; exit 1; }
for f in m/t1/m.done m/t2/m.done; do
  t1_done_ok $T1_TREE/$f || { echo "ERROR: $T1_TREE/$f missing or written under another record: nothing run"; exit 1; }
done
[ ! -e $X/done ] || { echo "ERROR: $X/done exists: X-mvc-7 is done; nothing run"; exit 1; }
t1_journal_done || { echo "ERROR: nothing run"; exit 1; }
t1_ecapa_env || { echo "ERROR: X2's speechbrain site folder does not import: nothing run"; exit 1; }
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1
NEW=$(python $X7 systems)
mkdir -p $X
TIMES=$X/timings_$SLURM_JOB_ID.tsv

convert() {  # convert <set> <codebooks> <name> <out_dir> [<run_mvc.py options>]: mvc_v1 on its token route
  python -u $X7 convert --codebooks $2 -- --journal $J --pairs $J/pairs/$1.jsonl --set $1 --budget 30 --name $3 \
      --cfg "$(cat $RECORD_CFG/$CFG_MVC_V1_Q32)" --out_dir $4 "${@:5}" --device cuda
}
for SET in $T1_SETS; do
  stamp "$SET: control"
  REPRO=$X/repro/$(t1_run)
  convert $SET 32 mvc_v1_q32 $REPRO --max_pairs 16
  python -u $C/jobs/xmvc2_check.py repro --new $REPRO/$SET/30/mvc_v1_q32/manifest.jsonl --n 16 --min_snr 40 \
      --ref $T1_TREE/conv/$SET/30/mvc_v1_q32/manifest.jsonl \
    || { echo "ERROR: mvc_v1_q32.json does not give T1's audio any more: nothing converted; find the cause and log it"
         exit 1; }
  stamp "$SET: mvc_v1_q8"
  convert $SET 8 mvc_v1_q8 $X/conv
  [ $SET = vctk2k ] && PART=t1 || PART=t2
  for NAME in knnvc freevc seedvc facodec mvc_v1 source_copy; do
    stamp "$SET: $NAME encoded"
    case $NAME in
      mvc_v1) ROWS=$T1_TREE/conv/$SET/30/$NAME/manifest.jsonl ;;
      source_copy) ROWS=$J/v1/m/$PART/rows/${SET}_30.jsonl ;;
      *) ROWS=$J/v1/t4/bl/$SET/30/$NAME/manifest.jsonl ;;
    esac
    python -u $X7 encode --journal $J --rows $ROWS --base $NAME --set $SET --out_dir $X/conv
  done
  python -u $X7 conv --conv_dir $X/conv --set $SET --pairs $J/pairs/$SET.jsonl \
    || { echo "ERROR: nothing scored; resubmit unchanged"; exit 1; }
done

stamp "ECAPA smoke"
t1_score_ecapa --smoke || { echo "ERROR: the ECAPA smoke test failed: nothing scored"; exit 1; }
stamp "ECAPA drift check"
t1_drift_ecapa xmvc7 || { echo "ERROR: the ECAPA drift check failed: nothing scored; find the cause and log it"; exit 1; }
stamp "scorer drift check"
t1_drift_m xmvc7 || { echo "ERROR: the scorer drift check failed: nothing scored; find the cause and log it"; exit 1; }

mkdir -p $X/rows $X/metrics $X/ecapa                # metrics.py appends to its output and creates no folder
for SET in $T1_SETS; do
  G=${SET}_30
  E=
  [ $SET != vctk2k ] || E="--source_e $J/pairs/vctk2k_source_E.json"
  stamp "$G: rows"
  python -u $J/lab_rows.py --pairs $J/pairs/$SET.jsonl $E \
      $(for s in $NEW; do echo "--manifest $X/conv/$SET/30/$s/manifest.jsonl"; done) --out $X/rows/$G.jsonl \
    || { echo "ERROR: lab_rows.py failed: nothing more scored"; exit 1; }
  stamp "$G: metrics"
  python -u $J/metrics.py --in_jsonl $X/rows/$G.jsonl --out_jsonl $X/metrics/$G.jsonl --metrics wer,sim,utmos \
      --whisper_models large-v3 --wavlm_model $WAVLM --device cuda
  st $? metrics_$SET
  stamp "$G: metrics, source speaker"
  python -u $J/metrics.py --in_jsonl $X/rows/${G}_src.jsonl --out_jsonl $X/metrics/${G}_src.jsonl --metrics sim \
      --wavlm_model $WAVLM --device cuda
  st $? metrics_src_$SET
  python -u $T1_CHECK metrics --dir $X --g $G --pairs $J/pairs/$SET.jsonl --systems ${NEW// /,}
  st $? checks_$SET
  for k in '' _src; do
    stamp "$G: ECAPA$k"
    t1_score_ecapa --systems ${NEW// /,} --rows $X/rows/$G$k.jsonl --out $X/ecapa/$G$k.jsonl
    st $? ecapa${k}_$SET
  done
  python -u $T1_CHECK ecapa --rows_dir $X/rows --ecapa_dir $X/ecapa --g $G --pairs $J/pairs/$SET.jsonl --systems ${NEW// /,}
  st $? ecapa_check_$SET
done
stamp "done"
du -sh $X
if [ -z "$FAILED" ]; then
  python -u $C/jobs/xmvc1_check.py files --root $X --out $X/xmvc7.sha256 {metrics,ecapa}/{vctk2k,ltc2k}_30{,_src}.jsonl
  st $? sha256
fi
echo " finished X-mvc-7, failed steps:${FAILED:- none}: $(date)"
[ -z "$FAILED" ] && echo "job $SLURM_JOB_ID $(date '+%F %T') selection sha256 $RECORD_SHA256" > $X/done
[ -z "$FAILED" ]
