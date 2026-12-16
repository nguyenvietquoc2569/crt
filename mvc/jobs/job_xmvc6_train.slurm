#!/bin/bash
#SBATCH --job-name=mvc_xmvc6_train
#SBATCH --output=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc6_train_%j.out
#SBATCH --error=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc6_train_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
# X-mvc-6, the training of one arm (DEVIATIONS_mvc_v1.md, "X-mvc-6"): ARM is clean, nospk or small (xmvc6_run.py, ARMS).
# R1's settings, read from its frozen args.json, with the arm's one change, R1's seed and R1's resources, up to step
# 100,000. It writes only under X=$MVC/xmvc6 and, for clean, $MIMI, and refuses unless $DEVIATIONS holds the X-mvc-6
# section, the training and feature code is the frozen one and $X/$ARM.done is absent. Then:
#   - for clean: links to R1's shards without the perturbed copies, and the Whisper features of the recordings (four
#     processes, about 1.5 h), checked against those of the perturbed copies. These 35 GiB lie in $MIMI on the node's own
#     disk, because the account's quota has no room for them, and the folder is removed when the job ends. A job that is
#     killed may leave it behind; the next one on that node goes on from it;
#   - the training (xmvc6_run.py train): it ends with an error at the first logged step whose batch or learning rate is
#     not R1's, and it ends for good when the snapshot of step 100,000 is written. Submitted again, it resumes from
#     last.pt;
#   - the checks of xmvc6_run.py trained, then $X/$ARM.done ("job <id> <date> snapshot sha256 <sha256>").
# Nothing is scored here.   submit_xmvc6.sh submits it
source /datastore/ceai/crt/mimi_vc/mvc/jobs/env.sh
C=$WORK_DIR/mvc
X=$MVC/xmvc6
MIMI=/tmp/mvc_xmvc6_clean
R1=$MVC/runs/r1
RUN=$X/runs/$ARM
FREEZE=$C/FREEZE_mvc_v1.sha256
DEVIATIONS=$C/DEVIATIONS_mvc_v1.md
R6=$C/jobs/xmvc6_run.py
case "${ARM:-}" in
  clean|nospk|small) ;;
  *) echo "ERROR: ARM='${ARM:-}' is not clean, nospk or small: nothing run"; exit 1 ;;
esac
grep -q '^## X-mvc-6 ' $DEVIATIONS \
  || { echo "ERROR: $DEVIATIONS has no section X-mvc-6: log the decision first: nothing run"; exit 1; }
[ ! -e $X/$ARM.done ] || { echo "ERROR: $X/$ARM.done exists: the arm is trained; nothing run"; exit 1; }
python -u $R6 code --freeze $FREEZE --code_dir $C || { echo "ERROR: nothing trained"; exit 1; }
mkdir -p $X/runs
if [ ! -e $RUN/ema_0100000.pt ]; then
  if [ $ARM = clean ]; then
    echo " features: $(date)"
    mkdir -p $MIMI && [ -O $MIMI ] && [ ! -L $MIMI ] \
      || { echo "ERROR: $MIMI is not a folder of this account: nothing trained"; exit 1; }
    trap 'rm -rf $MIMI' EXIT
    python -u $R6 mirror --r1 $R1 --freeze $FREEZE --mimi $MIMI || { echo "ERROR: nothing trained"; exit 1; }
    PIDS=
    for i in 0 1 2 3; do
      OMP_NUM_THREADS=2 python -u $R6 features --mimi $MIMI --raw $RAW --part $i --parts 4 &
      PIDS="$PIDS $!"
    done
    RC=0
    for p in $PIDS; do wait $p || RC=1; done
    [ $RC -eq 0 ] && python -u $R6 features_check --mimi $MIMI \
      || { echo "ERROR: the features are not complete: nothing trained; find the cause, or resubmit"; exit 1; }
  fi
  ARGS=$(python -u $R6 args --arm $ARM --r1 $R1 --freeze $FREEZE --mimi $MIMI --out $RUN) \
    || { echo "ERROR: the settings cannot be passed to train.py: nothing trained"; exit 1; }
  echo " training, $ARM: $(date)"
  python -u $R6 train --ref $R1 -- $ARGS \
    || { echo "ERROR: the training stopped; find the cause, or resubmit to continue from $RUN/last.pt"; exit 1; }
fi
echo " trained: $(date)"
S=$(python -u $R6 trained --arm $ARM --r1 $R1 --freeze $FREEZE --mimi $MIMI --run_dir $RUN)
RC=$?
echo "$S"
[ $RC -eq 0 ] || { echo "ERROR: $X/$ARM.done not written"; exit 1; }
echo "job $SLURM_JOB_ID $(date '+%F %T') $(tail -n 1 <<< "$S")" > $X/$ARM.done
echo " finished: $(date)"
