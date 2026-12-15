#!/bin/bash
#SBATCH --job-name=mvc_xmvc4_train
#SBATCH --output=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc4_train_%j.out
#SBATCH --error=/datastore/ceai/crt/mimi_vc/mvc/logs/mvc_xmvc4_train_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00
# X-mvc-4, the training (DEVIATIONS_mvc_v1.md, "X-mvc-4"): R1's recipe once more with --seed 1 in runs/r1s1, with R1's
# resources (job_r1.slurm). Everything random in train.py follows the seed: the initial weights, the order of the data,
# the noise and the frames behind the normalisation statistics. Every other setting is read from R1's frozen args.json
# (xmvc4_check.py args). The job refuses unless $DEVIATIONS holds the X-mvc-4 decision (§9: logged before any output
# exists), the training code is the frozen one and $X/train.done is absent. Then:
#   - the training control: train.py has gained options since R1 started (init_ckpt, null_noise_prompt, rewarm), so the
#     current code first runs R1's settings with R1's seed for 300 steps into $X/control and must repeat R1's log and
#     statistics (xmvc4_check.py repeat). If it does not, nothing is trained;
#   - the training, 200k steps, resumed from last.pt when the job is submitted again (job_r1.slurm took 40.1 h);
#   - xmvc4_check.py trained, then $X/train.done ("job <id> <date> snapshot sha256 <sha256>") for job_xmvc4.slurm.
# The network is never scored here and no snapshot is chosen: the one at 200k steps is used, whatever its losses.
#   submit_xmvc4.sh submits it
source /datastore/ceai/crt/mimi_vc/mvc/jobs/env.sh
C=$WORK_DIR/mvc
X=$MVC/xmvc4
R1=$MVC/runs/r1
RUN=$MVC/runs/r1s1
FREEZE=$C/FREEZE_mvc_v1.sha256
DEVIATIONS=$C/DEVIATIONS_mvc_v1.md
CHECK=$C/jobs/xmvc4_check.py
export PYTHONPATH=$C${PYTHONPATH:+:$PYTHONPATH}      # xmvc4_check.py args imports train.py's parser
grep -q '^## X-mvc-4 ' $DEVIATIONS \
  || { echo "ERROR: $DEVIATIONS has no section X-mvc-4: log the decision first (§9): nothing run"; exit 1; }
[ ! -e $X/train.done ] || { echo "ERROR: $X/train.done exists: the network is trained; nothing run"; exit 1; }
python -u $CHECK code --freeze $FREEZE --code_dir $C || { echo "ERROR: nothing trained"; exit 1; }
mkdir -p $X
if [ ! -f $RUN/last.pt ]; then
  echo " training control: $(date)"
  rm -rf $X/control
  ARGS=$(python -u $CHECK args --ref $R1/args.json --freeze $FREEZE --seed 0 --steps 300 --out $X/control) \
    || { echo "ERROR: R1's settings cannot be passed to train.py: nothing trained"; exit 1; }
  python -u $C/train.py $ARGS || { echo "ERROR: the training control stopped: nothing trained"; exit 1; }
  python -u $CHECK repeat --log $X/control/train.log --ref $R1/train.log --stats $X/control/stats.npz \
      --ref_stats $R1/stats.npz --steps 100,200,300 --tol 0.002 \
    || { echo "ERROR: the current code does not repeat R1: nothing trained; find the cause and log it"; exit 1; }
  rm -f $X/control/last.pt $X/control/ema_last.pt    # 2.4 GB of weights after 300 steps; the log and statistics stay
fi
ARGS=$(python -u $CHECK args --ref $R1/args.json --freeze $FREEZE --seed 1 --out $RUN) \
  || { echo "ERROR: R1's settings cannot be passed to train.py: nothing trained"; exit 1; }
echo " training, seed 1: $(date)"
python -u $C/train.py $ARGS || { echo "ERROR: train.py stopped; resubmit to continue from $RUN/last.pt"; exit 1; }
echo " trained: $(date)"
S=$(python -u $CHECK trained --run_dir $RUN --ref $R1/args.json --freeze $FREEZE --seed 1 --steps 200000)
RC=$?
echo "$S"
[ $RC -eq 0 ] || { echo "ERROR: $X/train.done not written"; exit 1; }
echo "job $SLURM_JOB_ID $(date '+%F %T') $(tail -n 1 <<< "$S")" > $X/train.done
echo " finished: $(date)"
