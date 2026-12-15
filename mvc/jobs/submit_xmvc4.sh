#!/bin/bash
# submit_xmvc4.sh [STEP ...]: the jobs of X-mvc-4 (DEVIATIONS_mvc_v1.md) one after the other; STEP is train
# (job_xmvc4_train.slurm, about 40 h), vctk2k or ltc2k (job_xmvc4.slurm), all three by default. Each is submitted after
# slot_wait.sh (CRT's one job on the account) through submit_ceai.sh (the 1 h gap, the 03:00-04:10 blackout). It first
# waits (at most 24 h) for X-mvc-3, which shares the slot, and after train it waits until that job has left the queue:
# the sets are submitted only when $X/train.done exists. It refuses when the log on ceai has no X-mvc-4 section or when
# a named step is done. To continue after a stop, name the steps that are left. It reads no metric file.
# Tell the interpreter session before running it. Run it in tmux on login01:
#   bash -l -c "bash /datastore/ceai/crt/mimi_vc/mvc/jobs/submit_xmvc4.sh 2>&1 | tee -a /datastore/ceai/crt/mimi_vc/mvc/logs/submit_xmvc4.log"
M=/datastore/ceai/crt/mimi_vc/mvc
J=/datastore/ceai/crt/mimi_vc/benchmark/journal
D=/datastore/ceai/crt/mimi_vc/data_storage/mvc
X=$D/xmvc4
PAUSE=${PAUSE:-300}

say() { echo "$(date '+%F %T') submit_xmvc4: $*"; }

submit() {  # submit <script> [extra sbatch args]: sets JID
  local out
  bash $M/jobs/slot_wait.sh || exit 1
  out=$(cd $J && bash submit_ceai.sh "$@" | tee /dev/stderr)
  JID=$(awk -F'\t' '/^submitted: /{print $2}' <<< "$out")
  [ -n "$JID" ] || { say "ERROR: no job id from submit_ceai.sh for $*"; exit 1; }
  say "$(basename "$1") ${*:2} is job $JID"
}

left_queue() {  # left_queue <job id>: the queue can be read and does not hold the job
  local q
  q=$(squeue -h -u ceai -o %i 2>/dev/null) && ! grep -qx "$1" <<< "$q"
}

source /etc/profile.d/modules.sh 2>/dev/null
module load slurm >/dev/null 2>&1
STEPS=${*:-train vctk2k ltc2k}
for s in $STEPS; do
  case $s in
    train|vctk2k|ltc2k) ;;
    *) say "ERROR: $s is not a step (train, vctk2k, ltc2k)"; exit 1 ;;
  esac
  [ ! -e $X/$s.done ] || { say "ERROR: $X/$s.done exists: this step is done; nothing submitted"; exit 1; }
done
grep -q '^## X-mvc-4 ' $M/DEVIATIONS_mvc_v1.md \
  || { say "ERROR: $M/DEVIATIONS_mvc_v1.md has no section X-mvc-4: log the decision first; nothing submitted"; exit 1; }
n=0
until [ -e $D/xmvc3/done ]; do
  [ $n -lt 288 ] || { say "ERROR: X-mvc-3 is not done after 24 h; nothing submitted"; exit 1; }
  [ $((n % 12)) -ne 0 ] || say "waiting for X-mvc-3"
  n=$((n + 1)); sleep $PAUSE
done
for s in $STEPS; do
  if [ $s = train ]; then
    submit $M/jobs/job_xmvc4_train.slurm
    until left_queue $JID; do sleep $PAUSE; done
    sleep $PAUSE                                   # the login node may see a new file late
    say "job $JID has left the queue"
  else
    [ -e $X/train.done ] || { say "ERROR: $X/train.done missing: the second network is not trained; $s not submitted"
                              exit 1; }
    submit $M/jobs/job_xmvc4.slurm --export=ALL,ONLY=$s
  fi
done
say "submitted: $STEPS"
