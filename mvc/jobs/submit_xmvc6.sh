#!/bin/bash
# submit_xmvc6.sh [STEP ...]: the jobs of X-mvc-6 (DEVIATIONS_mvc_v1.md; Dev only) one after the other. STEP is clean,
# nospk or small (job_xmvc6_train.slurm for that arm) or eval (job_xmvc6.slurm); all four in this order by default. Each
# is submitted after slot_wait.sh (CRT's one job on the account) through submit_ceai.sh (the 1 h gap, the 03:00-04:10
# blackout), and the next step waits until the job has left the queue. An arm whose job stopped leaves no $X/<arm>.done;
# the script says so and goes on, and eval is submitted only when all three are there. To continue after a stop, name
# the steps that are left. It first waits, at most 5 days, until submit_xmvc4.sh, submit_xmvc5.sh and submit_xmvc7.sh
# no longer run: they share the slot and go first. NOWAIT=1 skips that. It refuses when the log on ceai has no X-mvc-6
# section or a named step is done. It reads no metric file.
# Tell the interpreter session before running it. Run it in tmux on login01:
#   bash -l -c "bash /datastore/ceai/crt/mimi_vc/mvc/jobs/submit_xmvc6.sh 2>&1 | tee -a /datastore/ceai/crt/mimi_vc/mvc/logs/submit_xmvc6.log"
M=/datastore/ceai/crt/mimi_vc/mvc
J=/datastore/ceai/crt/mimi_vc/benchmark/journal
X=/datastore/ceai/crt/mimi_vc/data_storage/mvc/xmvc6
PAUSE=${PAUSE:-300}
ARMS="clean nospk small"

say() { echo "$(date '+%F %T') submit_xmvc6: $*"; }

submit() {  # submit <script> [extra sbatch args]: submits the job and waits until it has left the queue
  local out
  bash $M/jobs/slot_wait.sh || exit 1
  out=$(cd $J && bash submit_ceai.sh "$@" | tee /dev/stderr)
  JID=$(awk -F'\t' '/^submitted: /{print $2}' <<< "$out")
  [ -n "$JID" ] || { say "ERROR: no job id from submit_ceai.sh for $*"; exit 1; }
  say "$(basename "$1") ${*:2} is job $JID"
  until left_queue $JID; do sleep $PAUSE; done
  sleep $PAUSE                                     # the login node may see a new file late
  say "job $JID has left the queue"
}

left_queue() {  # left_queue <job id>: the queue can be read and does not hold the job
  local q
  q=$(squeue -h -u ceai -o %i 2>/dev/null) && ! grep -qx "$1" <<< "$q"
}

source /etc/profile.d/modules.sh 2>/dev/null
module load slurm >/dev/null 2>&1
STEPS=${*:-$ARMS eval}
for s in $STEPS; do
  case $s in
    clean|nospk|small) done=$X/$s.done ;;
    eval) done=$X/done ;;
    *) say "ERROR: $s is not a step ($ARMS eval)"; exit 1 ;;
  esac
  [ ! -e $done ] || { say "ERROR: $done exists: this step is done; nothing submitted"; exit 1; }
done
grep -q '^## X-mvc-6 ' $M/DEVIATIONS_mvc_v1.md \
  || { say "ERROR: $M/DEVIATIONS_mvc_v1.md has no section X-mvc-6: log the decision first; nothing submitted"; exit 1; }
n=0
while [ -z "${NOWAIT:-}" ] && pgrep -u "$(id -u)" -f 'jobs/submit_xmvc[457]\.sh' >/dev/null; do
  [ $n -lt 1440 ] || { say "ERROR: an earlier submitter still runs after 5 days; nothing submitted"; exit 1; }
  [ $((n % 36)) -ne 0 ] || say "waiting for submit_xmvc4.sh, submit_xmvc5.sh and submit_xmvc7.sh"
  n=$((n + 1)); sleep $PAUSE
done
for s in $STEPS; do
  if [ $s = eval ]; then
    for a in $ARMS; do
      [ -e $X/$a.done ] || { say "ERROR: $X/$a.done missing: $a is not trained; eval not submitted"; exit 1; }
    done
    submit $M/jobs/job_xmvc6.slurm
    [ -e $X/done ] && say "X-mvc-6 is done: copy the files listed in $X/xmvc6.sha256 to the Mac (dnsmos_xmvc6.py's" \
                          "header), then run dnsmos_xmvc6.py and analyze_xmvc6.py" \
      || { say "ERROR: $X/done missing: job $JID stopped; resubmit with: submit_xmvc6.sh eval"; exit 1; }
  else
    submit $M/jobs/job_xmvc6_train.slurm --export=ALL,ARM=$s
    [ -e $X/$s.done ] || say "ERROR: $X/$s.done missing: job $JID stopped; the next step goes on"
  fi
done
