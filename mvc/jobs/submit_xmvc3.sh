#!/bin/bash
# submit_xmvc3.sh: waits (at most 24 h) until X-mvc-2 is done on both sets, then submits job_xmvc3.slurm (X-mvc-3,
# DEVIATIONS_mvc_v1.md) once, after slot_wait.sh (CRT's jobs on the account) through submit_ceai.sh (the 1 h gap, the
# 03:00-04:10 blackout). It refuses when the log on ceai has no X-mvc-3 section or when $X/done exists. The analysis runs
# on the Mac after the copy of the files in $X/files.sha256 (mvc/analysis/analyze_xmvc3.py).
# Tell the interpreter session before running it. Run it in tmux on login01:
#   bash -l -c "bash /datastore/ceai/crt/mimi_vc/mvc/jobs/submit_xmvc3.sh 2>&1 | tee -a /datastore/ceai/crt/mimi_vc/mvc/logs/submit_xmvc3.log"
M=/datastore/ceai/crt/mimi_vc/mvc
J=/datastore/ceai/crt/mimi_vc/benchmark/journal
D=/datastore/ceai/crt/mimi_vc/data_storage/mvc

say() { echo "$(date '+%F %T') submit_xmvc3: $*"; }

grep -q '^## X-mvc-3 ' $M/DEVIATIONS_mvc_v1.md \
  || { say "ERROR: $M/DEVIATIONS_mvc_v1.md has no section X-mvc-3: log the decision first; nothing submitted"; exit 1; }
[ ! -e $D/xmvc3/done ] || { say "ERROR: $D/xmvc3/done exists: X-mvc-3 is done; nothing submitted"; exit 1; }
n=0
until [ -e $D/xmvc2/vctk2k.done ] && [ -e $D/xmvc2/ltc2k.done ]; do
  [ $n -lt 288 ] || { say "ERROR: X-mvc-2 is not done after 24 h; nothing submitted"; exit 1; }
  [ $((n % 12)) -ne 0 ] || say "waiting for X-mvc-2"
  n=$((n + 1)); sleep 300
done
bash $M/jobs/slot_wait.sh || exit 1
out=$(cd $J && bash submit_ceai.sh $M/jobs/job_xmvc3.slurm | tee /dev/stderr)
JID=$(awk -F'\t' '/^submitted: /{print $2}' <<< "$out")
[ -n "$JID" ] || { say "ERROR: no job id from submit_ceai.sh for job_xmvc3.slurm"; exit 1; }
say "job_xmvc3.slurm is job $JID"
