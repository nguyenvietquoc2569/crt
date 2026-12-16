#!/bin/bash
# submit_xmvc7.sh: submits job_xmvc7.slurm (X-mvc-7, DEVIATIONS_mvc_v1.md; about 5.5 h) after slot_wait.sh (CRT's one job on
# the account) through submit_ceai.sh (the 1 h gap, the 03:00-04:10 blackout). It first waits, at most 5 days, until
# submit_xmvc4.sh and submit_xmvc5.sh no longer run: they share the slot and go first. NOWAIT=1 skips that. It refuses
# when the log on ceai has no X-mvc-7 section or when $X/done exists. It reads no metric file.
# Tell the interpreter session before running it. Run it in tmux on login01, before submit_xmvc6.sh, which waits for it:
#   bash -l -c "bash /datastore/ceai/crt/mimi_vc/mvc/jobs/submit_xmvc7.sh 2>&1 | tee -a /datastore/ceai/crt/mimi_vc/mvc/logs/submit_xmvc7.log"
M=/datastore/ceai/crt/mimi_vc/mvc
J=/datastore/ceai/crt/mimi_vc/benchmark/journal
X=/datastore/ceai/crt/mimi_vc/data_storage/mvc/xmvc7
PAUSE=${PAUSE:-300}

say() { echo "$(date '+%F %T') submit_xmvc7: $*"; }

[ ! -e $X/done ] || { say "ERROR: $X/done exists: X-mvc-7 is done; nothing submitted"; exit 1; }
grep -q '^## X-mvc-7 ' $M/DEVIATIONS_mvc_v1.md \
  || { say "ERROR: $M/DEVIATIONS_mvc_v1.md has no section X-mvc-7: log the decision first; nothing submitted"; exit 1; }
n=0
while [ -z "${NOWAIT:-}" ] && pgrep -u "$(id -u)" -f 'jobs/submit_xmvc[45]\.sh' >/dev/null; do
  [ $n -lt 1440 ] || { say "ERROR: submit_xmvc4.sh or submit_xmvc5.sh still runs after 5 days; nothing submitted"; exit 1; }
  [ $((n % 36)) -ne 0 ] || say "waiting for submit_xmvc4.sh and submit_xmvc5.sh"
  n=$((n + 1)); sleep $PAUSE
done
bash $M/jobs/slot_wait.sh || exit 1
out=$(cd $J && bash submit_ceai.sh $M/jobs/job_xmvc7.slurm | tee /dev/stderr)
JID=$(awk -F'\t' '/^submitted: /{print $2}' <<< "$out")
[ -n "$JID" ] || { say "ERROR: no job id from submit_ceai.sh for job_xmvc7.slurm"; exit 1; }
say "job_xmvc7.slurm is job $JID; when $X/done exists, copy the files listed in $X/xmvc7.sha256 to the Mac" \
    "(dnsmos_xmvc7.py's header), then run dnsmos_xmvc7.py and analyze_xmvc7.py"
