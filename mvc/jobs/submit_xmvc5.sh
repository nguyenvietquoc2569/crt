#!/bin/bash
# submit_xmvc5.sh: submits job_xmvc5.slurm (X-mvc-5, DEVIATIONS_mvc_v1.md; Dev only, about 3 h) after slot_wait.sh (CRT's
# one job on the account) through submit_ceai.sh (the 1 h gap, the 03:00-04:10 blackout). It first waits, at most 5
# days, until submit_xmvc4.sh no longer runs: X-mvc-4 shares the slot and goes first. NOWAIT=1 skips that. It refuses
# when the log on ceai has no X-mvc-5 section or when $X/done exists. It reads no metric file.
# Tell the interpreter session before running it. Run it in tmux on login01:
#   bash -l -c "bash /datastore/ceai/crt/mimi_vc/mvc/jobs/submit_xmvc5.sh 2>&1 | tee -a /datastore/ceai/crt/mimi_vc/mvc/logs/submit_xmvc5.log"
M=/datastore/ceai/crt/mimi_vc/mvc
J=/datastore/ceai/crt/mimi_vc/benchmark/journal
X=/datastore/ceai/crt/mimi_vc/data_storage/mvc/xmvc5
PAUSE=${PAUSE:-300}

say() { echo "$(date '+%F %T') submit_xmvc5: $*"; }

[ ! -e $X/done ] || { say "ERROR: $X/done exists: X-mvc-5 is done; nothing submitted"; exit 1; }
grep -q '^## X-mvc-5 ' $M/DEVIATIONS_mvc_v1.md \
  || { say "ERROR: $M/DEVIATIONS_mvc_v1.md has no section X-mvc-5: log the decision first; nothing submitted"; exit 1; }
n=0
while [ -z "${NOWAIT:-}" ] && pgrep -u "$(id -u)" -f 'jobs/submit_xmvc4\.sh' >/dev/null; do
  [ $n -lt 1440 ] || { say "ERROR: submit_xmvc4.sh still runs after 5 days; nothing submitted"; exit 1; }
  [ $((n % 36)) -ne 0 ] || say "waiting for submit_xmvc4.sh"
  n=$((n + 1)); sleep $PAUSE
done
bash $M/jobs/slot_wait.sh || exit 1
out=$(cd $J && bash submit_ceai.sh $M/jobs/job_xmvc5.slurm | tee /dev/stderr)
JID=$(awk -F'\t' '/^submitted: /{print $2}' <<< "$out")
[ -n "$JID" ] || { say "ERROR: no job id from submit_ceai.sh for job_xmvc5.slurm"; exit 1; }
say "job_xmvc5.slurm is job $JID; when $X/done exists, copy the files listed in $X/xmvc5.sha256 to the Mac" \
    "(dnsmos_xmvc5.py's header), then run dnsmos_xmvc5.py and analyze_xmvc5.py"
