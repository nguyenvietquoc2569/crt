#!/bin/bash
# submit_xmvc2.sh [SET ...]: submits job_xmvc2.slurm (X-mvc-2, DEVIATIONS_mvc_v1.md) once per SET (default vctk2k ltc2k)
# with ONLY=<set>, each after slot_wait.sh (CRT's jobs on the account) through submit_ceai.sh (the 1 h gap, the
# 03:00-04:10 blackout), as submit_xmvc1.sh does. It refuses (nothing submitted) when the log on ceai has no X-mvc-2
# section or when a named set's $X/<set>.done exists; the job checks everything else it needs. It does not wait for the
# jobs: resubmit a set that stopped by naming it, e.g. "submit_xmvc2.sh ltc2k". ECAPA_RESCORE=1 bash submit_xmvc2.sh
# <set> passes ECAPA_RESCORE=1. It reads no metric file.
# DNSMOS runs on the Mac after the copy of the files listed in $X/<set>.sha256 (mvc/analysis/dnsmos_xmvc2.py), then
# mvc/analysis/analyze_xmvc2.py; both check the copy against the lists.
# Tell the interpreter session before running it. Run it in tmux on login01:
#   bash -l -c "bash /datastore/ceai/crt/mimi_vc/mvc/jobs/submit_xmvc2.sh 2>&1 | tee -a /datastore/ceai/crt/mimi_vc/mvc/logs/submit_xmvc2.log"
M=/datastore/ceai/crt/mimi_vc/mvc
J=/datastore/ceai/crt/mimi_vc/benchmark/journal
X=/datastore/ceai/crt/mimi_vc/data_storage/mvc/xmvc2

say() { echo "$(date '+%F %T') submit_xmvc2: $*"; }

for x in "$@"; do
  case $x in
    vctk2k|ltc2k) ;;
    *) say "ERROR: $x is not a set (vctk2k, ltc2k)"; exit 1 ;;
  esac
done
grep -q '^## X-mvc-2 ' $M/DEVIATIONS_mvc_v1.md \
  || { say "ERROR: $M/DEVIATIONS_mvc_v1.md has no section X-mvc-2: log the decision first; nothing submitted"; exit 1; }
for SET in ${@:-vctk2k ltc2k}; do
  [ ! -e $X/$SET.done ] || { say "ERROR: $X/$SET.done exists: X-mvc-2 on $SET is done; nothing submitted"; exit 1; }
done
for SET in ${@:-vctk2k ltc2k}; do
  bash $M/jobs/slot_wait.sh || exit 1
  out=$(cd $J && bash submit_ceai.sh $M/jobs/job_xmvc2.slurm \
          --export=ALL,ONLY=$SET${ECAPA_RESCORE:+,ECAPA_RESCORE=$ECAPA_RESCORE} | tee /dev/stderr)
  JID=$(awk -F'\t' '/^submitted: /{print $2}' <<< "$out")
  [ -n "$JID" ] || { say "ERROR: no job id from submit_ceai.sh for job_xmvc2.slurm ONLY=$SET"; exit 1; }
  say "job_xmvc2.slurm ONLY=$SET is job $JID"
done
say "X-mvc-2 jobs submitted; when $X/<set>.done exists for both sets, copy the files listed in $X/<set>.sha256, the" \
    "two lists and the done files to the Mac (dnsmos_xmvc2.py's header), then run dnsmos_xmvc2.py and analyze_xmvc2.py"
