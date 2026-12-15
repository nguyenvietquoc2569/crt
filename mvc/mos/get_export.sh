#!/bin/bash
# The answers of the listening test, as a tar stream on standard output for analyse_listening.py (README.md, "Screening
# and analysis"). Makes an export of all sessions on the server, saves the raters list and the status in it, sends it,
# and deletes it from the server, also when a later step fails; with "keep" it stays there.
#
#   CEAI_VM=user@address mvc/mos/get_export.sh [keep] | .venv-stats/bin/python mvc/mos/analyse_listening.py ...
case "$*" in ''|keep) ;; *) echo "get_export.sh: $*? Only \"keep\" or nothing" >&2; exit 2;; esac
ssh "${CEAI_VM:?is not set: the ssh login of the server (README.md, Hosting)}" sudo bash -s "$@" <<'EOF'
set -euo pipefail
umask 077
cd /var/lib/ceai-mos
A=http://$(k3s kubectl -n ceai get svc mos -o jsonpath={.spec.clusterIP}):8790/listening-test/api/admin
api() { curl -sSf -H 'Host: 127.0.0.1' -H @<(echo "Authorization: Bearer $(cat admin_token)") "$@"; }
made=$(api -H 'Content-Type: application/json' -d '{"completed_only": false}' $A/export)
E=$(echo "$made" | grep -o '"dir":"[^"]*' | grep -o '[^/]*$')
[ "${1:-}" = keep ] || trap 'rm -rf "export/${E:?}"' EXIT
for x in raters status; do api $A/$x > export/$E/$x.json; done
tar -C export -cf - $E
EOF
