#!/usr/bin/env python3
"""DNSMOS of the X-mvc-2 variants (DEVIATIONS_mvc_v1.md, "X-mvc-2"; ANALYSIS_PLAN_mvc_v1.md §3.7) at 30 s on both sets
on the Mac, after the X-mvc-2 tree ($MVC/xmvc2 on ceai) is copied to --xr with sha256 and before analyze_xmvc2.py runs.
mvc_v1's DNSMOS rows are T1's (dnsmos_t1.py) and are not scored again.

It is dnsmos_xmvc1.py for the two systems of xmvc2_check.VARIANTS, whose rows share one metrics file per set: the same
checks (dnsmos_t1.py, the frozen dnsmos.py and the DNSMOS models by sha256; <xr>/<set>.done under the selection record;
the 30 s metric rows with the sha256 that <xr>/<set>.sha256 lists) and dnsmos_t1.run_batch, imported unchanged, which
copies the WAVs from ceai read-only, writes <xr>/dnsmos/<set>_30_<variant>.jsonl, deletes the summary file of means
unread (§8.3) and then the WAVs (unless --keep_wav). No metric value is read or printed. A batch whose output already
has one row per input row is skipped, so a stopped run is resumed by running it again.

The copy from ceai, from the repository root, once $X/vctk2k.done and $X/ltc2k.done exist (no WAV is copied here):

    D=/datastore/ceai/crt/mimi_vc/data_storage/mvc/xmvc2
    ssh ceai@hpc.uit.edu.vn "cd $D && cut -c67- vctk2k.sha256 ltc2k.sha256 | sort -u && ls vctk2k.sha256 ltc2k.sha256 \
        vctk2k.done ltc2k.done" > xmvc2_files.txt
    rsync -a --files-from=xmvc2_files.txt ceai@hpc.uit.edu.vn:$D/ paper/mimi_vc/results/xmvc2/
    .venv-stats/bin/python mvc/analysis/dnsmos_xmvc2.py --xr paper/mimi_vc/results/xmvc2 \
        --models paper/mimi_vc/models/dnsmos

Then copy <xr>/dnsmos/ back to $D/dnsmos/ with its sha256, as for T1 and X-mvc-1.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, '..', 'jobs')):
    if p not in sys.path:
        sys.path.insert(0, p)
import dnsmos_t1 as dt  # noqa: E402
import dnsmos_xmvc1 as dx1  # noqa: E402
from xmvc2_check import VARIANTS  # noqa: E402


def batches(xr):
    """[(set, variant, rows)] with rows [{pair_id, system[, wav]}] holding the ceai path; one row per pair."""
    out = []
    for s in dt.SETS:
        done = os.path.join(xr, f'{s}.done')
        if not os.path.exists(done) or \
                not open(done).read().strip().endswith(f'selection sha256 {dx1.RECORD_SHA256}'):
            raise SystemExit(f'ERROR: {done} missing or not written under the selection record {dx1.RECORD_SHA256}: '
                             f'X-mvc-2 on {s} is not done')
        rel = f'm/{dt.PART[s]}/metrics/{s}_30.jsonl'
        path = os.path.join(xr, rel)
        if not os.path.exists(path):
            raise SystemExit(f'ERROR: {path} missing')
        if dx1.listed(xr, s).get(rel) != dt.sha256(path):
            raise SystemExit(f'ERROR: {path} is not the file {xr}/{s}.sha256 lists: copy it again from ceai')
        got = {n: [] for n in VARIANTS}
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('system') not in got:
                raise SystemExit(f'ERROR: {path} holds a row of {r.get("system")}; the X-mvc-2 rows are of '
                                 f'{sorted(got)}')
            row = {'pair_id': r['pair_id'], 'system': r['system']}
            if r.get('wav') and 'error' not in r:     # a failed conversion's WAV does not exist: dnsmos.py's error row
                row['wav'] = dt.remote_path(r['wav'])
            got[r['system']].append(row)
        for n, rows in got.items():
            ids = [r['pair_id'] for r in rows]
            if not ids or len(ids) != len(set(ids)):
                raise SystemExit(f'ERROR: {path}: {len(ids)} rows of {n}, {len(set(ids))} pairs')
            out.append((s, n, rows))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--xr', required=True, help='the X-mvc-2 results on the Mac (layout as $MVC/xmvc2 on ceai)')
    ap.add_argument('--models', required=True, help='the durable DNSMOS folder (paper/mimi_vc/models/dnsmos)')
    ap.add_argument('--remote', default=dt.REMOTE)
    ap.add_argument('--python', default=dt.PYTHON, help='command that runs mvc/dnsmos.py with its dependencies')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--keep_wav', action='store_true')
    a = ap.parse_args(argv)
    if dt.sha256(dt.__file__) != dx1.DNSMOS_T1_SHA256:
        raise SystemExit(f'ERROR: {dt.__file__} differs from the sha256 {dx1.DNSMOS_T1_SHA256} T1 ran with')
    if dt.sha256(dt.DNSMOS_PY) != dt.DNSMOS_SHA256:
        raise SystemExit(f'ERROR: {dt.DNSMOS_PY} differs from the frozen sha256 {dt.DNSMOS_SHA256} (§3.7)')
    for k, v in dt.MODEL_SHA256.items():
        if dt.sha256(os.path.join(a.models, k)) != v:
            raise SystemExit(f'ERROR: {a.models}/{k} differs from the frozen sha256 {v} (§3.7)')
    work = batches(a.xr)
    a.mr = a.xr                                   # run_batch writes <mr>/dnsmos/<set>_30_<system>.jsonl, <mr>/wav/
    os.makedirs(os.path.join(a.xr, 'dnsmos', 'input'), exist_ok=True)
    os.makedirs(os.path.join(a.xr, 'wav'), exist_ok=True)
    print(f'{len(work)} batches, {sum(len(r) for _, _, r in work)} rows', flush=True)
    for b in work:
        print(dt.run_batch(*b, a), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
