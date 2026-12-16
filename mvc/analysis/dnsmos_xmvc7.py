#!/usr/bin/env python3
"""DNSMOS of the 13 systems of X-mvc-7 (DEVIATIONS_mvc_v1.md, "X-mvc-7") on both sets, on the Mac, after the X-mvc-7
files are copied from ceai to --xr and before analyze_xmvc7.py runs. dnsmos_t1.run_batch is imported unchanged, with the
frozen dnsmos.py, its models and the level of -26 LUFS, all checked by sha256: it copies the WAVs of one system and set
from ceai read-only, writes <xr>/dnsmos/<set>_30_<system>.jsonl and deletes the copies. No metric value is printed. A
batch whose output already has one row per pair is skipped, so a stopped script is started again.

The copy from ceai, from the repository root, once $X/done exists (no WAV is copied here):

    D=/datastore/ceai/crt/mimi_vc/data_storage/mvc/xmvc7
    ssh ceai@hpc.uit.edu.vn "cd $D && cut -c67- xmvc7.sha256 && echo xmvc7.sha256 && echo done" > xmvc7_files.txt
    rsync -a --files-from=xmvc7_files.txt ceai@hpc.uit.edu.vn:$D/ paper/mimi_vc/results/xmvc7/
    .venv-stats/bin/python mvc/analysis/dnsmos_xmvc7.py --xr paper/mimi_vc/results/xmvc7 \
        --models paper/mimi_vc/models/dnsmos
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(os.path.dirname(HERE), 'jobs')):
    if p not in sys.path:
        sys.path.insert(0, p)
import dnsmos_t1 as dt  # noqa: E402
import dnsmos_xmvc1 as dx1  # noqa: E402
import xmvc7_tokens as x7  # noqa: E402

N_PAIRS = {'vctk2k': 2000, 'ltc2k': 1800}


def listed(xr):
    """{relative path: sha256} of the job's list."""
    return {x[66:].rstrip('\n'): x[:64] for x in open(os.path.join(xr, 'xmvc7.sha256'))}


def batches(xr):
    """[(set, system, rows)] with rows [{pair_id, system, wav}] holding the ceai path; one row per pair."""
    done = os.path.join(xr, 'done')
    if not os.path.exists(done) or not open(done).read().strip().endswith(f'selection sha256 {dx1.RECORD_SHA256}'):
        raise SystemExit(f'ERROR: {done} missing or not written under the selection record: X-mvc-7 is not done')
    out = []
    for s in dt.SETS:
        path = os.path.join(xr, 'metrics', f'{s}_30.jsonl')
        if not os.path.exists(path) or listed(xr).get(f'metrics/{s}_30.jsonl') != dt.sha256(path):
            raise SystemExit(f'ERROR: {path} is not the file {xr}/xmvc7.sha256 lists: copy it again from ceai')
        rows = {n: [] for n in x7.NEW}
        for r in map(json.loads, open(path)):
            if r['system'] not in rows or 'error' in r:
                raise SystemExit(f'ERROR: {path}: a row of {r["system"]}' + (' with an error' if 'error' in r else ''))
            rows[r['system']].append({'pair_id': r['pair_id'], 'system': r['system'], 'wav': dt.remote_path(r['wav'])})
        for n, rs in rows.items():
            if len(rs) != N_PAIRS[s] or len({r['pair_id'] for r in rs}) != N_PAIRS[s]:
                raise SystemExit(f'ERROR: {path}: {len(rs)} rows of {n}, not one on each of {N_PAIRS[s]} pairs')
        out += [(s, n, rs) for n, rs in rows.items()]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--xr', required=True, help='the X-mvc-7 results on the Mac (layout as $MVC/xmvc7 on ceai)')
    ap.add_argument('--models', required=True, help='the durable DNSMOS folder (paper/mimi_vc/models/dnsmos)')
    ap.add_argument('--remote', default=dt.REMOTE)
    ap.add_argument('--python', default=dt.PYTHON, help='command that runs mvc/dnsmos.py with its dependencies')
    ap.add_argument('--threads', type=int, default=4)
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
    a.mr = a.xr                                   # run_batch writes <mr>/dnsmos/<set>_30_<system>.jsonl and <mr>/wav/
    os.makedirs(os.path.join(a.xr, 'dnsmos', 'input'), exist_ok=True)
    os.makedirs(os.path.join(a.xr, 'wav'), exist_ok=True)
    print(f'{len(work)} batches, {sum(len(r) for _, _, r in work)} rows', flush=True)
    for b in work:
        print(dt.run_batch(*b, a), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
