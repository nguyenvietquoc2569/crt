#!/usr/bin/env python3
"""
X-mvc-3 (DEVIATIONS_mvc_v1.md, "X-mvc-3"; mvc/ANALYSIS_PLAN_mvc_v1.md §9), exploratory and descriptive: UTMOS and the
WavLM-SV similarities of speech that was converted and scored before, with every clip at the same loudness. Runs on ceai
(job_xmvc3.slurm); mvc/analysis/analyze_xmvc3.py analyses the result on the Mac. It converts nothing and writes only
under --out.

§3.1 scores every clip at its own level, and neither model normalises its input. For every row of work() this script
loads the clip with metrics.load_wav, as T1 did, and scores it twice with metrics.UTMOS and metrics.WavLMSV:
  - as it is (*_own). These values must repeat the ones in the metric file: |Δ| <= TOL on every row, else it stops;
  - scaled by one constant gain to LUFS integrated loudness (*_n26), with dnsmos.normalize_lufs, as DNSMOS is (§3.7).
Similarities are cosines to the centroids stored with the rows: that of the target references (sim) and, from the @src
rows, that of the source speaker (sim_src, where the pair has one). The references keep their own level.

Output: <out>/scores/<name>.jsonl, one row per clip: pair_id, set, budget, system, lufs (loudness of the clip as it is)
and utmos, sim, sim_src, each with _own and _n26; <out>/inputs.json: path and sha256 of every metric file read. A
finished file is not scored again. It prints counts and the largest |Δ| of the check, never a score.

  python xmvc3_loudness.py --journal $J --test $T --xmvc2 $MVC/xmvc2 --dev $MVC/eval --wavlm $WAVLM --out $MVC/xmvc3
"""
import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

LUFS = -26.0                                                                                        # §3.7
TOL = 1e-3
METRICS_SHA256 = 'b5f001e69d2ba6df4b3d0df5242316ce795d00f40952268f30fada6b1a7664eb'   # FREEZE, ceai copy of metrics.py
DNSMOS_SHA256 = '330b1d35ba6441f3aa3369d8dacd7c5e99eef9852134c37e10e5244a35b66a16'    # FREEZE, mvc/dnsmos.py
MOVED = ('/datastore/nvquoc/crt/', '/datastore/ceai/crt/')          # the metric rows before 19 Oct name the old place
PART = {'vctk2k': 't1', 'ltc2k': 't2'}
MVC = 'mvc_v1'
BASELINES = ('knnvc', 'freevc', 'seedvc', 'facodec')
VARIANTS = ('mvc_v1_temp1', 'mvc_v1_norelax')
DEV_RUNS = ('p6sweep/V_base', 'p8/T0_w0.7', 'e1/T0_w0', 'e1/T0_w0_rx15', 'r2_3/r2_full_cfg0_w0',
            'r2_3/r2_full_cfg0_w1', 'r2_1/r2_1_c1_w0', 'r2_1/r2_1_c1_w1', 'e2/r1k60_T0_w0', 'e3/r1k100_ns0')


def work(journal, test, xmvc2, dev):
    """[(name, metric file without .jsonl, systems)]; the @src rows are in <file>_src.jsonl."""
    out = []
    for s, p in PART.items():
        natural = ('source_copy', 'target_copy') if s == 'vctk2k' else ('source_copy',)
        out += [(f'{s}_mvc', f'{test}/m/{p}/metrics/{s}_30', (MVC,)),
                (f'{s}_journal', f'{journal}/v1/m/{p}/metrics/{s}_30', ('cand_pm18_rq', *natural)),
                (f'{s}_baselines', f'{journal}/v1/m/t4/metrics/{s}_30', BASELINES),
                (f'{s}_xmvc2', f'{xmvc2}/m/{p}/metrics/{s}_30', VARIANTS)]
    return out + [('dev_' + r.replace('/', '__'), f'{dev}/{r}/metrics/dev_30', (r.split('/')[1],)) for r in DEV_RUNS]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(path, systems):
    """The rows of `systems`, in file order; stops on a failed row or on a (pair_id, system) found twice."""
    rows, seen = [], set()
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r['system'] not in systems:
                continue
            k = (r['pair_id'], r['system'])
            if 'error' in r or k in seen:
                raise SystemExit(f'ERROR: {path}: {k} {"has an error" if "error" in r else "twice"}')
            seen.add(k)
            rows.append(r)
    missing = sorted(set(systems) - {s for _, s in seen})
    if missing:
        raise SystemExit(f'ERROR: {path}: no rows of {missing}')
    return rows


def loader(metrics, dnsmos):
    import pyloudnorm

    def load(path):
        x = metrics.load_wav(MOVED[1] + path[len(MOVED[0]):] if path.startswith(MOVED[0]) else path)
        lo = float(pyloudnorm.Meter(metrics.SR).integrated_loudness(x.astype('float64')))
        return x, dnsmos.normalize_lufs(x, LUFS), lo if math.isfinite(lo) else None
    return load


def score(rows, src, metrics, load, mos, sv, threads, chunk=64):
    """One output row per metric row; src: {(pair_id, system): @src row}. Yields (output row, largest |Δ| of its check)."""
    with ThreadPoolExecutor(threads) as ex:
        for i in range(0, len(rows), chunk):
            part = rows[i:i + chunk]
            for r, (x, y, lo) in zip(part, ex.map(load, [r['wav'] for r in part])):
                o = {k: r[k] for k in ('pair_id', 'set', 'budget', 'system')}
                s = src.get((r['pair_id'], r['system']))
                own, n26 = sv.embed(x), sv.embed(y)
                o.update(lufs=lo, utmos_own=mos.score(x), utmos_n26=mos.score(y))
                stored = {'utmos_own': r['utmos']}
                for k, q in (('sim', r), ('sim_src', s)):
                    if q is not None:
                        c = metrics.emb(q, 'ref_emb_wavlm')
                        o[f'{k}_own'], o[f'{k}_n26'] = metrics.cosine(own, c), metrics.cosine(n26, c)
                        stored[f'{k}_own'] = q['sim_wavlm']
                d = [abs(o[k] - v) for k, v in stored.items()]
                if not all(x <= TOL for x in d):                                                 # also when one is NaN
                    raise SystemExit(f'ERROR: {r["pair_id"]} {r["system"]}: a score at the clip\'s own level is not within '
                                     f'{TOL} of the stored one: not the audio or not the models of T1')
                yield o, max(d)


def module(path, name, want):
    import importlib.util
    if sha256(path) != want:
        raise SystemExit(f'ERROR: {path} differs from its frozen sha256 {want}')
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('journal', 'test', 'xmvc2', 'dev', 'wavlm', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    metrics = module(os.path.join(a.journal, 'metrics.py'), 'metrics', METRICS_SHA256)
    dnsmos = module(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dnsmos.py'), 'dnsmos', DNSMOS_SHA256)
    jobs = work(a.journal, a.test, a.xmvc2, a.dev)
    files = [f'{p}{x}.jsonl' for _, p, _ in jobs for x in ('', '_src')]
    missing = [p for p in files if not os.path.exists(p)]
    if missing:
        raise SystemExit(f'ERROR: {missing} missing: nothing scored')
    os.makedirs(os.path.join(a.out, 'scores'), exist_ok=True)
    with open(os.path.join(a.out, 'inputs.json'), 'w') as f:
        json.dump({p: sha256(p) for p in files}, f, indent=1)
    load, mos, sv = loader(metrics, dnsmos), metrics.UTMOS(a.device), metrics.WavLMSV(a.wavlm, a.device)
    for name, p, systems in jobs:
        out = os.path.join(a.out, 'scores', f'{name}.jsonl')
        if os.path.exists(out):
            print(f'{name}: already scored, skipped', flush=True)
            continue
        rows = read(f'{p}.jsonl', systems)
        src = {(r['pair_id'], r['system'][:-len('@src')]): r for r in read(f'{p}_src.jsonl', [s + '@src' for s in systems])}
        n = n_diff = n_silent = 0
        worst = 0.0
        with open(out + '.part', 'w') as f:
            for o, d in score(rows, src, metrics, load, mos, sv, a.threads):
                f.write(json.dumps(o) + '\n')
                n, n_diff, n_silent, worst = n + 1, n_diff + (d > 0), n_silent + (o['lufs'] is None), max(worst, d)
        os.replace(out + '.part', out)
        print(f'{name}: {n} clips of {len(systems)} systems, {len(src)} with a source centroid; own-level scores not '
              f'identical to the stored ones on {n_diff} rows, largest |Δ| {worst:.2g}; silent {n_silent}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
