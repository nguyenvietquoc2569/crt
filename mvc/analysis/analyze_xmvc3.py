#!/usr/bin/env python3
"""
Exploratory addition X-mvc-3 (DEVIATIONS_mvc_v1.md, "X-mvc-3"; mvc/ANALYSIS_PLAN_mvc_v1.md §9), run on the Mac after the
files listed in $MVC/xmvc3/files.sha256 are copied from ceai. CPU only. Descriptive: estimates with 95 % CIs only, no
hypothesis test, no multiplicity correction and no decision, and it never replaces or relabels a result of T1, X-mvc-2
or the selection on Dev.

The systems differ in output level, and T1 scored every clip at its own level (§3.1). xmvc3_loudness.py scored the same
clips again as they are (own) and at -26 LUFS (n26) with UTMOS and WavLM-SV. Reported here per comparison, over the same
pairs: the difference at the clips' own level, the difference at -26 LUFS, and the change between the two (the paired
difference of n26 - own), each with the crossed bootstrap of stats.compare (B = 10,000, seed 20260928; VCTK-2k
independent, LTC-2k and Dev linked):
  - mvc_v1 - each baseline and CRT-AL: UTMOS and SIM on both sets, all pairs; the X-mvc-2 variants - mvc_v1 likewise;
  - SIM_src: mvc_v1 - knnvc per stratum of both sets (the pairs of family L, §3.4), and NL per stratum of VCTK-2k for
    mvc_v1, CRT-AL and knnvc (the pairs of §3.3; the natural recording is scaled too);
  - Dev: the paired comparisons of two runs behind the paper's statements on temperature, relax, source-negative
    guidance and the size of the network (DEV).

Inputs (a missing or changed one is a refusal before any output):
  --x3     inputs.json, scores/*.jsonl, files.sha256 and done, as the job wrote them. Every metric file the job read must
           be the copy on this Mac (--mr, --v1, --xr, --dev): the same sha256, or the same once the path prefix that
           move_paths.py rewrote on ceai (xmvc3_loudness.MOVED; benchmark/DEVIATIONS_v1.md item 4) is changed here too.
  --t1     TEST_RESULTS_mvc_v1.json: every own-level difference, NL and L of mvc_v1 must repeat the published estimate
           within TOL.
Writes --out (.md) and <out stem>.json with the sha256 of every input; refuses to overwrite either.

    /Users/harry/duplex/.venv-stats/bin/python mvc/analysis/analyze_xmvc3.py
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (HERE, os.path.join(ROOT, 'mvc', 'jobs')):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze_xmvc1 as ax1  # noqa: E402  (puts benchmark/ on sys.path)
import analyze_mvc as am  # noqa: E402
import analyze_tests as at  # noqa: E402
import stats  # noqa: E402
import xmvc3_loudness as xl  # noqa: E402

MVC, SETS, CRT = am.MVC, am.SETS, 'cand_pm18_rq'
COMPARATORS = (CRT, 'knnvc', 'freevc', 'seedvc', 'facodec')
QUANTITIES = (('utmos', 'UTMOS'), ('sim', 'SIM'))
LEVELS = (('lufs', 'loudness (LUFS)'), ('utmos_own', 'UTMOS, own level'), ('utmos_n26', 'UTMOS, −26 LUFS'),
          ('sim_own', 'SIM, own level'), ('sim_n26', 'SIM, −26 LUFS'))
DEV = (('temp', 'p8/T0_w0.7', 'p6sweep/V_base', 's100', 'temperature 0 against 1 (pilot network, CFG 0.7, no relax)'),
       ('relax', 'e1/T0_w0_rx15', 'e1/T0_w0', 's100', 'relax against none (pilot network, temperature 0, CFG 0)'),
       ('sng_cfg0', 'r2_3/r2_full_cfg0_w1', 'r2_3/r2_full_cfg0_w0', 'full', 'SNG 1 against 0 (R1 200k, CFG 0)'),
       ('sng_cfg1', 'r2_1/r2_1_c1_w1', 'r2_1/r2_1_c1_w0', 's100', 'SNG 1 against 0 (R1 200k, CFG 1)'),
       ('network', 'e2/r1k60_T0_w0', 'e1/T0_w0_rx15', 's100', 'main network at 60k steps against the pilot network'),
       ('network100', 'e3/r1k100_ns0', 'e1/T0_w0_rx15', 's100', 'main network at 100k steps against the pilot network'))
TOL = xl.TOL
NOTES = ['**Exploratory (§9).** X-mvc-3 was decided on 16 Dec 2026, after the T1 results of mvc_v1 were known '
         '(DEVIATIONS_mvc_v1.md, "X-mvc-3"). It is in no hypothesis family of §5.',
         '**Descriptive only.** Estimates with 95 % CIs; nothing here is a test or a decision.',
         '**It never replaces or relabels a result of T1, X-mvc-2 or the selection on Dev.** Those were scored at the '
         'clips\' own level, as §3.1 fixes, and stand as reported.',
         'No speech was converted again. *Own*: the score of the clip as it is, computed again in the same run. *−26 '
         'LUFS*: the score of the clip scaled by one constant gain to −26 LUFS integrated loudness, as for DNSMOS '
         '(§3.7). *Change*: the second difference minus the first, paired per pair.',
         'The reference recordings behind SIM and SIM_src keep their own level. WER and ECAPA were not scored again.']


# ── inputs ───────────────────────────────────────────────────

def read_rows(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def local(path, roots):
    """The Mac's copy of a metric file that the job read on ceai."""
    for remote, here in roots:
        if path.startswith(remote + '/'):
            return os.path.join(here, path[len(remote) + 1:])
    raise SystemExit(f'ERROR: {path} is under none of {[r for r, _ in roots]}')


def moved_sha256(path):
    """The sha256 of a file after the rewrite of the path prefix that move_paths.py made on ceai."""
    old, new = (x.encode() for x in xl.MOVED)
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for x in f:
            h.update(x.replace(old, new))
    return h.hexdigest()


def check_inputs(x3, roots):
    """files.sha256 lists exactly inputs.json and one score file per work() entry, each with its sha256, and every metric
    file in inputs.json has the sha256 of the Mac's copy, as it is or with the path prefix moved. Returns the inputs for
    the report."""
    names = [n for n, _, _ in xl.work(*[r for r, _ in roots])]
    want = {'inputs.json', *(f'scores/{n}.jsonl' for n in names)}
    for f in ('done', 'files.sha256', *sorted(want)):
        if not os.path.exists(os.path.join(x3, f)):
            raise SystemExit(f'ERROR: {os.path.join(x3, f)} missing: copy it from ceai')
    listed = {}
    for line in open(os.path.join(x3, 'files.sha256')):
        m = re.fullmatch(r'([0-9a-f]{64})  ([^/\s]\S*)\n', line)
        if not m:
            raise SystemExit(f'ERROR: files.sha256: {line!r} is not a sha256sum line with a relative path')
        listed[m[2]] = m[1]
    if set(listed) != want:
        raise SystemExit(f'ERROR: files.sha256 lists {sorted(set(listed) ^ want)} differently from work()')
    out = []
    for f, h in listed.items():
        if at.sha256(os.path.join(x3, f)) != h:
            raise SystemExit(f'ERROR: {f} is not the file files.sha256 lists: copy it again from ceai')
        out.append({'path': os.path.abspath(os.path.join(x3, f)), 'sha256': h})
    read = json.load(open(os.path.join(x3, 'inputs.json')))
    files = {f'{p}{x}.jsonl' for _, p, _ in xl.work(*[r for r, _ in roots]) for x in ('', '_src')}
    if set(read) != files:
        raise SystemExit(f'ERROR: inputs.json names {sorted(set(read) ^ files)} differently from work()')
    for p, h in read.items():
        here = local(p, roots)
        got = at.sha256(here) if os.path.exists(here) else None
        if got is None or (got != h and moved_sha256(here) != h):
            raise SystemExit(f'ERROR: {here} is not the file the job read ({p}, sha256 {h})')
        out.append({'path': os.path.abspath(here), 'sha256': got, **({} if got == h else {'sha256_on_ceai': h})})
    return out


def load(x3, name, systems):
    """{system: {pair_id: row}} of one score file, each row with the change n26 - own of its scores."""
    R = {s: {} for s in systems}
    for r in read_rows(os.path.join(x3, 'scores', f'{name}.jsonl')):
        if r['system'] not in R or r['pair_id'] in R[r['system']]:
            raise SystemExit(f'ERROR: scores/{name}.jsonl: row {r["pair_id"]} {r["system"]} twice or not expected')
        for k in ('utmos', 'sim', 'sim_src'):
            if f'{k}_own' in r:
                r[f'{k}_change'] = r[f'{k}_n26'] - r[f'{k}_own']
        R[r['system']][r['pair_id']] = r
    return R


# ── analysis ─────────────────────────────────────────────────

def contrast(A, B, pids, spk, mode, q):
    """The paired difference A - B of quantity q at the clips' own level and at -26 LUFS, and its change."""
    out = {}
    for k in ('own', 'n26', 'change'):
        d = stats.compare(A, B, pids, spk, f'{q}_{k}', mode=mode)
        if d['fail_a'] or d['fail_b'] or d['undefined'] or d['n'] != len(pids):
            raise SystemExit(f'ERROR: {q}_{k}: {d["fail_a"]}/{d["fail_b"]} rows missing, {d["undefined"]} undefined of '
                             f'{len(pids)}')
        out[k] = ax1.ci_only(d)
    return out


def analyse_set(s, ts, R):
    pids = ts.subset('all')
    res = {'levels': {}, 'differences': [], 'src': []}
    for n, rs in R.items():
        if n == 'target_copy':
            continue                                                  # natural recordings of the pairs with P, for NL
        res['levels'][n] = {k: ax1.ci_only(stats.level(rs, pids, ts.spk, k, mode=ts.mode)) for k, _ in LEVELS}
    for a, b in [(MVC, c) for c in COMPARATORS] + [(v, MVC) for v in xl.VARIANTS]:
        for q, _ in QUANTITIES:
            res['differences'].append(dict(contrast(R[a], R[b], pids, ts.spk, ts.mode, q), id=f'X3-{s}-{a}-{b}-{q}',
                                           set=s, quantity=q, sys_a=a, sys_b=b))
    for g in stats.STRATA:
        sub = [p['pair_id'] for p in stats.endpoint_pairs(ts.pairs, 'gate_' + g, ts.src_e if s == 'vctk2k' else None)[0]]
        res['src'].append(dict(contrast(R[MVC], R['knnvc'], sub, ts.spk, ts.mode, 'sim_src'), id=f'X3-L-{s}-{g}',
                               set=s, stratum=g, sys_a=MVC, sys_b='knnvc'))
    if s == 'vctk2k':
        for n in (MVC, CRT, 'knnvc'):
            for g in stats.STRATA:
                sub, _ = am.nl_pairs(ts, g)
                res['src'].append(dict(contrast(R[n], R['target_copy'], sub, ts.spk, ts.mode, 'sim_src'),
                                       id=f'X3-NL-{n}-{g}', set=s, stratum=g, sys_a=n, sys_b='target_copy'))
    return res


def analyse_dev(x3, pairs, s100):
    info = {p['pair_id']: p for p in pairs}
    spk = {k: (p['source_speaker'], p['target_speaker']) for k, p in info.items()}
    out = []
    for cid, a, b, which, what in DEV:
        A, B = (load(x3, 'dev_' + r.replace('/', '__'), (r.split('/')[1],))[r.split('/')[1]] for r in (a, b))
        ids = [k for k in info if which == 'full' or k in s100]
        q = {k: contrast(A, B, ids, spk, stats.LINKED, k) for k in ('utmos', 'sim')}
        for g in stats.STRATA:
            q[f'sim_src_{g}'] = contrast(A, B, [k for k in ids if stats.stratum(info[k]['genders']) == g], spk,
                                         stats.LINKED, 'sim_src')
        lufs = {side: ax1.ci_only(stats.level(R, ids, spk, 'lufs', mode=stats.LINKED)) for side, R in (('a', A), ('b', B))}
        out.append({'id': cid, 'a': a, 'b': b, 'set': 'dev' if which == 'full' else 'dev_s100', 'what': what,
                    'n_pairs': len(ids), 'lufs': lufs, 'quantities': q})
    return out


def check_published(t1, sets):
    """Every own-level estimate of mvc_v1 against TEST_RESULTS_mvc_v1.json. Returns the largest |difference|."""
    pub = {(h['set'], h['sys_b'], h['metric']): h['est'] for fam in ('H1', 'S')
           for h in t1['families'][fam]['hypotheses']}
    worst = 0.0
    for s, r in sets.items():
        own = {(s, h['sys_b'], {'sim': 'sim_wavlm'}.get(h['quantity'], h['quantity'])): h['own']['est']
               for h in r['differences'] if h['sys_a'] == MVC}
        got = [(k, v, pub[k]) for k, v in own.items()]
        L = {(x['set'], x['stratum']): x['est'] for x in t1['l']['strata'].values()}
        for h in r['src']:
            if h['sys_b'] == 'knnvc':
                got.append((h['id'], h['own']['est'], L[(s, h['stratum'])]))
            elif h['sys_a'] == MVC:
                got.append((h['id'], h['own']['est'], t1['nl']['strata'][h['stratum']]['est']))
        for k, v, w in got:
            worst = max(worst, abs(v - w))
            if not abs(v - w) <= TOL:
                raise SystemExit(f'ERROR: {k}: the own-level estimate {v:.5f} is not the published {w:.5f}')
    return worst


# ── report ───────────────────────────────────────────────────

civ = am.civ


def line(h, label):
    return (f'| {label} | {civ(h["own"])} | {civ(h["n26"])} | {civ(h["change"])} | {h["own"]["n"]} |')


def render(res):
    fr = res['frozen']
    head = '| {} | own level [95 % CI] | −26 LUFS [95 % CI] | change [95 % CI] | n pairs |\n|---|---|---|---|---|'
    L = ['# Exploratory addition X-mvc-3: UTMOS and speaker similarity with every clip at the same loudness', '',
         f'Written {res["written"]} by `mvc/analysis/analyze_xmvc3.py` (sha256 {res["script_sha256"]}; scores by '
         f'`mvc/jobs/xmvc3_loudness.py`, sha256 {res["scorer_sha256"]}; analyze_mvc.py {res["analyze_mvc_sha256"]}; '
         f'stats.py {fr["stats"]}; analyze_tests.py {fr["analyze_tests"]}; analyze_exploratory.py '
         f'{fr["analyze_exploratory"]}). Crossed bootstrap B = {stats.B}, seed {stats.SEED}: VCTK-2k independent, LTC-2k '
         f'and Dev linked.', '']
    L += [f'- {x}' for x in NOTES]
    L += [f'- The own-level differences, NL and L of mvc_v1 repeat TEST_RESULTS_mvc_v1.json; largest |difference| '
          f'{res["max_diff_to_t1"]:.2g}.', '']
    for s in SETS:
        r = res['sets'][s]
        L += [f'## {s}, 30 s', '', '### Levels (95 % CIs)', '',
              '| System | ' + ' | '.join(x for _, x in LEVELS) + ' |', '|---|' + '---|' * len(LEVELS)]
        L += [f'| {n} | ' + ' | '.join(civ(v[k], 1 if k == 'lufs' else 3) for k, _ in LEVELS) + ' |'
              for n, v in r['levels'].items()]
        for q, lab in QUANTITIES:
            L += ['', f'### {lab}: paired differences', '', head.format('Comparison')]
            L += [line(h, f'{h["sys_a"]} − {h["sys_b"]}') for h in r['differences'] if h['quantity'] == q]
        L += ['', '### SIM_src: paired differences per stratum', '', head.format('Comparison')]
        L += [line(h, f'{h["sys_a"]} − {h["sys_b"]}, {h["stratum"]}' + (' (NL)' if h['sys_b'] == 'target_copy' else ''))
              for h in r['src']] + ['']
    L += ['## Development runs', '']
    for d in res['dev']:
        L += [f'### {d["id"]}: {d["what"]}; {d["set"]}', '',
              f'`{d["a"]}` − `{d["b"]}`; loudness {civ(d["lufs"]["a"], 1)} and {civ(d["lufs"]["b"], 1)} LUFS.', '',
              head.format('Quantity')]
        L += [line(h, {'utmos': 'UTMOS', 'sim': 'SIM'}.get(k, k.replace('sim_src_', 'SIM_src, ')))
              for k, h in d['quantities'].items()] + ['']
    L += ['## Inputs', '', f'- job: `{res["done"]}`']
    return '\n'.join(L + [f'- `{x["path"]}` sha256 {x["sha256"]}' + (
        f'; on ceai {x["sha256_on_ceai"]}, only the path prefix differs' if 'sha256_on_ceai' in x else '')
        for x in res['inputs']]) + '\n'


# ── main ─────────────────────────────────────────────────────

def main(argv=None):
    P = os.path.join(ROOT, 'paper')
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--x3', default=os.path.join(P, 'mimi_vc', 'results', 'xmvc3'))
    ap.add_argument('--mr', default=os.path.join(P, 'mimi_vc', 'results'))
    ap.add_argument('--v1', default=os.path.join(P, 'journal_extension', 'results', 'v1'))
    ap.add_argument('--xr', default=os.path.join(P, 'mimi_vc', 'results', 'xmvc2'))
    ap.add_argument('--dev', default=os.path.join(P, 'mimi_vc', 'results', 'dev_eval'))
    ap.add_argument('--dev_pairs', default=os.path.join(P, 'mimi_vc', 'results', 'r1_meta', 'pairs', 'dev.jsonl'))
    ap.add_argument('--s100', default=os.path.join(ROOT, 'mvc', 'pairs', 'dev_s100.txt'))
    ap.add_argument('--t1', default=os.path.join(ROOT, 'mvc', 'TEST_RESULTS_mvc_v1.json'))
    ap.add_argument('--remote', default='/datastore/ceai/crt/mimi_vc')
    ap.add_argument('--out', default=os.path.join(ROOT, 'mvc', 'EXPLORATORY_XMVC3_v1.md'))
    a = ap.parse_args(argv)
    frozen, am_sha = ax1.check_code()
    for path in (a.out, os.path.splitext(a.out)[0] + '.json'):
        if os.path.exists(path):
            raise SystemExit(f'ERROR: {path} exists: an earlier output is never overwritten; give a new --out')
    D = a.remote + '/data_storage/mvc'
    roots = ((a.remote + '/benchmark/journal', os.path.dirname(os.path.abspath(a.v1))), (D + '/test', a.mr),
             (D + '/xmvc2', a.xr), (D + '/eval', a.dev))
    inputs = check_inputs(a.x3, roots)
    other = [os.path.join(a.v1, 'pairs', f'{s}.jsonl') for s in SETS] + [
        os.path.join(a.v1, 'pairs', 'vctk2k_source_E.json'), a.dev_pairs, a.s100, a.t1]
    inputs += [{'path': os.path.abspath(p), 'sha256': at.sha256(p)} for p in other]
    src_e = {k for k, v in json.load(open(other[2])).items() if (v or {}).get('paths')}
    systems = {n: s for n, _, s in xl.work(*[r for r, _ in roots])}
    sets = {}
    for s in SETS:
        R = {}
        for n in ('mvc', 'journal', 'baselines', 'xmvc2'):
            R.update(load(a.x3, f'{s}_{n}', systems[f'{s}_{n}']))
        ts = am.make_set(s, at.read_pairs(os.path.join(a.v1, 'pairs', f'{s}.jsonl')), {30: R}, src_e, keep=None)
        sets[s] = analyse_set(s, ts, R)
    worst = check_published(json.load(open(a.t1)), sets)
    dev = analyse_dev(a.x3, at.read_pairs(a.dev_pairs), {x.strip() for x in open(a.s100) if x.strip()})
    res = dict(written=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), notes=NOTES, sets=sets, dev=dev,
               max_diff_to_t1=worst, done=open(os.path.join(a.x3, 'done')).read().strip(),
               script_sha256=at.sha256(os.path.abspath(__file__)), scorer_sha256=at.sha256(xl.__file__),
               analyze_mvc_sha256=am_sha, frozen=frozen, inputs=inputs)
    md = render(res)
    with open(a.out, 'w') as fo:
        fo.write(md)
    with open(os.path.splitext(a.out)[0] + '.json', 'w') as fo:
        json.dump(res, fo, indent=1, default=float)
    print(md)
    return 0


if __name__ == '__main__':
    sys.exit(main())
