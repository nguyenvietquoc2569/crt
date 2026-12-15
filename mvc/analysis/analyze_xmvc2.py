#!/usr/bin/env python3
"""
Exploratory addition X-mvc-2 (DEVIATIONS_mvc_v1.md, "X-mvc-2"; mvc/ANALYSIS_PLAN_mvc_v1.md §9 on later test-set runs),
run on the Mac after the X-mvc-2 tree is copied from ceai and DNSMOS has scored it (dnsmos_xmvc2.py). CPU only.
Descriptive: estimates with 95 % CIs only, no hypothesis test, no multiplicity correction and no decision, and it never
replaces or relabels a mvc_v1 result.

The variants (mvc/jobs/xmvc2_check.py VARIANTS) are mvc_v1 with one inference setting changed, at 30 s on VCTK-2k and
LTC-2k: mvc_v1_temp1 (starting noise of the target frames at temperature 1 instead of 0) and mvc_v1_norelax (no Mimi
relax steps). For each set: the levels of both variants and of mvc_v1, the paired differences variant − mvc_v1 over the
pairs where neither failed, and the acoustic guards; on VCTK-2k also the natural-level leakage NL per stratum (§3.3) and
its difference. These are the quantities of analyze_xmvc1.py, whose functions are imported, and every number comes from
analyze_tests.py, stats.py and analyze_mvc.py, checked by sha256 (crossed bootstrap B = 10,000, seed 20260928; VCTK-2k
independent, LTC-2k linked).

Inputs (all required; a missing one is a refusal before any output):
  --xr          the X-mvc-2 results, laid out as $MVC/xmvc2 on ceai: cfg/<variant>.json, snapshot.sha256, <set>.done,
                <set>.sha256 (the job's list: every file listed must be here with that sha256, and every X-mvc-2 file
                read here other than DNSMOS's must be listed), m/t1 (VCTK-2k) and m/t2 (LTC-2k) metrics,
                x2/ecapa/<set>_30{,_src}.jsonl, dnsmos/<set>_30_<variant>.jsonl, guard/<set>_30.jsonl, with rows of
                the two variants only.
  --mr, --v1, --t1, --record_cfg   as analyze_xmvc1.py: the T1 results, the journal results, TEST_RESULTS_mvc_v1.json
                (every --mr and --v1 file read here must be one of its inputs) and the record's mvc_v1.json.
Writes --out (.md) and <out stem>.json with the sha256 of every input; refuses to overwrite either.

    /Users/harry/duplex/.venv-stats/bin/python mvc/analysis/analyze_xmvc2.py
"""
import argparse
import datetime
import json
import os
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
from xmvc2_check import VARIANTS, variant_cfg  # noqa: E402

SNAPSHOT_SHA256 = 'f82d70cc9a6a66e842afe52bcb76cf10840c2bb0df77d159a49b27d026f1920b'      # mvc_selection.env
MVC, SRC, SETS, PART = am.MVC, am.SRC, am.SETS, ax1.PART
XS = tuple(VARIANTS)
SYSTEMS = XS + (MVC,)
WHAT = {'mvc_v1_temp1': 'starting noise of the target frames at temperature 1 instead of 0',
        'mvc_v1_norelax': 'without the Mimi relax steps (0.15, twice)'}


def notes(changed):
    return ['**Exploratory (§9).** X-mvc-2 was decided on 15 Dec 2026, after the T1 results of mvc_v1 were known '
            '(DEVIATIONS_mvc_v1.md, "X-mvc-2"). It is in no hypothesis family of §5.',
            '**Descriptive only.** Estimates with 95 % CIs; nothing here is a test or a decision.',
            '**It never replaces or relabels a mvc_v1 result.** The mvc_v1 numbers below are computed from the T1 rows '
            'that TEST_RESULTS_mvc_v1.md analysed (same sha256), with the same functions and seed; the T1 results '
            'stand as reported there.',
            'Each variant is mvc_v1 with one inference setting changed; snapshot, code, per-pair seeds and every other '
            'setting are mvc_v1\'s: ' + '; '.join(
                f'**{n}**, {WHAT[n]} (`{k}` {a} → {b})' for n, (k, a, b) in changed.items()) + '.',
            'temp and relax were chosen on Dev with WavLM-SV and UTMOS, so ECAPA SIM and DNSMOS are the guard against '
            'tuning to these two predictors (§6.2).',
            '`mvc_r1_nosng` and the configurations R2 did not choose are not run on the test sets (§2.4, §9).',
            'Δ = variant − mvc_v1 per pair, over the endpoint\'s pairs where neither conversion failed; failed '
            'conversions are counted and, where the counts differ, shown at their worst case (§5.4).']


# ── cfg, done files, inputs ──────────────────────────────────

def check_cfg(xr, record_cfg):
    """Each variant's cfg is the record's mvc_v1.json with its one key changed, and snapshot.sha256 names mvc_v1's
    snapshot and R1's frozen stats.npz. Returns ({variant: (key, mvc_v1's value, its value)}, the inputs)."""
    got = at.sha256(record_cfg)
    if got != ax1.MVC_V1_CFG_SHA256:
        raise SystemExit(f'ERROR: {record_cfg} has sha256 {got}, not the record\'s mvc_v1.json {ax1.MVC_V1_CFG_SHA256}')
    v1 = json.load(open(record_cfg))
    paths = {n: os.path.join(xr, 'cfg', f'{n}.json') for n in XS}
    snap = os.path.join(xr, 'snapshot.sha256')
    for p in (*paths.values(), snap):
        if not os.path.exists(p):
            raise SystemExit(f'ERROR: {p} missing')
    for n, p in paths.items():
        if json.load(open(p)) != variant_cfg(v1, n):
            raise SystemExit(f'ERROR: {p} is not mvc_v1.json with {VARIANTS[n][0]} {VARIANTS[n][1]} and nothing else '
                             f'changed')
    want = (f'{SNAPSHOT_SHA256}  {v1["run_dir"]}/{v1["ckpt"]}\n{ax1.R1_STATS_SHA256}  {v1["run_dir"]}/stats.npz\n')
    if open(snap).read() != want:
        raise SystemExit(f'ERROR: {snap} does not name mvc_v1\'s snapshot and R1\'s stats.npz with their frozen sha256')
    return ({n: (k, v1[k], v) for n, (k, v) in VARIANTS.items()},
            [{'path': os.path.abspath(p), 'sha256': at.sha256(p)} for p in (*paths.values(), snap)])


def check_done(xr, mr, v1):
    """X-mvc-2's <set>.done under the record and the snapshot; T1 parts t1, t2 under the record; job M part t1 (NL's
    target_copy@src) under the journal selection."""
    done = {}
    for s in SETS:
        line = am.done_line(os.path.join(xr, f'{s}.done'), ax1.RECORD_SHA256, f'X-mvc-2 on {s}')
        if f'snapshot sha256 {SNAPSHOT_SHA256} ' not in line:
            raise SystemExit(f'ERROR: {xr}/{s}.done ({line!r}) does not name the snapshot sha256 {SNAPSHOT_SHA256}')
        done[f'X-mvc-2 {s}'] = line
    done.update({f'MimiFlow-VC T1 part {k}': v for k, v in
                 am.check_parts(os.path.join(mr, 'm'), ['t1', 't2'], ax1.RECORD_SHA256, 'MimiFlow-VC T1').items()})
    done['journal job M part t1'] = am.done_line(os.path.join(v1, 'm', 't1', 'm.done'), am.JOURNAL_SELECTION_SHA256,
                                                 'journal job M part t1')
    return done


def load(xr, mr, v1, pairs, src_e):
    """The four TestSets of each set (metrics, ECAPA, DNSMOS, guards) with the rows of the variants, mvc_v1 and, on
    VCTK-2k, target_copy; X-mvc-2 files hold the variants only and the T1 files T1's systems only. Returns the sets and
    the inputs of X-mvc-2 and of T1 / the journal."""
    out = {k: {} for k in ('m', 'ecapa', 'dnsmos', 'guard')}
    xin, tin = [], []
    for s in SETS:
        ps = pairs[s]

        def both(what, Rx, ins, Rm, inm, keep=SYSTEMS, extra=()):
            xin.extend(ins)
            tin.extend(inm)
            R = am.merge([(f'X-mvc-2 {what}', am.check_systems(Rx, XS, f'{s} X-mvc-2 {what}')),
                          (f'MimiFlow-VC T1 {what}', ax1.keep_systems(Rm, (MVC,))), *extra], whole=True)
            return am.make_set(s, ps, R, src_e, keep=keep)

        extra = ()
        if s == 'vctk2k':
            Rj, ins = at.load_set(os.path.join(v1, 'm'), s, [('t1', 30)], ps)
            tin.extend(ins)
            extra = (('journal job M', ax1.keep_systems(Rj, ('target_copy',))),)
        out['m'][s] = both('metrics', *at.load_set(os.path.join(xr, 'm'), s, [(PART[s], 30)], ps),
                           *at.load_set(os.path.join(mr, 'm'), s, [(PART[s], 30)], ps),
                           keep=SYSTEMS + ('target_copy',), extra=extra)
        out['ecapa'][s] = both('ECAPA', *am.load_ecapa([('X-mvc-2', os.path.join(xr, 'x2', 'ecapa'), XS)], s, ps),
                               *am.load_ecapa([('T1', os.path.join(mr, 'x2', 'ecapa'), am.MVC_SYSTEMS)], s, ps))
        Dm, inp = am.load_rows(os.path.join(mr, 'dnsmos', f'{s}_30_{MVC}.jsonl'), s, ps)
        out['dnsmos'][s] = both('DNSMOS', *am.load_glob(os.path.join(xr, 'dnsmos'), s, ps, 'DNSMOS'), {30: Dm}, [inp])
        Gm, inp = am.load_rows(os.path.join(mr, 'guard', f'{s}_30.jsonl'), s, ps)
        out['guard'][s] = both('guard', *am.load_glob(os.path.join(xr, 'guard'), s, ps, 'guard'), {30: Gm}, [inp])
    return out, xin, tin


def required(R):
    """One metric, ECAPA, DNSMOS and guard row per pair at 30 s for every system, @src rows as lab_rows.py and
    score_ecapa.py write them (analyze_mvc.src_problems), and target_copy@src without error on every VCTK-2k pair with P
    (NL). Returns the problems."""
    out = []
    for s in SETS:
        ts, es = R['m'][s], R['ecapa'][s]
        n, with_e = len(ts.pairs), set(am.src_pids(ts))
        for sy in SYSTEMS:
            for what in R:
                k = len(R[what][s].rows(sy))
                if k != n:
                    out.append(f'{s} {what} {sy}: {k} rows for {n} pairs')
            out += am.src_problems(f'{s} {sy}{SRC}', ts.rows(sy), ts.rows(sy + SRC), with_e)
            out += am.src_problems(f'{s} ECAPA {sy}{SRC}', es.rows(sy), es.rows(sy + SRC), with_e)
    v = R['m']['vctk2k']
    par, rows = set(v.subset('par')), v.rows('target_copy' + SRC)
    bad = sorted(k for k in par if stats.failed(rows.get(k)) or stats._value(rows[k], 'sim_wavlm') is None)
    if set(rows) != par or bad:
        out.append(f'vctk2k target_copy@src: rows on {len(set(rows) & par)} of the {len(par)} pairs with P, '
                   f'{len(set(rows) - par)} elsewhere, {len(bad)} failed or undefined')
    return out


# ── analysis ─────────────────────────────────────────────────

def differences(s, R, x):
    """x − mvc_v1, paired, as analyze_xmvc1.differences: capped WER, SIM and UTMOS through analyze_tests.hypothesis,
    ECAPA SIM and DNSMOS OVRL as analyze_mvc.ecapa_checks and dnsmos_checks."""
    es, ds = R['ecapa'][s], R['dnsmos'][s]
    res = {q: at.hypothesis(R['m'], f'X2-{s}-{x}-{q}', s, q, x, MVC, 'wer_capped') for q in ('wer', 'sim', 'utmos')}
    res['ecapa_sim'] = stats.compare(es.rows(x), es.rows(MVC), es.subset('all'), es.spk, am.ECAPA_KEY, mode=es.mode,
                                     worst='min')
    res['dnsmos_ovrl'] = stats.compare(ds.rows(x), ds.rows(MVC), ds.subset('all'), ds.spk, 'OVRL', mode=ds.mode,
                                       worst='min')
    label = dict(ax1.LEVELS)
    return [dict(ax1.ci_only(res[q]), id=f'X2-{s}-{x}-{q}', set=s, quantity=q, label=label[q], sys_a=x, sys_b=MVC)
            for q in ax1.DIFFS]


def nl(v):
    """§3.3 on VCTK-2k: NL per stratum of each system by analyze_mvc.nl_family, and per variant Δ NL as
    analyze_xmvc1.nl defines it, the paired SIM_src difference variant − mvc_v1 over the stratum's pairs with P."""
    fam = {x: am.nl_family(v, x=x, ids=(f'NL-{x}-same', f'NL-{x}-cross'), beside=False) for x in SYSTEMS}
    out = {}
    for g in stats.STRATA:
        pids, no_e = am.nl_pairs(v, g)
        lv = {x: fam[x]['strata'][g] for x in SYSTEMS}
        diff = {x: stats.compare(v.rows(x + SRC), v.rows(MVC + SRC), pids, v.spk, 'sim_wavlm', mode=v.mode,
                                 worst='max') for x in XS}
        out[g] = {'n_pairs_P': len(pids), 'n_no_source_E': no_e,
                  'levels': {x: dict(ax1.ci_only(r), target_copy_failures=r['fail_b']) for x, r in lv.items()},
                  'diff': {x: ax1.ci_only(d) for x, d in diff.items()}}
    return out


def analyse(R):
    return {'sets': {s: {'levels': ax1.levels(R['m'][s], R['ecapa'][s], R['dnsmos'][s], systems=SYSTEMS),
                         'differences': [h for x in XS for h in differences(s, R, x)],
                         'guards': ax1.guards(R['guard'][s], systems=SYSTEMS)} for s in SETS},
            'nl': nl(R['m']['vctk2k'])}


# ── report ───────────────────────────────────────────────────

f, ci, digits, civ = at.f, at.ci, at.digits, am.civ


def render(res):
    fr = res['frozen']
    L = ['# Exploratory addition X-mvc-2: mvc_v1 with one inference setting changed, on the test sets', '',
         f'Written {res["written"]} by `mvc/analysis/analyze_xmvc2.py` (sha256 {res["script_sha256"]}; '
         f'analyze_xmvc1.py {res["analyze_xmvc1_sha256"]}; analyze_mvc.py {res["analyze_mvc_sha256"]}; stats.py '
         f'{fr["stats"]}; analyze_tests.py {fr["analyze_tests"]}; analyze_exploratory.py {fr["analyze_exploratory"]}). '
         f'Crossed bootstrap B = {stats.B}, seed {stats.SEED}: VCTK-2k independent, LTC-2k linked.', '']
    L += [f'- {x}' for x in res['notes']] + ['']
    for s in SETS:
        r = res['sets'][s]
        L += [f'## {s}, 30 s', '', '### Levels (95 % CIs)', '',
              '| System | rows (failed) | ' + ' | '.join(lab for _, lab in ax1.LEVELS) + ' |',
              '|---|---|' + '---|' * len(ax1.LEVELS)]
        for n, row in r['levels'].items():
            L.append(f'| {n} | {row["n_rows"]} ({row["fail"]}) | '
                     + ' | '.join(ci(row.get(q), digits(q)) for q, _ in ax1.LEVELS) + ' |')
        L += ['', f'### Variant − {MVC}, paired (95 % CIs)', '',
              f'| Variant | Quantity | variant | {MVC} | Δ [95 % CI] | SE | n pairs (failed variant/{MVC}) | failed '
              f'conversions at their worst case: Δ [95 % CI] |', '|---|---|---|---|---|---|---|---|']
        for h in r['differences']:
            d, wc = digits(h['quantity']), h.get('worst_case')
            L.append(f'| {h["sys_a"]} | {h["label"]} | {f(h.get("a"), d)} | {f(h.get("b"), d)} | {civ(h, d)} | '
                     f'{f(h.get("se"), 4)} | {h.get("n", 0)} ({h.get("fail_a", 0)}/{h.get("fail_b", 0)}) | '
                     f'{civ(wc, d) if wc else "–"} |')
        L += ['', '### Acoustic guards (95 % CIs)', '',
              '| System | rows (failed) | ' + ' | '.join(am.GUARD_FIELDS) + ' |',
              '|---|---|' + '---|' * len(am.GUARD_FIELDS)]
        for n, row in r['guards'].items():
            L.append(f'| {n} | {row["n_rows"]} ({row["fail"]}) | '
                     + ' | '.join(ci(row.get(k), 3) for k in am.GUARD_FIELDS) + ' |')
        L.append('')
    L += ['## Natural-level leakage NL on VCTK-2k, 30 s (§3.3, computed by analyze_mvc.nl_family)', '',
          'NL_g = mean over the stratum\'s pairs with a parallel recording P of SIM_src(system) − '
          f'SIM_src(target_copy), paired per pair. Δ NL is the paired SIM_src difference variant − {MVC} over the same '
          f'pairs; target_copy\'s term cancels pair by pair, so it equals NL(variant) − NL({MVC}) when neither system '
          'failed on the stratum\'s pairs.', '',
          f'| Stratum | pairs with P (no source E) | System | NL [95 % CI] | Δ NL [95 % CI] | n (failed '
          f'variant/{MVC}) |',
          '|---|---|---|---|---|---|']
    for g, r in res['nl'].items():
        for x in SYSTEMS:
            d = r['diff'].get(x)
            delta = f'{civ(d)} | {d.get("n", 0)} ({d.get("fail_a", 0)}/{d.get("fail_b", 0)})' if d else '– | –'
            L.append(f'| {g} | {r["n_pairs_P"]} ({r["n_no_source_E"]}) | {x} | {civ(r["levels"][x])} | {delta} |')
    L += ['', '## Inputs', '']
    L += [f'- {n}: `{k}` {a} → {b}, every other key of mvc_v1.json unchanged'
          for n, (k, a, b) in res['changed'].items()]
    L += [f'- {k}: `{v}`' for k, v in res['done'].items()]
    for group, label in (('x_mvc_2', 'X-mvc-2'), ('t1', 'T1 and journal (inputs of TEST_RESULTS_mvc_v1)'),
                         ('other', 'selection record cfg and T1 results')):
        L += [f'- {label}: `{x["path"]}` sha256 {x["sha256"]}' + (f' ({x["rows"]} rows)' if 'rows' in x else '')
              for x in res['inputs'][group]]
    return '\n'.join(L) + '\n'


# ── main ─────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--xr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results', 'xmvc2'))
    ap.add_argument('--mr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results'))
    ap.add_argument('--v1', default=os.path.join(ROOT, 'paper', 'journal_extension', 'results', 'v1'))
    ap.add_argument('--t1', default=os.path.join(ROOT, 'mvc', 'TEST_RESULTS_mvc_v1.json'))
    ap.add_argument('--record_cfg', default=os.path.join(ROOT, 'mvc', 'MVC_SELECTION_RECORD_v1_cfg', 'mvc_v1.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'mvc', 'EXPLORATORY_XMVC2_v1.md'))
    a = ap.parse_args(argv)
    frozen, am_sha = ax1.check_code()
    for path in (a.out, os.path.splitext(a.out)[0] + '.json'):
        if os.path.exists(path):
            raise SystemExit(f'ERROR: {path} exists: an earlier output is never overwritten; give a new --out')
    for path in (a.t1, a.record_cfg):
        if not os.path.exists(path):
            raise SystemExit(f'ERROR: {path} missing')
    changed, cin = check_cfg(a.xr, a.record_cfg)
    other = [{'path': os.path.abspath(p), 'sha256': at.sha256(p)} for p in (a.record_cfg, a.t1)]
    done = check_done(a.xr, a.mr, a.v1)
    listed, lin = ax1.check_lists(a.xr)
    pp = {'vctk2k': os.path.join(a.v1, 'pairs', 'vctk2k.jsonl'), 'ltc2k': os.path.join(a.v1, 'pairs', 'ltc2k.jsonl'),
          'source_e': os.path.join(a.v1, 'pairs', 'vctk2k_source_E.json')}
    for path in pp.values():
        if not os.path.exists(path):
            raise SystemExit(f'ERROR: {path} missing')
    pairs = {s: at.read_pairs(pp[s]) for s in SETS}
    src_e = {k for k, v in json.load(open(pp['source_e'])).items() if (v or {}).get('paths')}
    R, xin, tin = load(a.xr, a.mr, a.v1, pairs, src_e)
    xin = cin + xin
    dn = os.path.join(os.path.abspath(a.xr), 'dnsmos') + os.sep    # DNSMOS rows are written on the Mac
    bad = [x['path'] for x in xin if not x['path'].startswith(dn) and listed.get(x['path']) != x['sha256']]
    if bad:
        raise SystemExit(f'ERROR: {bad} are not listed with their sha256 in {a.xr}/<set>.sha256: not the files the job '
                         f'wrote on ceai')
    xin += lin
    tin = [{'path': os.path.abspath(p), 'sha256': at.sha256(p)} for p in pp.values()] + tin
    ax1.check_t1_inputs(a.t1, tin)
    problems = required(R)
    if problems:
        raise SystemExit('ERROR: ' + '; '.join(problems))
    res = analyse(R)
    res.update(written=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
               script_sha256=at.sha256(os.path.abspath(__file__)), analyze_xmvc1_sha256=at.sha256(ax1.__file__),
               analyze_mvc_sha256=am_sha, frozen=frozen, notes=notes(changed), changed=changed, done=done,
               inputs={'x_mvc_2': xin, 't1': tin, 'other': other})
    md = render(res)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as fo:
        fo.write(md)
    with open(os.path.splitext(a.out)[0] + '.json', 'w') as fo:
        json.dump(res, fo, indent=1, default=float)
    print(md)
    return 0


if __name__ == '__main__':
    sys.exit(main())
