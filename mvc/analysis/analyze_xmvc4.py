#!/usr/bin/env python3
"""
Exploratory addition X-mvc-4 (DEVIATIONS_mvc_v1.md, "X-mvc-4"; mvc/ANALYSIS_PLAN_mvc_v1.md §9 on later test-set runs),
run on the Mac after the X-mvc-4 tree is copied from ceai and DNSMOS has scored it (dnsmos_xmvc4.py). CPU only.
Descriptive: estimates with 95 % CIs only, no hypothesis test, no multiplicity correction and no decision, and it never
replaces or relabels a mvc_v1 result.

mvc_r1s1 is a second network: R1's recipe trained once more with seed 1, at 200k steps, converting with mvc_v1's frozen
inference settings at 30 s on VCTK-2k and LTC-2k. Reported here:
  - per set, the levels and acoustic guards of both networks and the paired differences mvc_r1s1 - mvc_v1 over the pairs
    where neither failed; on VCTK-2k the natural-level leakage NL per stratum of both and its difference (§3.3);
  - the comparisons that T1 made for mvc_v1 at 30 s, for both networks: minus CRT-AL (the quantities of H1) and minus
    each baseline (those of S) in WER, SIM and UTMOS, SIM_src minus knnvc per stratum (those of L), ECAPA SIM and DNSMOS
    OVRL and P808 (§6). For each, on which side of zero the interval lies.
The numbers of mvc_v1 must repeat those of TEST_RESULTS_mvc_v1.json. Everything comes from analyze_tests.py, stats.py
and analyze_mvc.py, checked by sha256 (crossed bootstrap B = 10,000, seed 20260928; VCTK-2k independent, LTC-2k linked).
The bootstrap draws speakers: the intervals do not contain the variation from one training run to the next, and one
further run does not estimate it.

Inputs (all required; a missing one is a refusal before any output):
  --xr          the X-mvc-4 results, laid out as $MVC/xmvc4 on ceai: train.done, cfg/mvc_r1s1.json, snapshot.sha256,
                <set>.done, <set>.sha256 (the job's list: every file listed must be here with that sha256, and every
                X-mvc-4 file read here other than DNSMOS's must be listed), m/t1 (VCTK-2k) and m/t2 (LTC-2k) metrics,
                x2/ecapa/<set>_30{,_src}.jsonl, dnsmos/<set>_30_mvc_r1s1.jsonl, guard/<set>_30.jsonl, with rows of
                mvc_r1s1 only.
  --mr, --v1, --t1, --record_cfg   as analyze_xmvc1.py: the T1 results, the journal results, TEST_RESULTS_mvc_v1.json
                (every --mr and --v1 file read here must be one of its inputs) and the record's mvc_v1.json.
Writes --out (.md) and <out stem>.json with the sha256 of every input; refuses to overwrite either.

    /Users/harry/duplex/.venv-stats/bin/python mvc/analysis/analyze_xmvc4.py
"""
import argparse
import datetime
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import analyze_xmvc1 as ax1  # noqa: E402  (puts benchmark/ on sys.path)
import analyze_mvc as am  # noqa: E402
import analyze_tests as at  # noqa: E402
import stats  # noqa: E402

X, RUN = 'mvc_r1s1', 'r1s1'
MVC, CRT, SRC, SETS, PART = am.MVC, am.CRT, am.SRC, am.SETS, ax1.PART
NETS, OTHERS = (X, MVC), (CRT,) + am.BASELINES
L_IDS = {('vctk2k', 'same'): 'L1s', ('vctk2k', 'cross'): 'L1c', ('ltc2k', 'same'): 'L2s', ('ltc2k', 'cross'): 'L2c'}
TOL = 1e-9


def notes(info):
    return ['**Exploratory (§9).** X-mvc-4 was decided on 16 Dec 2026, after the T1 results of mvc_v1 were known '
            '(DEVIATIONS_mvc_v1.md, "X-mvc-4"). It is in no hypothesis family of §5.',
            '**Descriptive only.** Estimates with 95 % CIs; nothing here is a test or a decision.',
            '**It never replaces or relabels a mvc_v1 result.** The mvc_v1 numbers below are computed from the T1 rows '
            'that TEST_RESULTS_mvc_v1.md analysed (same sha256), with the same functions and seed, and repeat it; the '
            'T1 results stand as reported there.',
            f'**{X}** is a second network: R1\'s recipe trained once more with seed 1 instead of 0 and nothing else '
            f'changed, at step 200k as mvc_v1 (`{info["snapshot"]}`, sha256 {info["snapshot_sha256"]}). It converts '
            'with mvc_v1\'s frozen inference settings, which were chosen on Dev with the first network. No snapshot or '
            'setting was chosen for it, and it was not scored on Dev.',
            'The bootstrap draws speakers. The intervals do not contain the variation from one training run to the '
            'next, and one further run does not estimate it.',
            f'Δ = {X} − {MVC} (or network − other system) per pair, over the endpoint\'s pairs where neither '
            'conversion failed; failed conversions are counted and, where the counts differ, shown at their worst case '
            '(§5.4).']


# ── cfg, done files, inputs ──────────────────────────────────

def check_cfg(xr, record_cfg):
    """The cfg is the record's mvc_v1.json with only run_dir changed (to .../r1s1), snapshot.sha256 names that run's
    snapshot and stats.npz, and train.done the same snapshot. Returns (info, inputs)."""
    got = at.sha256(record_cfg)
    if got != ax1.MVC_V1_CFG_SHA256:
        raise SystemExit(f'ERROR: {record_cfg} has sha256 {got}, not the record\'s mvc_v1.json {ax1.MVC_V1_CFG_SHA256}')
    paths = [os.path.join(xr, f) for f in (f'cfg/{X}.json', 'snapshot.sha256', 'train.done')]
    for p in paths:
        if not os.path.exists(p):
            raise SystemExit(f'ERROR: {p} missing')
    v1, xc = json.load(open(record_cfg)), json.load(open(paths[0]))
    diff = sorted(k for k in set(v1) | set(xc) if v1.get(k, '?') != xc.get(k, '?'))
    if diff != ['run_dir'] or os.path.basename(str(xc['run_dir']).rstrip('/')) != RUN:
        raise SystemExit(f'ERROR: {paths[0]} differs from mvc_v1.json in {diff}; X-mvc-4 changes only run_dir (to '
                         f'.../{RUN})')
    snap, st = os.path.join(xc['run_dir'], xc['ckpt']), os.path.join(xc['run_dir'], 'stats.npz')
    m = re.fullmatch(r'([0-9a-f]{64})  (/\S+)\n([0-9a-f]{64})  (/\S+)\n', open(paths[1]).read())
    if not m or (m[2], m[4]) != (snap, st):
        raise SystemExit(f'ERROR: {paths[1]} is not the sha256sum lines of {snap} and {st}')
    line = open(paths[2]).read().strip()
    if not line.endswith(f' snapshot sha256 {m[1]}'):
        raise SystemExit(f'ERROR: {paths[2]} ({line!r}) does not name the snapshot sha256 {m[1]}')
    info = {'cfg': xc, 'changed': {'run_dir': [v1['run_dir'], xc['run_dir']]}, 'snapshot': snap,
            'snapshot_sha256': m[1], 'stats_npz': st, 'stats_npz_sha256': m[3], 'train_done': line}
    return info, [{'path': os.path.abspath(p), 'sha256': at.sha256(p)} for p in paths]


def check_done(xr, mr, v1, snap_sha):
    """X-mvc-4's <set>.done under the record and the snapshot; T1 parts t1, t2 under the record; job M parts t1, t2, t4
    and job X2 (the other systems) under the journal selection."""
    done = {}
    for s in SETS:
        line = am.done_line(os.path.join(xr, f'{s}.done'), ax1.RECORD_SHA256, f'X-mvc-4 on {s}')
        if f'snapshot sha256 {snap_sha} ' not in line:
            raise SystemExit(f'ERROR: {xr}/{s}.done ({line!r}) does not name the snapshot sha256 {snap_sha}')
        done[f'X-mvc-4 {s}'] = line
    done.update({f'MimiFlow-VC T1 part {k}': v for k, v in
                 am.check_parts(os.path.join(mr, 'm'), ['t1', 't2'], ax1.RECORD_SHA256, 'MimiFlow-VC T1').items()})
    done.update({f'journal job M part {k}': v for k, v in
                 am.check_parts(os.path.join(v1, 'm'), ['t1', 't2', 't4'], am.JOURNAL_SELECTION_SHA256,
                                'journal job M').items()})
    done['journal job X2'] = am.done_line(os.path.join(v1, 'x2', 'x2.done'), am.JOURNAL_SELECTION_SHA256, 'job X2')
    return done


def load(xr, mr, v1, pairs, src_e):
    """The four TestSets of each set (metrics, ECAPA, DNSMOS, guards) with the rows of both networks, of CRT-AL and the
    baselines (not the guards) and, on VCTK-2k, of target_copy. X-mvc-4 files hold mvc_r1s1 only. Returns the sets and
    the inputs of X-mvc-4 and of T1 / the journal."""
    R = {k: {} for k in ('m', 'ecapa', 'dnsmos', 'guard')}
    xin, tin = [], []

    def rows(d, f, s):
        got, inp = am.load_rows(os.path.join(d, f), s, pairs[s])
        return {30: got}, [inp]
    for s in SETS:
        ps, main = pairs[s], PART[s]

        def joined(what, new, *old, keep=NETS + OTHERS):
            """One TestSet from X-mvc-4's rows and, of every other source, the named systems."""
            Rx, ins = new
            xin.extend(ins)
            parts = [(f'X-mvc-4 {what}', am.check_systems(Rx, (X,), f'{s} X-mvc-4 {what}'))]
            for label, (Ro, ins), names in old:
                tin.extend(ins)
                parts.append((f'{label} {what}', ax1.keep_systems(Ro, names)))
            return am.make_set(s, ps, am.merge(parts, whole=True), src_e, keep=keep)
        natural = ('target_copy',) if s == 'vctk2k' else ()
        R['m'][s] = joined('metrics', at.load_set(os.path.join(xr, 'm'), s, [(main, 30)], ps),
                           ('T1', at.load_set(os.path.join(mr, 'm'), s, [(main, 30)], ps), (MVC,)),
                           ('journal', at.load_set(os.path.join(v1, 'm'), s, [(main, 30), ('t4', 30)], ps),
                            OTHERS + natural), keep=NETS + OTHERS + natural)
        R['ecapa'][s] = joined('ECAPA', am.load_ecapa([('X-mvc-4', os.path.join(xr, 'x2', 'ecapa'), (X,))], s, ps),
                               ('T1', am.load_ecapa([('T1', os.path.join(mr, 'x2', 'ecapa'), am.MVC_SYSTEMS)], s, ps),
                                (MVC,)),
                               ('journal', am.load_ecapa([('X2', os.path.join(v1, 'x2', 'ecapa'), None)], s, ps),
                                OTHERS))
        R['dnsmos'][s] = joined('DNSMOS', am.load_glob(os.path.join(xr, 'dnsmos'), s, ps, 'DNSMOS'),
                                *(('T1', rows(os.path.join(mr, 'dnsmos'), f'{s}_30_{n}.jsonl', s), (n,))
                                  for n in (MVC,) + OTHERS))
        R['guard'][s] = joined('guard', am.load_glob(os.path.join(xr, 'guard'), s, ps, 'guard'),
                               ('T1', rows(os.path.join(mr, 'guard'), f'{s}_30.jsonl', s), (MVC,)), keep=NETS)
    return R, xin, tin


def required(R):
    """One metric, ECAPA and DNSMOS row per pair at 30 s for every system and one guard row per pair for both networks,
    the networks' @src rows as lab_rows.py and score_ecapa.py write them (analyze_mvc.src_problems), and target_copy@src
    without error on every VCTK-2k pair with P (NL). Returns the problems."""
    out = []
    for s in SETS:
        n = len(R['m'][s].pairs)
        for what in R:
            for sy in NETS + (OTHERS if what != 'guard' else ()):
                k = len(R[what][s].rows(sy))
                if k != n:
                    out.append(f'{s} {what} {sy}: {k} rows for {n} pairs')
        with_e = set(am.src_pids(R['m'][s]))
        for what in ('m', 'ecapa'):
            for sy in NETS:
                out += am.src_problems(f'{s} {what} {sy}{SRC}', R[what][s].rows(sy), R[what][s].rows(sy + SRC), with_e)
    v = R['m']['vctk2k']
    par, rows = set(v.subset('par')), v.rows('target_copy' + SRC)
    bad = sorted(k for k in par if stats.failed(rows.get(k)) or stats._value(rows[k], 'sim_wavlm') is None)
    if set(rows) != par or bad:
        out.append(f'vctk2k target_copy@src: rows on {len(set(rows) & par)} of the {len(par)} pairs with P, '
                   f'{len(set(rows) - par)} elsewhere, {len(bad)} failed or undefined')
    return out


# ── analysis ─────────────────────────────────────────────────

def second(ts, key, a, b):
    """The paired difference a − b of a second model, as analyze_mvc.ecapa_checks and dnsmos_checks compute it."""
    return stats.compare(ts.rows(a), ts.rows(b), ts.subset('all'), ts.spk, key, mode=ts.mode, worst='min')


def differences(s, R):
    """mvc_r1s1 − mvc_v1, paired, as analyze_xmvc1.differences, with DNSMOS P808."""
    es, ds = R['ecapa'][s], R['dnsmos'][s]
    res = {q: at.hypothesis(R['m'], f'X4-{s}-{q}', s, q, X, MVC, 'wer_capped') for q in ('wer', 'sim', 'utmos')}
    res['ecapa_sim'] = second(es, am.ECAPA_KEY, X, MVC)
    res['dnsmos_ovrl'] = second(ds, 'OVRL', X, MVC)
    res['dnsmos_p808'] = second(ds, 'P808', X, MVC)
    label = dict(ax1.LEVELS)
    return [dict(ax1.ci_only(r), id=f'X4-{s}-{q}', set=s, quantity=q, label=label[q], sys_a=X, sys_b=MVC)
            for q, r in res.items()]


def nl(v):
    """§3.3 on VCTK-2k: NL per stratum of both networks by analyze_mvc.nl_family, and Δ NL, the paired SIM_src difference
    mvc_r1s1 − mvc_v1 over the stratum's pairs with P, as analyze_xmvc1.nl defines it."""
    fam = {x: am.nl_family(v, x=x, ids=(f'NL-{x}-same', f'NL-{x}-cross'), beside=False) for x in NETS}
    out = {}
    for g in stats.STRATA:
        pids, no_e = am.nl_pairs(v, g)
        d = stats.compare(v.rows(X + SRC), v.rows(MVC + SRC), pids, v.spk, 'sim_wavlm', mode=v.mode, worst='max')
        out[g] = {'n_pairs_P': len(pids), 'n_no_source_E': no_e, 'diff': ax1.ci_only(d),
                  **{x: dict(ax1.ci_only(fam[x]['strata'][g]), target_copy_failures=fam[x]['strata'][g]['fail_b'])
                     for x in NETS}}
    return out


def against(R, x):
    """{T1's id: network x minus the other system}: the quantities of H1 and S, of L, and of §6.1 and §6.2."""
    out = {}

    def add(hid, s, q, b, r, **more):
        out[hid] = dict(ax1.ci_only(r), id=hid, set=s, quantity=q, sys_a=x, sys_b=b, **more)
    for b in OTHERS:
        for i, (s, q) in enumerate(am.ENDPOINTS, 1):
            hid = f'H1-{i}' if b == CRT else f'S-{b}-{i}'
            add(hid, s, q, b, am.hyp(R['m'], hid, s, q, x, b))
    for s in SETS:
        ts = R['m'][s]
        res = stats.gate_l_strata(ts.rows(x + SRC), ts.rows('knnvc' + SRC), ts.pairs, mode=ts.mode,
                                  src_e=ts.src_e if s == 'vctk2k' else None)
        for g, r in res.items():
            add(L_IDS[(s, g)], s, 'sim_src', 'knnvc', r, stratum=g)
    for s in SETS:
        for b in OTHERS:
            add(f'E-{b}-{s}', s, 'ecapa_sim', b, second(R['ecapa'][s], am.ECAPA_KEY, x, b))
            for k in ('OVRL', 'P808'):
                add(f'D-{k}-{b}-{s}', s, f'dnsmos_{k.lower()}', b, second(R['dnsmos'][s], k, x, b))
    return out


def side(h):
    """Where the 95 % CI lies: above zero, below zero, or across it."""
    return 'above' if h['lo'] > 0 else 'below' if h['hi'] < 0 else 'across'


def published(t1):
    """{id: the T1 result} of every comparison of against() and of NL."""
    out = {h['id']: h for k in ('H1', 'S') for h in t1['families'][k]['hypotheses']}
    out.update(t1['l']['strata'])
    out.update({h['id']: h for h in t1['ecapa']['sim'] + t1['dnsmos']['comparisons']})
    out.update({r['id']: r for r in t1['nl']['strata'].values()})
    return out


def check_repeats(res, t1):
    """Every mvc_v1 number computed here is the published one."""
    pub = published(t1)
    mine = dict(res['against'][MVC])
    mine.update({hid: res['nl'][g][MVC] for hid, g in (('NL1s', 'same'), ('NL1c', 'cross'))})
    bad = [f'{k} {f}' for k, h in mine.items() for f in ('est', 'lo', 'hi') if not abs(h[f] - pub[k][f]) <= TOL]
    if bad:
        raise SystemExit(f'ERROR: {len(bad)} values of mvc_v1 differ from TEST_RESULTS_mvc_v1.json: {bad[:6]}')
    return len(mine)


def analyse(R):
    res = {'sets': {s: {'levels': ax1.levels(R['m'][s], R['ecapa'][s], R['dnsmos'][s], systems=NETS),
                        'differences': differences(s, R), 'guards': ax1.guards(R['guard'][s], systems=NETS)}
                    for s in SETS},
           'nl': nl(R['m']['vctk2k']), 'against': {x: against(R, x) for x in NETS}}
    a, b = res['against'][MVC], res['against'][X]
    res['sides'] = {k: [side(a[k]), side(b[k])] for k in a}
    return res


# ── report ───────────────────────────────────────────────────

f, ci, digits, civ = at.f, at.ci, at.digits, am.civ
LABEL = dict(ax1.LEVELS)
TABLES = (('## Against CRT-AL (the quantities of H1), 30 s', lambda k: k.startswith('H1-')),
          ('## Against the baselines (the quantities of S), 30 s', lambda k: k.startswith('S-')),
          ('## SIM_src minus knnvc per stratum (the quantities of L), 30 s', lambda k: k in L_IDS.values()),
          ('## ECAPA SIM (§6.1), 30 s', lambda k: k.startswith('E-')),
          ('## DNSMOS OVRL and P808 (§6.2), 30 s', lambda k: k.startswith('D-')))


def render(res):
    fr = res['frozen']
    L = ['# Exploratory addition X-mvc-4: a second training run of MimiFlow-VC on the test sets', '',
         f'Written {res["written"]} by `mvc/analysis/analyze_xmvc4.py` (sha256 {res["script_sha256"]}; '
         f'analyze_xmvc1.py {res["analyze_xmvc1_sha256"]}; analyze_mvc.py {res["analyze_mvc_sha256"]}; stats.py '
         f'{fr["stats"]}; analyze_tests.py {fr["analyze_tests"]}; analyze_exploratory.py {fr["analyze_exploratory"]}). '
         f'Crossed bootstrap B = {stats.B}, seed {stats.SEED}: VCTK-2k independent, LTC-2k linked. {res["repeated"]} '
         f'estimates of {MVC} and their intervals repeat TEST_RESULTS_mvc_v1.json.', '']
    L += [f'- {x}' for x in res['notes']] + ['']
    for s in SETS:
        r = res['sets'][s]
        L += [f'## {s}, 30 s', '', '### Levels (95 % CIs)', '',
              '| System | rows (failed) | ' + ' | '.join(lab for _, lab in ax1.LEVELS) + ' |',
              '|---|---|' + '---|' * len(ax1.LEVELS)]
        for n, row in r['levels'].items():
            L.append(f'| {n} | {row["n_rows"]} ({row["fail"]}) | '
                     + ' | '.join(ci(row.get(q), digits(q)) for q, _ in ax1.LEVELS) + ' |')
        L += ['', f'### {X} − {MVC}, paired (95 % CIs)', '',
              f'| Quantity | {X} | {MVC} | Δ [95 % CI] | SE | n pairs (failed {X}/{MVC}) | failed conversions at '
              f'their worst case: Δ [95 % CI] |', '|---|---|---|---|---|---|---|']
        for h in r['differences']:
            d, wc = digits(h['quantity']), h.get('worst_case')
            L.append(f'| {h["label"]} | {f(h.get("a"), d)} | {f(h.get("b"), d)} | {civ(h, d)} | {f(h.get("se"), 4)} | '
                     f'{h.get("n", 0)} ({h.get("fail_a", 0)}/{h.get("fail_b", 0)}) | {civ(wc, d) if wc else "–"} |')
        L += ['', '### Acoustic guards (95 % CIs)', '',
              '| System | rows (failed) | ' + ' | '.join(am.GUARD_FIELDS) + ' |',
              '|---|---|' + '---|' * len(am.GUARD_FIELDS)]
        for n, row in r['guards'].items():
            L.append(f'| {n} | {row["n_rows"]} ({row["fail"]}) | '
                     + ' | '.join(ci(row.get(k), 3) for k in am.GUARD_FIELDS) + ' |')
        L.append('')
    L += ['## Natural-level leakage NL on VCTK-2k, 30 s (§3.3, computed by analyze_mvc.nl_family)', '',
          f'| Stratum | pairs with P (no source E) | NL {X} [95 % CI] | NL {MVC} [95 % CI] | Δ NL [95 % CI] | n (failed '
          f'{X}/{MVC}) |', '|---|---|---|---|---|---|']
    for g, r in res['nl'].items():
        d = r['diff']
        L.append(f'| {g} | {r["n_pairs_P"]} ({r["n_no_source_E"]}) | {civ(r[X])} | {civ(r[MVC])} | {civ(d)} | '
                 f'{d.get("n", 0)} ({d.get("fail_a", 0)}/{d.get("fail_b", 0)}) |')
    L += ['', 'In the tables below, *interval* is the side of zero on which the 95 % CI lies, for mvc_v1 and for '
          'mvc_r1s1. It is not a decision: the decisions of T1 come from its tests with their corrections.', '']
    a, b = res['against'][MVC], res['against'][X]
    for title, mine in TABLES:
        ks = [k for k in a if mine(k)]
        same = sum(res['sides'][k][0] == res['sides'][k][1] for k in ks)
        L += [title, '', f'The intervals of both networks lie on the same side of zero, or both across it, in {same} of '
              f'{len(ks)} comparisons.', '',
              f'| T1 id | Set | Quantity | minus | {MVC}: Δ [95 % CI] | {X}: Δ [95 % CI] | interval {MVC} / {X} |',
              '|---|---|---|---|---|---|---|']
        for k in ks:
            h, d = a[k], digits(a[k]['quantity'])
            q = LABEL[h['quantity']] + (f', {h["stratum"]}' if 'stratum' in h else '')
            L.append(f'| {k} | {h["set"]} | {q} | {h["sys_b"]} | {civ(h, d)} | {civ(b[k], d)} | '
                     f'{" / ".join(res["sides"][k])} |')
        L.append('')
    L += ['## Inputs', '', f'- training: `{res["train_done"]}`',
          f'- snapshot: `{res["snapshot"]}` sha256 {res["snapshot_sha256"]}',
          f'- normalisation statistics: `{res["stats_npz"]}` sha256 {res["stats_npz_sha256"]} (the second run\'s own)',
          f'- changed against mvc_v1.json: {res["changed"]}']
    L += [f'- {k}: `{v}`' for k, v in res['done'].items()]
    for group, label in (('x_mvc_4', 'X-mvc-4'), ('t1', 'T1 and journal (inputs of TEST_RESULTS_mvc_v1)'),
                         ('other', 'selection record cfg and T1 results')):
        L += [f'- {label}: `{x["path"]}` sha256 {x["sha256"]}' + (f' ({x["rows"]} rows)' if 'rows' in x else '')
              for x in res['inputs'][group]]
    return '\n'.join(L) + '\n'


# ── main ─────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--xr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results', 'xmvc4'))
    ap.add_argument('--mr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results'))
    ap.add_argument('--v1', default=os.path.join(ROOT, 'paper', 'journal_extension', 'results', 'v1'))
    ap.add_argument('--t1', default=os.path.join(ROOT, 'mvc', 'TEST_RESULTS_mvc_v1.json'))
    ap.add_argument('--record_cfg', default=os.path.join(ROOT, 'mvc', 'MVC_SELECTION_RECORD_v1_cfg', 'mvc_v1.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'mvc', 'EXPLORATORY_XMVC4_v1.md'))
    a = ap.parse_args(argv)
    frozen, am_sha = ax1.check_code()
    for path in (a.out, os.path.splitext(a.out)[0] + '.json'):
        if os.path.exists(path):
            raise SystemExit(f'ERROR: {path} exists: an earlier output is never overwritten; give a new --out')
    for path in (a.t1, a.record_cfg):
        if not os.path.exists(path):
            raise SystemExit(f'ERROR: {path} missing')
    info, cin = check_cfg(a.xr, a.record_cfg)
    other = [{'path': os.path.abspath(p), 'sha256': at.sha256(p)} for p in (a.record_cfg, a.t1)]
    done = check_done(a.xr, a.mr, a.v1, info['snapshot_sha256'])
    listed, lin = ax1.check_lists(a.xr)
    pp = {'vctk2k': os.path.join(a.v1, 'pairs', 'vctk2k.jsonl'), 'ltc2k': os.path.join(a.v1, 'pairs', 'ltc2k.jsonl'),
          'source_e': os.path.join(a.v1, 'pairs', 'vctk2k_source_E.json')}
    for path in pp.values():
        if not os.path.exists(path):
            raise SystemExit(f'ERROR: {path} missing')
    pairs = {s: at.read_pairs(pp[s]) for s in SETS}
    src_e = {k for k, v in json.load(open(pp['source_e'])).items() if (v or {}).get('paths')}
    R, xin, tin = load(a.xr, a.mr, a.v1, pairs, src_e)
    dn = os.path.join(os.path.abspath(a.xr), 'dnsmos') + os.sep    # DNSMOS rows are written on the Mac
    bad = [x['path'] for x in cin[:2] + xin
           if not x['path'].startswith(dn) and listed.get(x['path']) != x['sha256']]
    if bad:
        raise SystemExit(f'ERROR: {bad} are not listed with their sha256 in {a.xr}/<set>.sha256: not the files the job '
                         f'wrote on ceai')
    tin = [{'path': os.path.abspath(p), 'sha256': at.sha256(p)} for p in pp.values()] + tin
    ax1.check_t1_inputs(a.t1, tin)
    problems = required(R)
    if problems:
        raise SystemExit('ERROR: ' + '; '.join(problems))
    res = analyse(R)
    res.update(written=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
               script_sha256=at.sha256(os.path.abspath(__file__)), analyze_xmvc1_sha256=at.sha256(ax1.__file__),
               analyze_mvc_sha256=am_sha, frozen=frozen, notes=notes(info), done=done,
               repeated=check_repeats(res, json.load(open(a.t1))),
               inputs={'x_mvc_4': cin + xin + lin, 't1': tin, 'other': other}, **info)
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
