#!/usr/bin/env python3
"""
Checks made after the second review of the paper draft (DEVIATIONS_mvc_v1.md, "Checks made after the second review of
the paper"; 20 Dec 2026, after T1). CPU only. Descriptive: no new hypothesis, and no decision of TEST_RESULTS_mvc_v1 or
of an exploratory run changes. Computed from the rows that T1, X-mvc-1, X-mvc-2, X-mvc-4 and X-mvc-7 read (same sha256),
with the functions of stats.py, analyze_tests.py and analyze_mvc.py, checked by sha256:
  - nl: on VCTK-2k, per stratum, the NL of §3.3 with pairing (as each run gives it), without pairing
    (analyze_mvc.unpaired_nl, the value of summarize.py) and by ECAPA (analyze_mvc.nl_family with ECAPA SIM, as
    analyze_mvc.ecapa_checks does for T1), of mvc_v1 (T1), mvc_r1x300 (X-mvc-1), mvc_v1_temp1 and mvc_v1_norelax
    (X-mvc-2) and mvc_r1s1 (X-mvc-4);
  - copies: on both sets, the UTMOS of three copies of the source recordings and two paired differences:
    source_copy_e32 (X-mvc-7: Mimi's tokens of 32 codebooks in fp32) minus mimi_copy_src (the journal's copy through 32
    codes in fp16), and mvc_copy_latent (T1: Mimi's continuous latent) minus source_copy_e32.
It stops unless mvc_v1's three NL repeat TEST_RESULTS_mvc_v1.json, each run's NL with pairing repeats its
EXPLORATORY_XMVC*_v1.json, mvc_r1x300's NL without pairing repeats REVIEW_CHECKS_mvc_v1.json and the levels of the
copies repeat T1 and X-mvc-7. Writes --out (.json) with the sha256 of every input; refuses to overwrite it.

    /Users/harry/duplex/.venv-stats/bin/python mvc/analysis/review_checks_2.py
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
import analyze_xmvc2 as ax2  # noqa: E402
import analyze_xmvc4 as ax4  # noqa: E402
import analyze_mvc as am  # noqa: E402
import analyze_tests as at  # noqa: E402
import stats  # noqa: E402
import xmvc7_tokens as x7tok  # noqa: E402

MVC, COPY, SRC, SETS, PART = am.MVC, am.COPY, am.SRC, am.SETS, ax1.PART
NATURAL, JOURNAL_COPY, TOKEN_COPY = 'target_copy', 'mimi_copy_src', 'source_copy_e32'
RUNS = {'X-mvc-1': ('xmvc1', (ax1.X,)), 'X-mvc-2': ('xmvc2', ax2.XS), 'X-mvc-4': ('xmvc4', (ax4.X,))}
NL_SYSTEMS = (MVC,) + tuple(x for _, xs in RUNS.values() for x in xs)
COPIES = (TOKEN_COPY, JOURNAL_COPY, COPY)
DIFFS = {'tokens_fp32_minus_fp16': (TOKEN_COPY, JOURNAL_COPY), 'latent_minus_tokens_fp32': (COPY, TOKEN_COPY)}
TOL = 1e-9


# ── inputs ───────────────────────────────────────────────────

def both(stem):
    return [f'{stem}.jsonl', f'{stem}_src.jsonl']


def read(paths, s, ps, label, keep, allowed=None):
    """[(label, {30: rows})] of the files, only the systems in keep and their @src twins, and their inputs. With
    allowed, a file holding any other system stops."""
    parts, ins = [], []
    for path in paths:
        if not os.path.exists(path):
            raise SystemExit(f'ERROR: {path} missing')
        R, inp = am.load_rows(path, s, ps, 30)
        if allowed is not None:
            am.check_systems({30: R}, allowed, f'{label} {path}')
        parts.append((f'{label} {path}', ax1.keep_systems({30: R}, keep)))
        ins.append(inp)
    return parts, ins


def load(mr, v1, xr, x7, pairs, src_e):
    """The VCTK-2k metric and ECAPA sets of the NL (mvc_v1 and target_copy as T1 read them, each run's own rows) and
    the metric sets of the copies on both sets. Returns them with the inputs of T1 / the journal, of each run and of
    X-mvc-7."""
    tin, rin, s = [], {}, 'vctk2k'
    ps = pairs[s]
    m = [read(both(f'{mr}/m/{PART[s]}/metrics/{s}_30'), s, ps, 'T1', (MVC,)),
         read(both(f'{v1}/m/{PART[s]}/metrics/{s}_30'), s, ps, 'journal job M', (NATURAL,))]
    e = [read(both(f'{mr}/x2/ecapa/{s}_30'), s, ps, 'T1 ECAPA', (MVC,), am.MVC_SYSTEMS),
         read(both(f'{v1}/x2/ecapa/{s}_30'), s, ps, 'journal X2 ECAPA', (NATURAL,))]
    tin += [i for _, ins in m + e for i in ins]
    for run, (d, xs) in RUNS.items():
        got = [read(both(f'{xr}/{d}/m/{PART[s]}/metrics/{s}_30'), s, ps, run, xs, xs),
               read(both(f'{xr}/{d}/x2/ecapa/{s}_30'), s, ps, f'{run} ECAPA', xs, xs)]
        m.append(got[0])
        e.append(got[1])
        rin[run] = [i for _, ins in got for i in ins]
    nl_m = am.make_set(s, ps, am.merge([p for parts, _ in m for p in parts], whole=True), src_e, keep=None)
    nl_e = am.make_set(s, ps, am.merge([p for parts, _ in e for p in parts], whole=True), src_e, keep=None)
    copies, xin = {}, []
    for s in SETS:
        ps = pairs[s]
        got = [read(both(f'{x7}/metrics/{s}_30'), s, ps, 'X-mvc-7', (TOKEN_COPY,), x7tok.NEW),
               read(both(f'{mr}/m/{PART[s]}/metrics/{s}_30'), s, ps, 'T1', (COPY,)),
               read(both(f'{v1}/m/{PART[s]}/metrics/{s}_30'), s, ps, 'journal job M', (JOURNAL_COPY,))]
        xin += got[0][1]
        tin += got[1][1] + got[2][1]
        copies[s] = am.make_set(s, ps, am.merge([p for parts, _ in got for p in parts], whole=True), src_e, keep=None)
    return {'nl_m': nl_m, 'nl_e': nl_e, 'copies': copies}, tin, rin, xin


def check_inputs(t1_path, tin, runs, rin, x7, xin):
    """Every T1 and journal file read here is an input of T1, every file of a run an input of its analysis and every
    file of X-mvc-7 an input of X-mvc-7's analysis (same sha256)."""
    ax1.check_t1_inputs(t1_path, tin)
    for run, ins in list(rin.items()) + [('X-mvc-7', xin)]:
        res = x7 if run == 'X-mvc-7' else runs[run]
        known = {i.get('sha256') for group in res['inputs'].values() for i in group}
        bad = [i['path'] for i in ins if i['sha256'] not in known]
        if bad:
            raise SystemExit(f'ERROR: {bad} are not the rows that {run} analysed (sha256)')


# ── the checks ───────────────────────────────────────────────

def nl(ts, es, systems=NL_SYSTEMS):
    """{system: {stratum: {'paired', 'unpaired', 'ecapa'}}}: §3.3's NL by analyze_mvc.nl_family, the value of
    summarize.py by analyze_mvc.unpaired_nl, and the NL by ECAPA as analyze_mvc.ecapa_checks computes it for T1."""
    out = {}
    for x in systems:
        w = am.nl_family(ts, x=x, ids=(f'NL-{x}-same', f'NL-{x}-cross'), beside=False)['strata']
        e = am.nl_family(es, x=x, key=am.ECAPA_KEY, ids=(f'NLE-{x}-same', f'NLE-{x}-cross'), beside=False)['strata']
        out[x] = {g: {'paired': dict(ax1.ci_only(w[g]), target_copy_failures=w[g]['fail_b']),
                      'unpaired': am.unpaired_nl(ts, x, g),
                      'ecapa': dict(ax1.ci_only(e[g]), target_copy_failures=e[g]['fail_b'])} for g in stats.STRATA}
    return out


def copies(sets, systems=COPIES, diffs=DIFFS):
    """{set: {'levels': {system: UTMOS}, 'diff': {name: a - b, paired}}}, levels as analyze_tests.TestSet.level and
    differences as analyze_tests.hypothesis (crossed bootstrap over source and target speakers)."""
    return {s: {'levels': {x: ax1.ci_only(sets[s].level(x, 'utmos')) for x in systems},
                'diff': {k: dict(ax1.ci_only(at.hypothesis(sets, None, s, 'utmos', a, b, 'wer_capped')), sys_a=a, sys_b=b)
                         for k, (a, b) in diffs.items()}} for s in sets}


def check(res, t1, runs, rc1, x7):
    """What is published already must come out the same. Returns the differences found."""
    bad = []

    def same(what, a, b):
        if a is None or b is None or abs(a - b) > TOL:
            bad.append(f'{what}: {a} here, {b} published')
    for g in stats.STRATA:
        r = res['nl'][MVC][g]
        for q in ('est', 'lo', 'hi'):
            same(f'T1 NL {g} {q}', r['paired'][q], t1['nl']['strata'][g][q])
            same(f'T1 unpaired NL {g} {q}', r['unpaired'][q], t1['nl']['strata'][g]['summarize_value'][q])
            same(f'T1 ECAPA NL {g} {q}', r['ecapa'][q], t1['ecapa']['nl']['strata'][g][q])
            same(f'REVIEW_CHECKS unpaired NL {ax1.X} {g} {q}', res['nl'][ax1.X][g]['unpaired'][q],
                 rc1['unpaired_nl'][ax1.X]['30'][g][q])
            same(f'X-mvc-1 NL {g} {q}', res['nl'][ax1.X][g]['paired'][q], runs['X-mvc-1']['nl'][g][ax1.X][q])
            same(f'X-mvc-4 NL {g} {q}', res['nl'][ax4.X][g]['paired'][q], runs['X-mvc-4']['nl'][g][ax4.X][q])
            for x in ax2.XS:
                same(f'X-mvc-2 NL {x} {g} {q}', res['nl'][x][g]['paired'][q], runs['X-mvc-2']['nl'][g]['levels'][x][q])
    for s, r in res['copies'].items():
        for q in ('est', 'lo', 'hi'):
            for x in (COPY, JOURNAL_COPY):
                same(f'T1 UTMOS {s} {x} {q}', r['levels'][x][q], t1['levels'][s][x]['utmos'][q])
            same(f'X-mvc-7 UTMOS {s} {TOKEN_COPY} {q}', r['levels'][TOKEN_COPY][q],
                 x7['sets'][s]['levels'][TOKEN_COPY]['utmos'][q])
    return bad


# ── main ─────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--mr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results'))
    ap.add_argument('--v1', default=os.path.join(ROOT, 'paper', 'journal_extension', 'results', 'v1'))
    ap.add_argument('--xr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results'), help='folder of xmvc1, 2, 4')
    ap.add_argument('--x7', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results', 'xmvc7'))
    ap.add_argument('--t1', default=os.path.join(ROOT, 'mvc', 'TEST_RESULTS_mvc_v1.json'))
    ap.add_argument('--rc1', default=os.path.join(ROOT, 'mvc', 'REVIEW_CHECKS_mvc_v1.json'))
    ap.add_argument('--results', default=os.path.join(ROOT, 'mvc'), help='folder of EXPLORATORY_XMVC*_v1.json')
    ap.add_argument('--out', default=os.path.join(ROOT, 'mvc', 'REVIEW_CHECKS_2_mvc_v1.json'))
    a = ap.parse_args(argv)
    frozen, am_sha = ax1.check_code()
    if os.path.exists(a.out):
        raise SystemExit(f'ERROR: {a.out} exists: an earlier output is never overwritten; give a new --out')
    pp = {'vctk2k': os.path.join(a.v1, 'pairs', 'vctk2k.jsonl'), 'ltc2k': os.path.join(a.v1, 'pairs', 'ltc2k.jsonl'),
          'source_e': os.path.join(a.v1, 'pairs', 'vctk2k_source_E.json')}
    for path in list(pp.values()) + [a.t1, a.rc1]:
        if not os.path.exists(path):
            raise SystemExit(f'ERROR: {path} missing')
    pairs = {s: at.read_pairs(pp[s]) for s in SETS}
    src_e = {k for k, v in json.load(open(pp['source_e'])).items() if (v or {}).get('paths')}
    runs = {r: json.load(open(os.path.join(a.results, f'EXPLORATORY_XMVC{r[-1]}_v1.json'))) for r in RUNS}
    x7 = json.load(open(os.path.join(a.results, 'EXPLORATORY_XMVC7_v1.json')))
    D, tin, rin, xin = load(a.mr, a.v1, a.xr, a.x7, pairs, src_e)
    tin += [{'path': os.path.abspath(p), 'sha256': at.sha256(p)} for p in pp.values()]
    check_inputs(a.t1, tin, runs, rin, x7, xin)
    res = {'nl': nl(D['nl_m'], D['nl_e']), 'copies': copies(D['copies'])}
    bad = check(res, json.load(open(a.t1)), runs, json.load(open(a.rc1)), x7)
    if bad:
        raise SystemExit('ERROR: not the published numbers: ' + '; '.join(bad[:10]))
    rel = [{'path': os.path.relpath(i['path'], ROOT), 'sha256': i['sha256']}
           for i in tin + [i for ins in rin.values() for i in ins] + xin]
    res.update(written=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
               script_sha256=at.sha256(os.path.abspath(__file__)), analyze_mvc_sha256=am_sha, frozen=frozen,
               inputs=list({i['path']: i for i in rel}.values()))
    with open(a.out, 'w') as fo:
        json.dump(res, fo, indent=1, default=float)
    for x, strata in res['nl'].items():
        for g, r in strata.items():
            print(f'{x:16s} {g:5s}', '  '.join(f'{k} {r[k]["est"]:+.3f} [{r[k]["lo"]:+.3f}, {r[k]["hi"]:+.3f}]'
                                               for k in ('paired', 'unpaired', 'ecapa')))
    for s, r in res['copies'].items():
        print(s, '  '.join(f'{x} {v["est"]:.3f}' for x, v in r['levels'].items()), ' | ',
              '  '.join(f'{k} {v["est"]:+.3f} [{v["lo"]:+.3f}, {v["hi"]:+.3f}]' for k, v in r['diff'].items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
