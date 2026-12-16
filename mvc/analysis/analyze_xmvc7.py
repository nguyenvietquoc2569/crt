#!/usr/bin/env python3
"""
Exploratory addition X-mvc-7 (DEVIATIONS_mvc_v1.md, "X-mvc-7"; mvc/ANALYSIS_PLAN_mvc_v1.md §9 on later test-set runs),
run on the Mac after the X-mvc-7 files are copied from ceai and DNSMOS has scored its outputs (dnsmos_xmvc7.py). CPU
only. Descriptive: estimates with 95 % CIs only, no hypothesis test, no multiplicity correction and no decision, and it
never replaces or relabels a result of T1.

A dialogue model such as Moshi reads speech as Mimi tokens. mvc_v1 hands out tokens of its own (T1's mvc_v1_q32); the
waveform of any other system can be encoded by Mimi. Compared here at 30 s on both sets, with the tokens of 32 and of 8
codebooks (xmvc7_tokens.py): <base>_e32 and <base>_e8, the T1 output of a baseline or of mvc_v1 encoded and decoded
again, and mvc_v1_q32 and mvc_v1_q8, mvc_v1's own tokens. source_copy_e32 and _e8 are the source recordings, not a
conversion: what the codec costs on natural speech.
  cost     tokens - waveform: <base>_eK - <base> and mvc_v1_qK - mvc_v1;
  against  mvc_v1_qK - <base>_eK for the converters, the same number of codebooks on both sides.
Every number comes from analyze_tests.py, stats.py and analyze_mvc.py, checked by sha256 (crossed bootstrap B = 10,000,
seed 20260928; VCTK-2k independent, LTC-2k linked).

Inputs (a missing or changed one is a refusal before any output):
  --xr        done and xmvc7.sha256 with the files it lists, metrics/ and ecapa/<set>_30{,_src}.jsonl, and
              dnsmos/<set>_30_<system>.jsonl, written on the Mac.
  --mr, --v1  the rows of mvc_v1 and mvc_v1_q32, and those of the baselines and of source_copy, each an input of --t1
              (same sha256).
  --t1        TEST_RESULTS_mvc_v1.json.
Every system needs a row without error on every pair, and every encoded row must name the waveform that T1 scored.
Writes --out (.md) and <out stem>.json with the sha256 of every input; refuses to overwrite either.

    /Users/harry/duplex/.venv-stats/bin/python mvc/analysis/analyze_xmvc7.py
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
import dnsmos_t1 as dt  # noqa: E402
import dnsmos_xmvc7 as d7  # noqa: E402
import stats  # noqa: E402
import xmvc7_tokens as x7  # noqa: E402

MVC, SRC, SETS = am.MVC, am.SRC, am.SETS
BASES, CODEBOOKS, DIRECT, NEW = x7.BASES, x7.CODEBOOKS, x7.DIRECT, x7.NEW
BASELINES, NATURAL = x7.BASELINES, 'source_copy'
T1 = (MVC, DIRECT[32])
SYSTEMS = (*BASES, *(n for k in CODEBOOKS for n in (DIRECT[k], *(f'{b}_e{k}' for b in BASES))))
COST = {n: MVC if n in DIRECT.values() else n.rsplit('_', 1)[0] for n in SYSTEMS if n not in BASES}
AGAINST = {f'{b}_e{k}': DIRECT[k] for k in CODEBOOKS for b in (*BASELINES, MVC)}
LABEL = dict(ax1.LEVELS)
QUANTITIES = ('wer', 'sim', 'utmos', 'ecapa_sim', 'dnsmos_ovrl', 'dnsmos_p808')
NOTES = ['**Exploratory (§9).** X-mvc-7 was decided on 16 Dec 2026, after the T1 results of mvc_v1 were known '
         '(DEVIATIONS_mvc_v1.md, "X-mvc-7"). It is in no hypothesis family of §5.',
         '**Descriptive only.** Estimates with 95 % CIs; nothing here is a test or a decision.',
         '**It never replaces or relabels a result of T1.** The numbers of the waveforms and of mvc_v1_q32 are computed '
         'from the rows that TEST_RESULTS_mvc_v1.md analysed (same sha256).',
         'No baseline converted anything again: `<system>_e32` and `<system>_e8` are its T1 outputs, encoded by Mimi '
         'and decoded from the tokens of 32 or 8 codebooks. `mvc_v1_q32` (T1) and `mvc_v1_q8` are decoded from the '
         'tokens that Mimi\'s quantiser gives for mvc_v1\'s own latent. Mimi runs in 32-bit floating point throughout.',
         '`source_copy` is the source recording, not a conversion: its rows show what the codec costs on natural speech.',
         'The speech was scored after decoding. No dialogue model has read the tokens.']


def sources(s, xr, mr, v1):
    """{kind: [(files, the systems taken from them)]} of one set."""
    both = lambda stem: [f'{stem}{k}.jsonl' for k in ('', '_src')]  # noqa: E731
    p, old, v1_sys = ax1.PART[s], (*T1, *BASELINES, NATURAL), (*BASELINES, NATURAL)
    return {'m': [(both(f'{xr}/metrics/{s}_30'), NEW), (both(f'{mr}/m/{p}/metrics/{s}_30'), T1),
                  (both(f'{v1}/m/t4/metrics/{s}_30'), BASELINES), (both(f'{v1}/m/{p}/metrics/{s}_30'), (NATURAL,))],
            'ecapa': [(both(f'{xr}/ecapa/{s}_30'), NEW), (both(f'{mr}/x2/ecapa/{s}_30'), T1),
                      (both(f'{v1}/x2/ecapa/{s}_30'), v1_sys)],
            'dnsmos': [([f'{xr}/dnsmos/{s}_30_{n}.jsonl' for n in NEW], NEW),
                       ([f'{mr}/dnsmos/{s}_30_{n}.jsonl' for n in old], old)]}


def load(xr, mr, v1, pairs, src_e):
    """{kind: {set: TestSet}} with the rows of SYSTEMS, the inputs of X-mvc-7 and those of T1 and the journal."""
    R, xin, tin = {}, [], []
    for s in SETS:
        for kind, src in sources(s, xr, mr, v1).items():
            parts = []
            for files, keep in src:
                for path in files:
                    if not os.path.exists(path):
                        raise SystemExit(f'ERROR: {path} missing')
                    rows, inp = am.load_rows(path, s, pairs[s])
                    (xin if keep is NEW else tin).append(inp)
                    rows = am.check_systems({30: rows}, NEW, path) if keep is NEW else ax1.keep_systems({30: rows}, keep)
                    parts.append((path, rows))
            R.setdefault(kind, {})[s] = am.make_set(s, pairs[s], am.merge(parts, whole=True), src_e, keep=SYSTEMS)
    return R, xin, tin


def check_xr(xr, xin):
    """done under the record, and every file of ceai that was read is the one that the job listed. Returns the line."""
    line = am.done_line(os.path.join(xr, 'done'), ax1.RECORD_SHA256, 'X-mvc-7')
    listed = {os.path.abspath(os.path.join(xr, k)): v for k, v in d7.listed(xr).items()}
    dn = os.path.join(os.path.abspath(xr), 'dnsmos') + os.sep
    bad = [x['path'] for x in xin if not x['path'].startswith(dn) and listed.get(x['path']) != x['sha256']]
    if bad:
        raise SystemExit(f'ERROR: {bad} are not the files that {xr}/xmvc7.sha256 lists: copy them again from ceai')
    return line


def required(R):
    """The problems: a system without a row on every pair or with a failed one, @src rows other than lab_rows.py and
    score_ecapa.py write them, an encoded row that does not come from the waveform that T1 scored."""
    out = []
    for s in SETS:
        with_e = set(am.src_pids(R['m'][s]))
        for kind, sets in R.items():
            ids = {p['pair_id'] for p in sets[s].pairs}
            for n in SYSTEMS:
                rows = sets[s].rows(n)
                bad = sum(stats.failed(r) for r in rows.values())
                if set(rows) != ids or bad:
                    out.append(f'{s} {kind} {n}: {len(rows)} rows for {len(ids)} pairs, {bad} failed')
                if kind != 'dnsmos':
                    out += am.src_problems(f'{s} {kind} {n}{SRC}', rows, sets[s].rows(n + SRC), with_e)
        m = R['m'][s]
        for k in CODEBOOKS:
            for b in BASES:
                wav = {p: dt.remote_path(r['wav']) for p, r in m.rows(b).items()}
                bad = sum((r.get('encoded_from'), r.get('codebooks')) != (wav.get(p), k) for p, r in m.rows(f'{b}_e{k}').items())
                if bad:
                    out.append(f'{s} {b}_e{k}: {bad} rows are not {k} codebooks of the waveform that T1 scored')
    return out


def difference(R, s, x, y):
    """x - y, paired: capped WER, SIM and UTMOS through analyze_tests.hypothesis, ECAPA SIM and DNSMOS as
    analyze_mvc.ecapa_checks and dnsmos_checks."""
    out = {q: at.hypothesis(R['m'], None, s, q, x, y, 'wer_capped') for q in ('wer', 'sim', 'utmos')}
    for q, kind, key in (('ecapa_sim', 'ecapa', am.ECAPA_KEY), ('dnsmos_ovrl', 'dnsmos', 'OVRL'), ('dnsmos_p808', 'dnsmos', 'P808')):
        ts = R[kind][s]
        out[q] = stats.compare(ts.rows(x), ts.rows(y), ts.subset('all'), ts.spk, key, mode=ts.mode, worst='min')
    return {q: ax1.ci_only(out[q]) for q in QUANTITIES}


def analyse(R):
    return {s: {'levels': ax1.levels(R['m'][s], R['ecapa'][s], R['dnsmos'][s], systems=SYSTEMS),
                'cost': {x: difference(R, s, x, y) for x, y in COST.items()},
                'against': {y: difference(R, s, x, y) for y, x in AGAINST.items()}} for s in SETS}


def render(res):
    fr = res['frozen']
    L = ['# Exploratory addition X-mvc-7: every system as Mimi tokens, on the test sets', '',
         f'Written {res["written"]} by `mvc/analysis/analyze_xmvc7.py` (sha256 {res["script_sha256"]}; analyze_mvc.py '
         f'{res["analyze_mvc_sha256"]}; stats.py {fr["stats"]}; analyze_tests.py {fr["analyze_tests"]}). Crossed bootstrap '
         f'B = {stats.B}, seed {stats.SEED}: VCTK-2k independent, LTC-2k linked.', '']
    L += [f'- {x}' for x in res['notes']] + ['']
    head = [f'| {" | ".join(LABEL[q] for q in QUANTITIES)} |', '---|' * len(QUANTITIES)]
    for s in SETS:
        r = res['sets'][s]
        L += [f'## {s}, 30 s', '', '### Levels (95 % CIs)', '', '| System | ' + ' | '.join(x for _, x in ax1.LEVELS) + ' |',
              '|---|' + '---|' * len(ax1.LEVELS)]
        L += [f'| {n} | ' + ' | '.join(at.ci(row[q], at.digits(q)) for q, _ in ax1.LEVELS) + ' |' for n, row in r['levels'].items()]
        for key, title, of in (('cost', 'Tokens − waveform', COST), ('against', 'mvc_v1\'s own tokens − the encoded output', None)):
            L += ['', f'### {title}, paired (95 % CIs)', '', f'| Difference {head[0]}', f'|---|{head[1]}']
            for n, d in r[key].items():
                name = f'{n} − {of[n]}' if of else f'{AGAINST[n]} − {n}'
                L.append(f'| {name} | ' + ' | '.join(am.civ(d[q], at.digits(q)) for q in QUANTITIES) + ' |')
        n = {q: r['cost'][NEW[0]][q]['n'] for q in QUANTITIES}
        L += ['', f'Pairs: {n["wer"]} for WER, {n["sim"]} for the other measures.', '']
    L += ['## Inputs', '', f'- X-mvc-7: `{res["done"]}`']
    for group, label in (('x_mvc_7', 'X-mvc-7'), ('t1', 'T1 and journal (inputs of TEST_RESULTS_mvc_v1)')):
        L += [f'- {label}: `{x["path"]}` sha256 {x["sha256"]}' + (f' ({x["rows"]} rows)' if 'rows' in x else '')
              for x in res['inputs'][group]]
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--xr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results', 'xmvc7'))
    ap.add_argument('--mr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results'))
    ap.add_argument('--v1', default=os.path.join(ROOT, 'paper', 'journal_extension', 'results', 'v1'))
    ap.add_argument('--t1', default=os.path.join(ROOT, 'mvc', 'TEST_RESULTS_mvc_v1.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'mvc', 'EXPLORATORY_XMVC7_v1.md'))
    a = ap.parse_args(argv)
    frozen, am_sha = ax1.check_code()
    for path in (a.out, os.path.splitext(a.out)[0] + '.json'):
        if os.path.exists(path):
            raise SystemExit(f'ERROR: {path} exists: an earlier output is never overwritten; give a new --out')
    pp = {k: os.path.join(a.v1, 'pairs', v) for k, v in (('vctk2k', 'vctk2k.jsonl'), ('ltc2k', 'ltc2k.jsonl'),
                                                         ('source_e', 'vctk2k_source_E.json'))}
    pairs = {s: at.read_pairs(pp[s]) for s in SETS}
    src_e = {k for k, v in json.load(open(pp['source_e'])).items() if (v or {}).get('paths')}
    R, xin, tin = load(a.xr, a.mr, a.v1, pairs, src_e)
    done = check_xr(a.xr, xin)
    tin = [{'path': os.path.abspath(p), 'sha256': at.sha256(p)} for p in pp.values()] + tin
    ax1.check_t1_inputs(a.t1, tin)
    problems = required(R)
    if problems:
        raise SystemExit('ERROR: ' + '; '.join(problems))
    res = dict(written=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
               script_sha256=at.sha256(os.path.abspath(__file__)), analyze_mvc_sha256=am_sha, frozen=frozen, notes=NOTES,
               done=done, sets=analyse(R), inputs={'x_mvc_7': xin, 't1': tin})
    md = render(res)
    with open(a.out, 'w') as fo:
        fo.write(md)
    with open(os.path.splitext(a.out)[0] + '.json', 'w') as fo:
        json.dump(res, fo, indent=1, default=float)
    print(md)
    return 0


if __name__ == '__main__':
    sys.exit(main())
