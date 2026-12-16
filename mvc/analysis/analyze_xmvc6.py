#!/usr/bin/env python3
"""
Exploratory addition X-mvc-6 (DEVIATIONS_mvc_v1.md, "X-mvc-6"), the training ablations of PLAN.md R3, run on the Mac after
its files are copied from ceai and DNSMOS has scored the runs (dnsmos_xmvc6.py). Dev only. Descriptive: estimates with
95 % CIs, no hypothesis test, no decision, and nothing is chosen from it.

The 15 runs are RUNS of mvc/jobs/xmvc6_run.py on the 1,000 pairs of Dev at 30 s. Reported are
  - the training of the three arms: steps, resumptions, the steps whose batch and learning rate are R1's;
  - the levels of every run;
  - DIFFS, paired differences between two runs: each network against full, R1's own snapshot of the same step, with and
    without guidance (seed1, which differs in the seed only, is the yardstick for the others); the pilot against small,
    the two networks of one size; guidance against none, and temperature 0 against 1, for each network;
  - GAPS, the difference between two of these differences on the same pairs: whether guidance or the temperature acts
    differently on an ablated network.
All intervals are stats.py's (frozen, checked by sha256): crossed bootstrap over the 20 Dev speakers, linked because each
is a source and a target, B = 10,000, seed 20260928. They say nothing about the variation between training runs. WER is
capped and over the wer_primary pairs; NL is over the pairs with a parallel recording, where the natural level cancels in
a difference; SIM_src, by WavLM-SV and by ECAPA, is over all pairs of a stratum.

Writes --out (.md) and <out stem>.json with the sha256 of every input; refuses to overwrite either.

    /Users/harry/duplex/.venv-stats/bin/python mvc/analysis/analyze_xmvc6.py
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (HERE, os.path.join(ROOT, 'mvc', 'jobs'), os.path.join(ROOT, 'benchmark')):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze_xmvc1 as ax1  # noqa: E402
import analyze_xmvc5 as ax5  # noqa: E402
import dnsmos_xmvc6 as d6  # noqa: E402
import stats  # noqa: E402
import xmvc4_check as xc  # noqa: E402
import xmvc6_run as xr6  # noqa: E402

RUNS, CTRL = xr6.RUNS, ax5.CTRL
NAMES = ('Run names are network and settings. full: mvc_v1\'s network (R1) after 100k steps; clean: trained on the content of '
         'the recording itself instead of a perturbed copy; nospk: trained without the speaker vector; small: the size of '
         'the pilot network; seed1: the recipe of full with another seed (X-mvc-4\'s network after 100k steps); pilot: the '
         'pilot network after its 60k steps, with its own data and recipe. v1: mvc_v1\'s inference settings; ng: the same '
         'without guidance (CFG 0, no SNG); v1_t1: the same as v1 at temperature 1. No run here is mvc_v1, which is full '
         'after 200k steps.')

DIFFS = {}                                                        # id: (A, B), the difference is A - B
for _n in [n for n in xr6.NETS if n != 'full']:
    for _s in ('v1', 'ng'):
        DIFFS[f'{_n}.{_s}'] = (f'{_n}_{_s}', f'full_{_s}')
for _s in ('v1', 'ng'):
    DIFFS[f'pilot_small.{_s}'] = (f'pilot_{_s}', f'small_{_s}')
for _n in xr6.NETS:
    DIFFS[f'guid.{_n}'] = (f'{_n}_v1', f'{_n}_ng')
for _n in xr6.TEMP_NETS:
    DIFFS[f'temp.{_n}'] = (f'{_n}_v1', f'{_n}_v1_t1')
GAPS = {f'guid.{n}': (f'guid.{n}', 'guid.full', f'guidance: {n} minus full') for n in xr6.NETS if n != 'full'}
GAPS.update({'temp.size': ('temp.small', 'temp.full', 'temperature: small minus full (the size)'),
             'temp.recipe': ('temp.pilot', 'temp.small', 'temperature: pilot minus small (data, recipe and steps)')})

Q = {  # quantity: (rows, key, pairs, name, decimals)
    'wer': ('m', 'wer_capped', 'wer', 'WER (points)', 2), 'sim': ('m', 'sim_wavlm', 'all', 'SIM', 3),
    'utmos': ('m', 'utmos', 'all', 'UTMOS', 3), 'dnsmos_ovrl': ('dnsmos', 'OVRL', 'all', 'DNSMOS overall', 3),
    'dnsmos_p808': ('dnsmos', 'P808', 'all', 'DNSMOS P.808', 3), 'ecapa_sim': ('ecapa', 'sim_ecapa', 'all', 'ECAPA SIM', 3),
    'nl_same': ('src', 'sim_wavlm', 'nl_same', 'NL same gender', 3),
    'nl_cross': ('src', 'sim_wavlm', 'nl_cross', 'NL cross gender', 3),
    'src_same': ('src', 'sim_wavlm', 'same', 'SIM_src same gender', 3),
    'src_cross': ('src', 'sim_wavlm', 'cross', 'SIM_src cross gender', 3),
    'ecapa_src_same': ('ecapa_src', 'sim_ecapa', 'same', 'ECAPA SIM_src same gender', 3),
    'ecapa_src_cross': ('ecapa_src', 'sim_ecapa', 'cross', 'ECAPA SIM_src cross gender', 3),
    'hnr': ('guard', 'hnr', 'all', 'HNR (dB)', 1), 'level_db': ('guard', 'rms_db_diff', 'all', 'Level over the source (dB)', 1)}
MAIN = ('wer', 'sim', 'ecapa_sim', 'utmos', 'dnsmos_ovrl', 'dnsmos_p808')
LEAK = ('nl_same', 'nl_cross', 'src_same', 'src_cross', 'ecapa_src_same', 'ecapa_src_cross')
GAP_Q = ('sim', 'utmos', 'dnsmos_ovrl', 'dnsmos_p808', 'src_same', 'src_cross')
PREDICTED = {'id': 'clean', 'quantity': 'src_cross', 'lo': 0.02, 'hi': 0.05}      # PLAN.md R3, A1


# ── inputs ───────────────────────────────────────────────────

def by_run(rows, ids, path, suffix=''):
    """{run: {pair: row}} of the 15 runs; one row without error per pair."""
    out = {n: {} for n in RUNS}
    for r in rows:
        n = r['system'][:len(r['system']) - len(suffix)]
        if n not in out or r['system'] != n + suffix or 'error' in r or r['pair_id'] in out[n]:
            raise SystemExit(f'ERROR: {path}: a row of {r["system"]} on {r["pair_id"]} that is unknown, double or an error')
        out[n][r['pair_id']] = r
    for n, d in out.items():
        if set(d) != set(ids):
            raise SystemExit(f'ERROR: {path}: {n} has {len(d)} pairs, not the {len(ids)} of Dev')
    return out


def load(xr, r1_dir, inp):
    """The rows of the six kinds, {kind: {run: {pair: row}}}, the pairs, the cfgs and the training of the arms. Every file
    of ceai must be the one that the job listed."""
    listed = d6.listed(xr)
    inp(os.path.join(xr, 'xmvc6.sha256'))
    get = lambda rel: inp(os.path.join(xr, rel), listed[rel])  # noqa: E731
    done = open(inp(os.path.join(xr, 'done'))).read().strip()
    if not done.endswith(f'selection sha256 {ax1.RECORD_SHA256}'):
        raise SystemExit(f'ERROR: {xr}/done was not written under the selection record')
    pairs = ax5.jsonl(get('pairs_dev.jsonl'))
    ids = [p['pair_id'] for p in pairs]
    cfgs = {n: json.load(open(get(f'cfg/{n}.json'))) for n in RUNS}
    rows = {k: by_run(ax5.jsonl(get(rel)), ids, rel, suf) for k, rel, suf in (
        ('m', 'metrics/dev_30.jsonl', ''), ('src', 'metrics/dev_30_src.jsonl', '@src'), ('ecapa', 'ecapa/dev_30.jsonl', ''),
        ('ecapa_src', 'ecapa/dev_30_src.jsonl', '@src'), ('guard', 'guard/dev_30.jsonl', ''))}
    dn = []
    for n in RUNS:
        dn += ax5.jsonl(inp(os.path.join(xr, 'dnsmos', f'dev_30_{n}.jsonl')))
    rows['dnsmos'] = by_run(dn, ids, 'dnsmos/')
    r1 = json.load(open(inp(os.path.join(r1_dir, 'args.json'))))
    inp(os.path.join(r1_dir, 'train.log'))
    ref, _ = xr6.history(r1_dir)
    arms = {}
    for a in xr6.ARMS:
        got = json.load(open(get(f'runs/{a}/args.json')))
        get(f'runs/{a}/train.log')
        log, resumed = xr6.history(os.path.join(xr, 'runs', a))
        arms[a] = dict(changed={k: got[k] for k in got if k not in ('out', *xc.OFF) and got[k] != r1[k]}, steps=max(log),
                       resumed=resumed, same_batches=sum(all(log[s][k] == ref[s][k] for k in xr6.SAME) for s in log),
                       logged=len(log), loss=log[max(log)]['loss'], loss_full=ref[max(log)]['loss'],
                       done=open(get(f'{a}.done')).read().strip())
    return pairs, cfgs, rows, arms, done


# ── statistics ───────────────────────────────────────────────

class Dev:
    def __init__(self, pairs, rows, natural):
        self.rows, self.natural = rows, natural
        self.spk = {p['pair_id']: (p['source_speaker'], p['target_speaker']) for p in pairs}
        self.pids = {'all': [p['pair_id'] for p in pairs], 'wer': [p['pair_id'] for p in pairs if p.get('wer_primary')]}
        for g in ('same', 'cross'):
            of = [p for p in pairs if stats.stratum(p['genders']) == g]
            self.pids[g], self.pids[f'nl_{g}'] = [p['pair_id'] for p in of], [p['pair_id'] for p in of if p.get('P')]

    def compare(self, A, B, pids, key):
        d = stats.compare(A, B, pids, self.spk, key, mode=stats.LINKED, worst='max')
        if d['fail_a'] or d['fail_b'] or d['est'] is None or d['n'] != d['n_pairs'] - d['undefined']:
            raise SystemExit(f'ERROR: {key}: {d}')
        return {k: d[k] for k in ax5.KEEP if k in d}

    def level(self, run, q):
        kind, key, pids = Q[q][:3]
        if q.startswith('nl'):
            return self.compare(self.rows[kind][run], self.natural, self.pids[pids], key)
        d = stats.level(self.rows[kind][run], self.pids[pids], self.spk, key, mode=stats.LINKED)
        return {k: d[k] for k in ax5.KEEP if k in d}

    def diff(self, a, b, q):
        kind, key, pids = Q[q][:3]
        return self.compare(self.rows[kind][a], self.rows[kind][b], self.pids[pids], key)

    def gap(self, first, second, q):
        """Difference between two paired differences on the same pairs: each pair gives (a1 - b1) - (a2 - b2)."""
        kind, key, pids = Q[q][:3]
        one = lambda i: {p: {'v': self.rows[kind][DIFFS[i][0]][p][key] - self.rows[kind][DIFFS[i][1]][p][key]}  # noqa: E731
                         for p in self.pids[pids]}
        return self.compare(one(first), one(second), self.pids[pids], 'v')


# ── text ─────────────────────────────────────────────────────

def write_md(R):
    L, D, T = R['levels'], R['differences'], ax5.table
    num = lambda i, q: ax5.num(D[i][q], Q[q][4])  # noqa: E731
    rows = lambda ids, qs: [[f'`{i}`', f'{DIFFS[i][0]} − {DIFFS[i][1]}', *(num(i, q) for q in qs)] for i in ids]  # noqa: E731
    head = lambda qs: ['id', 'difference', *(Q[q][3] for q in qs)]  # noqa: E731
    net = [i for i in DIFFS if i.split('.')[0] not in ('guid', 'temp')]
    other = [i for i in DIFFS if i not in net]
    p = R['predicted']
    o = ['# X-mvc-6: training ablations on Dev (exploratory)', '',
         f'Computed {R["computed"]} by `mvc/analysis/analyze_xmvc6.py`. {R["note"]}', '', NAMES, '', '## Training of the arms', '',
         *T(['arm', 'changed settings', 'steps', 'resumed', "logged steps with R1's batch and learning rate",
             'last training loss', "R1's at that step"],
            [[a, '; '.join(f'{k} {v}' for k, v in x['changed'].items()), str(x['steps']), str(x['resumed']),
              f'{x["same_batches"]} of {x["logged"]}', f'{x["loss"]:.4f}', f'{x["loss_full"]:.4f}']
             for a, x in R['arms'].items()]),
         '## Levels', '', *T(['run', *(Q[q][3] for q in Q)], [[n, *(f'{L[n][q]["est"]:.{Q[q][4]}f}' for q in Q)] for n in RUNS]),
         '## Networks against full, and the pilot against small', '',
         'The differences of `seed1` show how far two training runs of one recipe lie apart here.', '',
         *T(head(MAIN), rows(net, MAIN)), *T(head(LEAK), rows(net, LEAK)),
         f'`PLAN.md` R3 predicted that the cross-gender SIM_src of `clean` is {p["lo"]:.2f} to {p["hi"]:.2f} higher, and does '
         f'not say with which guidance. Measured: {num("clean.ng", "src_cross")} without guidance, '
         f'{num("clean.v1", "src_cross")} with mvc_v1\'s settings.', '',
         '## Guidance, and temperature 0 against 1', '', *T(head(MAIN), rows(other, MAIN)), *T(head(LEAK), rows(other, LEAK)),
         '## Differences between these effects', '',
         *T(['id', 'what differs', *(Q[q][3] for q in GAP_Q)],
            [[f'`{i}`', GAPS[i][2], *(ax5.num(R['gaps'][i][q], 3) for q in GAP_Q)] for i in GAPS]),
         '## Harmonics-to-noise ratio and level', '',
         *T(head(('hnr', 'level_db')), rows(DIFFS, ('hnr', 'level_db'))),
         '## Inputs', '', *(f'- `{os.path.relpath(f, ROOT)}` {h}' for f, h in R['inputs'].items()), '']
    return '\n'.join(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = os.path.join(ROOT, 'paper', 'mimi_vc', 'results')
    ap.add_argument('--xr', default=os.path.join(res, 'xmvc6'))
    ap.add_argument('--r1', default=os.path.join(ROOT, 'paper/mimi_vc/manuscript/03_results/sources_ceai/runs/r1'),
                    help="R1's args.json and train.log")
    ap.add_argument('--controls', default=os.path.join(res, 'r2', 'controls_metrics_src.jsonl'))
    ap.add_argument('--pairs', default=os.path.join(res, 'r1_meta', 'pairs', 'dev.jsonl'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'mvc', 'EXPLORATORY_XMVC6_v1.md'))
    a = ap.parse_args(argv)
    out_json = os.path.splitext(a.out)[0] + '.json'
    for p in (a.out, out_json):
        if os.path.exists(p):
            raise SystemExit(f'ERROR: {p} exists')
    ax1.check_code()
    inp = ax5.Inputs()
    pairs, cfgs, rows, arms, done = load(a.xr, a.r1, inp)
    if pairs != ax5.jsonl(inp(a.pairs)):
        raise SystemExit(f'ERROR: the pairs of X-mvc-6 are not those of {a.pairs}')
    dev = Dev(pairs, rows, {r['pair_id']: r for r in ax5.jsonl(inp(a.controls)) if r['system'] == CTRL})
    R = dict(
        note='Dev only, exploratory: the arms clean and nospk were planned before the tests (PLAN.md R3), their details and '
             'the other runs were fixed after the test results were known. Estimates with 95 % intervals over speakers; one '
             'training run per network; no test, no decision, no adjustment for the number of comparisons, and nothing is '
             'chosen from them.',
        computed=datetime.datetime.now().strftime('%d %b %Y, %H:%M'), job=done, B=stats.B, seed=stats.SEED, mode='linked',
        pairs={q: len(dev.pids[Q[q][2]]) for q in Q}, cfgs=cfgs, arms=arms, predicted=PREDICTED,
        levels={n: {q: dev.level(n, q) for q in Q} for n in RUNS},
        differences={i: {q: dev.diff(x, y, q) for q in Q} for i, (x, y) in DIFFS.items()},
        gaps={i: {q: dev.gap(x, y, q) for q in GAP_Q} for i, (x, y, _) in GAPS.items()}, inputs=inp.sha)
    with open(out_json, 'x') as f:
        json.dump(R, f, indent=1)
    with open(a.out, 'x') as f:
        f.write(write_md(R))
    print(f'wrote {a.out} and {out_json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
