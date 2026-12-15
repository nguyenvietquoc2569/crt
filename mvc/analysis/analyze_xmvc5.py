#!/usr/bin/env python3
"""
Exploratory addition X-mvc-5 (DEVIATIONS_mvc_v1.md, "X-mvc-5"), run on the Mac after its files are copied from ceai and
DNSMOS has scored the runs (dnsmos_xmvc5.py). Dev only. Descriptive: estimates with 95 % CIs, no hypothesis test, no
decision, and nothing is chosen from it.

The 40 runs are SCORED of mvc/jobs/xmvc5_run.py on the 100 pairs of Dev-S100 at 30 s. Reported are
  - the levels of every run;
  - DIFFS, paired differences between two runs: temperature 0 minus 1 and relax minus none for each network and setting,
    the averages of several samples against one sample and against temperature 0, and the other temperatures, numbers of
    steps and the missing speaker vector against mvc_v1;
  - GAPS, the difference between two of these differences on the same pairs, for the predictors of naturalness: whether
    the effect of temperature or relax depends on the network, its training length or the guidance;
  - the latent statistics of the samples (xmvc5_run.latent_stats);
  - the audio and the scores of the runs that repeat an earlier Dev run against that run.
All intervals are stats.py's (frozen, checked by sha256): crossed bootstrap over the 20 Dev speakers, linked because each
is a source and a target, B = 10,000, seed 20260928. WER is capped and over the wer_primary pairs; NL is over the pairs
with a parallel recording, where the natural level cancels in a difference.

Writes --out (.md) and <out stem>.json with the sha256 of every input; refuses to overwrite either.

    /Users/harry/duplex/.venv-stats/bin/python mvc/analysis/analyze_xmvc5.py
"""
import argparse
import datetime
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (HERE, os.path.join(ROOT, 'mvc', 'jobs'), os.path.join(ROOT, 'benchmark')):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze_tests as at  # noqa: E402
import analyze_xmvc1 as ax1  # noqa: E402
import dnsmos_xmvc5 as d5  # noqa: E402
import stats  # noqa: E402
import xmvc5_run as xr5  # noqa: E402

V1, CTRL = 'm200_v1_t0', 'target_copy@src'
NETS, SCORED = tuple(xr5.NETS), xr5.SCORED
NAMES = ("Run names are network, settings and variant. p60: the pilot network after its 60k steps; m20 to m200: mvc_v1's "
         'network after 20k to 200k steps. The two differ in size, training data, batch, learning-rate schedule and the '
         "distribution of the flow time, which these runs cannot tell apart. v1: mvc_v1's settings (CFG 1.0, SNG 1.0, relax "
         "0.15 twice); pl: the pilot's (CFG 0.7, no SNG, no relax). t0 to t1: temperature 0 to 1; t0_norelax: without relax; "
         'n1 to n32: Euler steps (16 elsewhere); nospk: the speaker vectors set to zero; mean2 to mean8: the average of so '
         "many samples at temperature 1, before relax and decoding. m200_v1_t0 is mvc_v1.")

DIFFS = {}                                                        # id: (A, B), the difference is A - B
for _n in NETS:
    DIFFS[f'temp.{_n}_v1'] = (f'{_n}_v1_t0', f'{_n}_v1_t1')
for _n in xr5.PL_NETS:
    DIFFS[f'temp.{_n}_pl'] = (f'{_n}_pl_t0', f'{_n}_pl_t1')
for _n in NETS:
    DIFFS[f'relax.{_n}_v1'] = (f'{_n}_v1_t0', f'{_n}_v1_t0_norelax')
for _m in xr5.MEANS:
    for _k in xr5.KS[1:]:
        DIFFS[f'mean{_k}.{_m}'] = (f'{_m}_mean{_k}', f'{_m}_t1')
    DIFFS[f'mean8_t0.{_m}'] = (f'{_m}_mean8', f'{_m}_t0')
for _k in (*xr5.TEMPS, *(f'n{s}' for s in xr5.STEPS), 'nospk'):
    DIFFS[f'{_k}.m200_v1'] = (f'm200_v1_{_k}', V1)

GAPS = {}                                                         # id: (first, second, what differs)
for _e, _name in (('temp', 'temperature'), ('relax', 'relax')):
    GAPS[f'{_e}.network_v1'] = (f'{_e}.p60_v1', f'{_e}.m200_v1', f'{_name}: pilot network minus mvc_v1\'s, mvc_v1\'s settings')
    GAPS[f'{_e}.network60_v1'] = (f'{_e}.p60_v1', f'{_e}.m60_v1', f'{_name}: the same, both after 60k steps')
    for _k in (20, 60, 100, 150):
        GAPS[f'{_e}.steps{_k}'] = (f'{_e}.m{_k}_v1', f'{_e}.m200_v1', f'{_name}: {_k}k minus 200k steps, mvc_v1\'s network')
GAPS.update({
    'temp.network_pl': ('temp.p60_pl', 'temp.m200_pl', "temperature: pilot network minus mvc_v1's, the pilot's settings"),
    'temp.network60_pl': ('temp.p60_pl', 'temp.m60_pl', 'temperature: the same, both after 60k steps'),
    'temp.settings_p60': ('temp.p60_pl', 'temp.p60_v1', "temperature: the pilot's settings minus mvc_v1's, pilot network"),
    'temp.settings_m200': ('temp.m200_pl', 'temp.m200_v1', "temperature: the same, mvc_v1's network"),
    'temp.both': ('temp.p60_pl', 'temp.m200_v1', 'temperature: the pilot comparison minus the tested system')})

Q = {  # quantity: (rows, key, name, decimals)
    'wer': ('m', 'wer_capped', 'WER (points)', 2), 'sim': ('m', 'sim_wavlm', 'SIM', 3), 'utmos': ('m', 'utmos', 'UTMOS', 3),
    'dnsmos_ovrl': ('dnsmos', 'OVRL', 'DNSMOS overall', 3), 'dnsmos_p808': ('dnsmos', 'P808', 'DNSMOS P.808', 3),
    'ecapa_sim': ('ecapa', 'sim_ecapa', 'ECAPA SIM', 3), 'nl_same': ('src', 'sim_wavlm', 'NL same gender', 3),
    'nl_cross': ('src', 'sim_wavlm', 'NL cross gender', 3), 'hnr': ('guard', 'hnr', 'HNR (dB)', 1),
    'level_db': ('guard', 'rms_db_diff', 'Level over the source (dB)', 1)}
NATURALNESS = ('utmos', 'dnsmos_ovrl', 'dnsmos_p808')
LATENT = {'var_t1': 'variance between samples, temperature 1', 'var_t0': 'variance between samples, temperature 0',
          'dist2': 'squared distance between the two expected outputs', 'time_src': 'variance over time, natural source',
          'time_t1': 'the same, one sample at temperature 1', 'time_mean': 'the same, average of 8 samples',
          'time_t0': 'the same, temperature 0', 'smooth_src': 'frame-to-frame energy, natural source',
          'smooth_t1': 'the same, one sample at temperature 1', 'smooth_mean': 'the same, average of 8 samples',
          'smooth_t0': 'the same, temperature 0'}
KEEP = ('est', 'lo', 'hi', 'se', 'n')


# ── inputs ───────────────────────────────────────────────────

class Inputs:
    def __init__(self):
        self.sha = {}

    def __call__(self, path, want=None):
        if not os.path.exists(path):
            raise SystemExit(f'ERROR: {path} missing')
        self.sha[os.path.abspath(path)] = got = at.sha256(path)
        if want and got != want:
            raise SystemExit(f'ERROR: {path} has sha256 {got}, not {want}')
        return path


def jsonl(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def by_run(rows, ids, path, suffix=''):
    """{run: {pair: row}} of the 40 runs; one row without error per pair."""
    out = {n: {} for n in SCORED}
    for r in rows:
        n = r['system'][:len(r['system']) - len(suffix)] if suffix else r['system']
        if n not in out or not r['system'].endswith(suffix) or 'error' in r or r['pair_id'] in out[n]:
            raise SystemExit(f'ERROR: {path}: a row of {r["system"]} on {r["pair_id"]} that is unknown, double or an error')
        out[n][r['pair_id']] = r
    for n, d in out.items():
        if set(d) != set(ids):
            raise SystemExit(f'ERROR: {path}: {n} has {len(d)} pairs, not the {len(ids)} of Dev-S100')
    return out


def load(xr, inp):
    """The rows of the five kinds, {kind: {run: {pair: row}}}, the pairs in the order of the list, the sample statistics
    and the repeats. Every file of ceai must be the one that the job listed."""
    listed = d5.listed(xr)
    inp(os.path.join(xr, 'xmvc5.sha256'))
    get = lambda rel: inp(os.path.join(xr, rel), listed[rel])  # noqa: E731
    done = open(inp(os.path.join(xr, 'done'))).read().strip()
    if not done.endswith(f'selection sha256 {ax1.RECORD_SHA256}'):
        raise SystemExit(f'ERROR: {xr}/done was not written under the selection record')
    pairs = jsonl(get('pairs_s100.jsonl'))
    ids = [p['pair_id'] for p in pairs]
    cfgs = {n: json.load(open(get(f'cfg/{n}.json'))) for n in SCORED}
    rows = {k: by_run(jsonl(get(rel)), ids, rel, suf) for k, rel, suf in (
        ('m', 'metrics/dev_30.jsonl', ''), ('src', 'metrics/dev_30_src.jsonl', '@src'),
        ('ecapa', 'ecapa/dev_30.jsonl', ''), ('guard', 'guard/dev_30.jsonl', ''))}
    dn = []
    for n in SCORED:
        dn += jsonl(inp(os.path.join(xr, 'dnsmos', f'dev_30_{n}.jsonl')))
    rows['dnsmos'] = by_run(dn, ids, 'dnsmos/')
    lat = {}
    for m in xr5.MEANS:
        s = json.load(open(get(f'samples/{m}.json')))
        if s['samples'] != xr5.K or [p['pair_id'] for p in s['pairs']] != ids:
            raise SystemExit(f'ERROR: samples/{m}.json is not of {xr5.K} samples on the pairs of Dev-S100')
        lat[m] = {p['pair_id']: p for p in s['pairs']}
    same = jsonl(get('same.jsonl')) + [r for m in xr5.MEANS for r in jsonl(get(f'samples/{m}.same.jsonl'))]
    return pairs, cfgs, rows, lat, same, done


# ── statistics ───────────────────────────────────────────────

class Dev:
    def __init__(self, pairs, rows, natural):
        self.rows, self.natural = rows, natural
        self.ids = [p['pair_id'] for p in pairs]
        self.spk = {p['pair_id']: (p['source_speaker'], p['target_speaker']) for p in pairs}
        nl = {g: [p['pair_id'] for p in pairs if p.get('P') and stats.stratum(p['genders']) == g] for g in ('same', 'cross')}
        self.pids = dict({q: self.ids for q in Q}, wer=[p['pair_id'] for p in pairs if p.get('wer_primary')],
                         nl_same=nl['same'], nl_cross=nl['cross'])

    def compare(self, A, B, pids, key):
        d = stats.compare(A, B, pids, self.spk, key, mode=stats.LINKED, worst='max')
        if d['fail_a'] or d['fail_b'] or d['est'] is None or d['n'] != d['n_pairs'] - d['undefined']:
            raise SystemExit(f'ERROR: {key}: {d}')
        return d

    def level(self, run, q):
        kind, key = Q[q][:2]
        if q.startswith('nl'):
            return {k: v for k, v in self.compare(self.rows['src'][run], self.natural, self.pids[q], key).items() if k in KEEP}
        d = stats.level(self.rows[kind][run], self.pids[q], self.spk, key, mode=stats.LINKED)
        return {k: d[k] for k in KEEP if k in d}

    def diff(self, a, b, q):
        kind, key = Q[q][:2]
        d = self.compare(self.rows[kind][a], self.rows[kind][b], self.pids[q], key)
        return {k: d[k] for k in KEEP if k in d}

    def gap(self, first, second, q):
        """Difference between two paired differences on the same pairs: each pair gives (a1 - b1) - (a2 - b2)."""
        kind, key = Q[q][:2]
        one = lambda i: {p: {'v': self.rows[kind][DIFFS[i][0]][p][key] - self.rows[kind][DIFFS[i][1]][p][key]}  # noqa: E731
                         for p in self.pids[q]}
        d = self.compare(one(first), one(second), self.pids[q], 'v')
        return {k: d[k] for k in KEEP if k in d}

    def latent(self, per_pair):
        out = {}
        for k in LATENT:
            d = stats.level(per_pair, self.ids, self.spk, k, mode=stats.LINKED)
            out[k] = {x: d[x] for x in KEEP if x in d}
        return out


def repeats(rows, ids, old, same):
    """Per run that repeats an earlier Dev run: the audio counts of the job, and the scores of the two."""
    out = {}
    audio = {os.path.basename(os.path.dirname(r['new'])): r for r in same}
    for n, (name, M, S) in old.items():
        new = rows['m'][n], rows['src'][n]
        d = lambda a, b, k: max(abs(a[p][k] - b[p][k]) for p in ids)  # noqa: E731
        out[n] = dict(earlier=name, pairs=audio[n]['pairs'], identical_audio=audio[n]['identical'],
                      min_snr_db=audio[n]['min_snr_db'], max_diff_sim=d(new[0], M, 'sim_wavlm'),
                      max_diff_utmos=d(new[0], M, 'utmos'), max_diff_sim_src=d(new[1], S, 'sim_wavlm'),
                      pairs_other_wer=sum(new[0][p].get(stats.WER_KEY) != M[p].get(stats.WER_KEY) for p in ids),
                      utmos=sum(M[p]['utmos'] for p in ids) / len(ids))
    return out


# ── text ─────────────────────────────────────────────────────

def num(d, nd):
    return f'{d["est"]:+.{nd}f} [{d["lo"]:+.{nd}f}, {d["hi"]:+.{nd}f}]'


def table(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head), *('| ' + ' | '.join(r) + ' |' for r in rows), '']


def diff_rows(D, ids, qs):
    return [[f'`{i}`', f'{DIFFS[i][0]} − {DIFFS[i][1]}', *(num(D[i][q], Q[q][3]) for q in qs)] for i in ids]


def write_md(R):
    L, D = R['levels'], R['differences']
    names = lambda p: [i for i in DIFFS if i.split('.')[0] in p]  # noqa: E731
    show = ('utmos', 'dnsmos_ovrl', 'dnsmos_p808', 'wer', 'sim', 'ecapa_sim')
    o = ['# X-mvc-5: start noise and relax by network, training length and guidance (Dev-S100, exploratory)', '',
         f'Computed {R["computed"]} by `mvc/analysis/analyze_xmvc5.py`. {R["note"]}', '', NAMES, '',
         '## Runs that repeat an earlier Dev run', '',
         *table(['run', 'earlier run', 'identical audio', 'smallest SNR of the others (dB)', 'largest difference in UTMOS',
                 'in SIM', 'in SIM_src', 'pairs with another WER'],
                [[n, r['earlier'], f'{r["identical_audio"]} of {r["pairs"]}',
                  '–' if r['min_snr_db'] is None else f'{r["min_snr_db"]}', f'{r["max_diff_utmos"]:.4f}',
                  f'{r["max_diff_sim"]:.4f}', f'{r["max_diff_sim_src"]:.4f}', str(r['pairs_other_wer'])]
                 for n, r in R['repeats'].items()]),
         'Averages of one sample against the plain runs: ' + '; '.join(
             f'{os.path.basename(os.path.dirname(r["new"]))} {r["identical"]} of {r["pairs"]} identical' for r in R['sample_audio'])
         + '.', '', '## Levels', '',
         *table(['run', *(Q[q][2] for q in Q)], [[n, *(f'{L[n][q]["est"]:.{Q[q][3]}f}' for q in Q)] for n in SCORED]),
         '## Temperature 0 minus temperature 1', '',
         *table(['id', 'difference', *(Q[q][2] for q in show)], diff_rows(D, names(('temp',)), show)),
         'The same comparison with mvc_v1\'s network and settings on the test sets (X-mvc-2, sign turned): '
         + '; '.join(f'{s}: UTMOS {num(x["utmos"], 3)}, DNSMOS overall {num(x["dnsmos_ovrl"], 3)}' for s, x in R['test_sets']['temp'].items())
         + '.', '', '## Relax minus none', '',
         *table(['id', 'difference', *(Q[q][2] for q in show)], diff_rows(D, names(('relax',)), show)),
         'On the test sets (X-mvc-2, sign turned): '
         + '; '.join(f'{s}: UTMOS {num(x["utmos"], 3)}, DNSMOS overall {num(x["dnsmos_ovrl"], 3)}' for s, x in R['test_sets']['relax'].items())
         + '.', '', '## Differences between these effects', '',
         *table(['id', 'what differs', *(Q[q][2] for q in NATURALNESS)],
                [[f'`{i}`', GAPS[i][2], *(num(R['gaps'][i][q], 3) for q in NATURALNESS)] for i in GAPS]),
         '## Averages of several samples at temperature 1', '',
         *table(['id', 'difference', *(Q[q][2] for q in show)],
                diff_rows(D, names(('mean2', 'mean4', 'mean8', 'mean8_t0')), show)),
         *table(['latent statistic (standardised)', *R['latent']],
                [[f'`{k}`, {LATENT[k]}', *(f'{x[k]["est"]:.4f} [{x[k]["lo"]:.4f}, {x[k]["hi"]:.4f}]' for x in R['latent'].values())]
                 for k in LATENT]),
         '; '.join(f'{m}: the expected output at temperature 0 lies {r["distance"]:.3f} from that at temperature 1, where '
                   f'the samples spread by {r["sd_t1"]:.3f} (temperature 0: {r["sd_t0"]:.3f})' for m, r in R['latent_sd'].items())
         + ' (root mean squares per latent dimension).', '', '## Other inference settings of mvc_v1', '',
         *table(['id', 'difference', *(Q[q][2] for q in show)],
                diff_rows(D, [i for i in DIFFS if i.split('.')[0] in (*xr5.TEMPS, *(f'n{s}' for s in xr5.STEPS), 'nospk')], show)),
         '## Leakage, harmonics-to-noise ratio and level', '',
         *table(['id', 'difference', 'NL same gender', 'NL cross gender', 'HNR (dB)', 'Level (dB)'],
                diff_rows(D, list(DIFFS), ('nl_same', 'nl_cross', 'hnr', 'level_db'))),
         '## Inputs', '', *(f'- `{os.path.relpath(p, ROOT)}` {h}' for p, h in R['inputs'].items()), '']
    return '\n'.join(o)


def test_sets(path):
    """X-mvc-2's differences variant - mvc_v1 with the sign turned, so that they read as the effects here."""
    X = json.load(open(path))
    turn = lambda d: dict(est=-d['est'], lo=-d['hi'], hi=-d['lo'])  # noqa: E731
    out = {'temp': {}, 'relax': {}}
    for s in ('vctk2k', 'ltc2k'):
        for e, v in (('temp', 'mvc_v1_temp1'), ('relax', 'mvc_v1_norelax')):
            out[e][s] = {q: turn(pick(X, s, v, q)) for q in ('utmos', 'dnsmos_ovrl')}
    return out


def pick(X, s, variant, q):
    """The difference of X-mvc-2 for one set, variant and quantity."""
    hit = [d for d in X['sets'][s]['differences'] if d['id'] == f'X2-{s}-{variant}-{q}']
    if len(hit) != 1 or hit[0]['sys_a'] != variant or hit[0]['sys_b'] != 'mvc_v1':
        raise SystemExit(f'ERROR: {len(hit)} differences of {variant} on {s} in {q}')
    return hit[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = os.path.join(ROOT, 'paper', 'mimi_vc', 'results')
    ap.add_argument('--xr', default=os.path.join(res, 'xmvc5'))
    ap.add_argument('--dev_eval', default=os.path.join(res, 'dev_eval'), help='the earlier Dev runs')
    ap.add_argument('--controls', default=os.path.join(res, 'r2', 'controls_metrics_src.jsonl'))
    ap.add_argument('--pairs', default=os.path.join(res, 'r1_meta', 'pairs', 'dev.jsonl'))
    ap.add_argument('--xmvc2', default=os.path.join(ROOT, 'mvc', 'EXPLORATORY_XMVC2_v1.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'mvc', 'EXPLORATORY_XMVC5_v1.md'))
    a = ap.parse_args(argv)
    out_json = os.path.splitext(a.out)[0] + '.json'
    for p in (a.out, out_json):
        if os.path.exists(p):
            raise SystemExit(f'ERROR: {p} exists')
    ax1.check_code()
    inp = Inputs()
    pairs, cfgs, rows, lat, same, done = load(a.xr, inp)
    full = {p['pair_id']: p for p in jsonl(inp(a.pairs))}
    if any(full.get(p['pair_id']) != p for p in pairs):
        raise SystemExit(f'ERROR: the pairs of X-mvc-5 are not rows of {a.pairs}')
    natural = {r['pair_id']: r for r in jsonl(inp(a.controls)) if r['system'] == CTRL}
    old = {}
    for n, name in xr5.STORED.items():
        sets = [{r['pair_id']: r for r in jsonl(inp(os.path.join(a.dev_eval, name, 'metrics', f'dev_30{k}.jsonl')))} for k in ('', '_src')]
        old[n] = (name, *sets)
    dev = Dev(pairs, rows, natural)
    latent = {m: dev.latent(lat[m]) for m in lat}
    R = dict(
        note='Dev only, exploratory, decided after the test results were known. Estimates with 95 % intervals; no test, no '
             'decision, no adjustment for the number of comparisons, and no setting is chosen from them.',
        computed=datetime.datetime.now().strftime('%d %b %Y, %H:%M'), job=done, B=stats.B, seed=stats.SEED, mode='linked',
        pairs={q: len(v) for q, v in dev.pids.items()}, cfgs=cfgs,
        repeats=repeats(rows, dev.ids, old, same[:len(xr5.STORED)]), sample_audio=same[len(xr5.STORED):],
        levels={n: {q: dev.level(n, q) for q in Q} for n in SCORED},
        differences={i: {q: dev.diff(x, y, q) for q in Q} for i, (x, y) in DIFFS.items()},
        gaps={i: {q: dev.gap(x, y, q) for q in NATURALNESS} for i, (x, y, _) in GAPS.items()},
        latent=latent,
        latent_sd={m: dict(sd_t1=math.sqrt(x['var_t1']['est']), sd_t0=math.sqrt(x['var_t0']['est']),
                           distance=math.sqrt(max(0.0, x['dist2']['est']))) for m, x in latent.items()},
        test_sets=test_sets(inp(a.xmvc2)), inputs=inp.sha)
    with open(out_json, 'x') as f:
        json.dump(R, f, indent=1)
    with open(a.out, 'x') as f:
        f.write(write_md(R))
    print(f'wrote {a.out} and {out_json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
