#!/usr/bin/env python3
"""
Checks made while the paper draft was reviewed (DEVIATIONS_mvc_v1.md, "Checks made during the review of the paper";
16 Dec 2026, after T1). CPU only. Descriptive: no new hypothesis, and no decision of TEST_RESULTS_mvc_v1 is changed.
They are computed from the rows that the T1 analysis and X-mvc-1 read (same sha256), with the functions of stats.py,
analyze_tests.py and analyze_mvc.py, checked by sha256:
  - seeds: every decision of H1, S, NI, RB, RBN, Q, NL and L again with --seeds other bootstrap seeds (1, 2, ...), and
    the p-values from the replicates of all these seeds together;
  - third_model: the third speaker model of the plan, Resemblyzer (SECS, §3.1, §5.7): mvc_v1 minus every other system in
    similarity to the target and, per stratum, to the source, and NL with it. T1 gives its levels only;
  - further: the other descriptive metrics of §5.7 (character error rate, uncapped WER, WER with Whisper-base, dB-MCD and
    F0 metrics against the parallel recording, acoustic guards), mvc_v1 minus every other system;
  - nl_by_length: the natural-level leakage (§3.3) with 3, 30 and 180 s of reference, the change against 30 s, and the
    share of outputs closer to the source than to the target (M9 > 0) at each length;
  - unpaired_nl: the NL without pairing (analyze_mvc.unpaired_nl), which §3.3 wants beside every NL, of every system at
    each length (T1 has it for mvc_v1 at 30 s only) and of X-mvc-1's network;
  - parallel_gap: how much higher SIM_src is on the VCTK-2k pairs with a parallel recording of the target;
  - nl_sentences: the standard error of NL when the bootstrap draws the sentences too;
  - agreement: the agreement of the speaker models, two at a time, as §6.1 measures it for WavLM-SV and ECAPA, with and
    without FAISS, which the paper does not report;
  - over_cap: where the cap of §3.2 acts (errors above the number of reference words).
Writes --out (.json) with the sha256 of every input; refuses to overwrite it.

    /Users/harry/duplex/.venv-stats/bin/python mvc/analysis/review_checks.py
"""
import argparse
import contextlib
import datetime
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import analyze_xmvc1 as ax1  # noqa: E402  (puts benchmark/ on sys.path)
import analyze_mvc as am  # noqa: E402
import analyze_tests as at  # noqa: E402
import stats  # noqa: E402

MVC, CRT, SRC, SETS, COPY_P = am.MVC, am.CRT, am.SRC, am.SETS, 'target_copy'
OTHERS = (CRT,) + am.BASELINES
BUDGETS = (3, 30, 180)
WAVLM, SECS = 'sim_wavlm', 'secs_resemblyzer'
FURTHER = {   # name: (metric of stats.compare, pairs, WER key)
    'cer': ('cer_capped', 'wer', stats.WER_KEY), 'wer_uncapped': ('wer', 'wer', stats.WER_KEY),
    'wer_base': ('wer_capped', 'wer', 'wer_base'), 'mcd': ('mcd_db', 'par', None), 'lf0': ('lf0_rmse', 'par', None),
    'vuv': ('vuv_err', 'par', None), 'f0pcc_parallel': ('f0_pcc', 'par', None)}
GUARDS = ('hnr', 'voiced_kept', 'f0_pcc', 'st_sd_ratio', 'rms_db_diff')
X1 = ax1.X


# ── inputs ───────────────────────────────────────────────────

def load(mr, v1, xr):
    """The T1 rows as analyze_mvc.main loads them (metrics at 3, 30 and 180 s, ECAPA and acoustic guards at 30 s) and
    X-mvc-1's VCTK-2k rows. Returns {'m', 'ecapa', 'guard', 'x1'}, the inputs of T1 and those of X-mvc-1."""
    pp = {'vctk2k': os.path.join(v1, 'pairs', 'vctk2k.jsonl'), 'ltc2k': os.path.join(v1, 'pairs', 'ltc2k.jsonl'),
          'source_e': os.path.join(v1, 'pairs', 'vctk2k_source_E.json')}
    pairs = {s: at.read_pairs(pp[s]) for s in SETS}
    src_e = {k for k, v in json.load(open(pp['source_e'])).items() if (v or {}).get('paths')}
    inputs = [{'path': p, 'sha256': at.sha256(p)} for p in pp.values()]
    out = {'m': {}, 'ecapa': {}, 'guard': {}}
    for s in SETS:
        main = ax1.PART[s]
        J, ins = at.load_set(os.path.join(v1, 'm'), s, [(main, 30), ('t3', 3), ('t3', 180), ('t4', 30), ('t4', 3),
                                                        ('t4', 180)], pairs[s])
        X, i2 = at.load_set(os.path.join(v1, 'x1'), s, [('m', 3)], pairs[s])
        M, i3 = at.load_set(os.path.join(mr, 'm'), s, [(main, 30), ('t3', 3), ('t3', 180)], pairs[s])
        out['m'][s] = am.make_set(s, pairs[s], am.merge([('journal job M', J), ('journal job X1', X), ('T1', M)],
                                                        whole=True), src_e)
        E, i4 = am.load_ecapa([('journal X2', os.path.join(v1, 'x2', 'ecapa'), None),
                               ('T1', os.path.join(mr, 'x2', 'ecapa'), am.MVC_SYSTEMS)], s, pairs[s])
        out['ecapa'][s] = am.make_set(s, pairs[s], E, src_e, keep=am.ECAPA_SYSTEMS)
        G, i5 = am.load_glob(os.path.join(mr, 'guard'), s, pairs[s], 'guard')
        out['guard'][s] = am.make_set(s, pairs[s], G, src_e, keep=am.GUARD_SYSTEMS)
        inputs += ins + i2 + i3 + i4 + i5
    sets, _, _, _, xin, tin = ax1.load(xr, mr, v1, pairs, src_e)
    out['x1'] = sets['vctk2k']
    return out, inputs + tin, xin


# ── seeds ────────────────────────────────────────────────────

@contextlib.contextmanager
def bootstrap_seed(seed):
    """stats.bootstrap with another default seed; every caller in stats.py and analyze_mvc.py uses the default."""
    den, B, old = stats.bootstrap.__defaults__
    stats.bootstrap.__defaults__ = (den, B, seed)
    try:
        yield
    finally:
        stats.bootstrap.__defaults__ = (den, B, old)


def decisions(sets):
    """{id: (p-value or None, rejected)} of the 72 decisions of §5: H1, S, RB and Q (two-sided p), NI (one-sided p),
    each after Holm; RBN per set, NL and L by their interval."""
    fams = am.build_families(sets)
    out = {h['id']: (h['p_ni'] if k == 'NI' else h['p'], bool(h['reject']))
           for k, f in fams.items() for h in f['hypotheses']}
    out.update({f'{r["id"]}-{r["set"]}': (None, bool(r['passes'])) for r in am.rbn(fams['RB'])})
    out.update({r['id']: (None, bool(r['rejects'])) for r in am.nl_family(sets['vctk2k'], beside=False)['strata'].values()})
    out.update({k: (None, bool(r['rejects'])) for k, r in am.family_l(sets)['strata'].items()})
    return out


def with_seed(sets, seed):
    with bootstrap_seed(seed):
        return decisions(sets)


def pooled_p(ps, two_sided, B=stats.B):
    """The p-value of §5.2 from the replicates of all seeds together. Each p holds its count: p_NI = (1 + c) / (B + 1)
    and, two-sided, p = 2 (1 + c) / (B + 1), where c counts the replicates on the smaller side."""
    k = 2 if two_sided else 1
    c = sum(round(p * (B + 1) / k) - 1 for p in ps)
    return min(1.0, k * (1 + c) / (len(ps) * B + 1))


def seed_table(main, runs):
    """Per decision: the p-value and the decision with the plan's seed, the share of the other seeds that reject, and
    the range, mean and pooled value of their p-values."""
    out = {}
    for i, (p, rej) in main.items():
        row = {'p': p, 'rejected': rej, 'share_rejected': float(np.mean([r[i][1] for r in runs]))}
        if p is not None:
            ps = [r[i][0] for r in runs]
            row.update(p_min=min(ps), p_max=max(ps), p_mean=float(np.mean(ps)),
                       p_pooled=pooled_p(ps, not i.startswith('NI-')), B_pooled=len(ps) * stats.B)
        out[i] = row
    return out


# ── leakage ──────────────────────────────────────────────────

def at_budget(ts, b, systems):
    """A TestSet whose rows are those of the systems at b s, with target_copy's at 30 s (it has no reference length)."""
    R = {k: v for k, v in ts.R.get(b, {}).items() if k.split('@')[0] in systems}
    R.update({k: ts.rows(k) for k in (COPY_P, COPY_P + SRC)})
    out = at.TestSet(ts.name, ts.pairs, {30: R}, ts.src_e)
    out.shortfall = getattr(ts, 'shortfall', set())
    return out


def keep(res):
    return {k: res.get(k) for k in ('est', 'lo', 'hi', 'se', 'n')}


def length_pids(ts, g, b):
    """A stratum's pairs for SIM_src and M9; at 180 s on LTC-2k without the pairs whose reference falls short (§5.1)."""
    return [k for k in am.src_pids(ts, g) if not (b == 180 and k in ts.shortfall)]


def nl_by_length(sets):
    v = sets['vctk2k']
    out = {'nl': {}, 'change': {}, 'share': {}}
    for b in BUDGETS:
        for x in (MVC,) + OTHERS:
            if not v.has(x + SRC, b):
                continue
            fam = am.nl_family(at_budget(v, b, (x,)), x=x, beside=False)['strata']
            out['nl'].setdefault(x, {})[str(b)] = {g: keep(r) for g, r in fam.items()}
    for b in (3, 180):
        out['change'][str(b)] = {g: keep(stats.compare(v.rows(MVC + SRC, b), v.rows(MVC + SRC), am.nl_pairs(v, g)[0],
                                                       v.spk, 'sim_wavlm', mode=v.mode)) for g in stats.STRATA}
    for s in SETS:
        for b in BUDGETS:
            m9 = sets[s].m9_rows(MVC, b)
            out['share'].setdefault(s, {})[str(b)] = {g: at.share_pos(m9, length_pids(sets[s], g, b))
                                                      for g in stats.STRATA}
    return out


def unpaired_nl(v, x1):
    out = {x: {str(b): {g: am.unpaired_nl(at_budget(v, b, (x,)), x, g) for g in stats.STRATA}
               for b in BUDGETS if v.has(x + SRC, b)} for x in (MVC,) + OTHERS}
    out[X1] = {'30': {g: am.unpaired_nl(x1, X1, g) for g in stats.STRATA}}
    return out


def parallel_gap(v):
    """Mean SIM_src over the pairs with a parallel recording minus that over the others, all strata and each."""
    out = {}
    for x in (MVC,) + OTHERS:
        R = v.rows(x + SRC)
        def mean(g, with_p):
            return float(np.mean([R[p['pair_id']]['sim_wavlm'] for p in v.pairs if bool(p.get('P')) == with_p
                                  and (g is None or stats.stratum(p['genders']) == g)]))
        out[x] = {g or 'all': mean(g, True) - mean(g, False) for g in (None,) + tuple(stats.STRATA)}
    return out


def nl_sentences(v, x=MVC, B=stats.B, seed=stats.SEED):
    """SE and interval of NL from a bootstrap that draws source speakers, target speakers and sentences (the parallel
    recordings read few sentences), beside the same bootstrap without the third draw."""
    info, out = v.info, {}
    for g in stats.STRATA:
        pids = am.nl_pairs(v, g)[0]
        ok, (a, b), _, _ = stats.collect([v.rows(x + SRC), v.rows(COPY_P + SRC)], pids, 'sim_wavlm')
        d = a[:, 0] - b[:, 0]
        labels = [[v.spk[k][0] for k in ok], [v.spk[k][1] for k in ok], [info[k]['shared_sentence_id'] for k in ok]]
        ids = [np.unique(x, return_inverse=True) for x in labels]
        rng = np.random.default_rng(seed)
        c = [stats._counts(rng.integers(0, len(u), (B, len(u))), len(u))[:, i] for u, i in ids]
        two = c[0] * c[1]
        row = {'est': float(d.mean()), 'n': len(ok), 'n_sentences': len(ids[2][0])}
        for name, w in (('speakers', two), ('speakers_sentences', two * c[2])):
            t = w.sum(1)
            reps = (w @ d)[t > 0] / t[t > 0]
            row[name] = {'se': float(np.std(reps, ddof=1)), 'lo': float(np.percentile(reps, 2.5)),
                         'hi': float(np.percentile(reps, 97.5)), 'empty': int((t == 0).sum())}
        row['se_ratio'] = row['speakers_sentences']['se'] / row['speakers']['se']
        out[g] = row
    return out


# ── further models and metrics ───────────────────────────────

def third_model(sets):
    """§5.7's SECS and SECS_src as paired differences, mvc_v1 minus each other system, and NL (§3.3) with SECS."""
    out = {'target': {}, 'source': {}, 'nl': {}}
    for s in SETS:
        ts = sets[s]
        for x in OTHERS:
            out['target'].setdefault(s, {})[x] = keep(stats.compare(ts.rows(MVC), ts.rows(x), ts.subset('all'), ts.spk,
                                                                    SECS, mode=ts.mode))
            out['source'].setdefault(s, {})[x] = {
                g: keep(stats.compare(ts.rows(MVC + SRC), ts.rows(x + SRC), am.src_pids(ts, g), ts.spk, SECS,
                                      mode=ts.mode)) for g in stats.STRATA}
    v = sets['vctk2k']
    for x in (MVC,) + OTHERS:
        out['nl'][x] = {g: keep(r) for g, r in am.nl_family(v, x=x, key=SECS, beside=False)['strata'].items()}
    return out


def further(sets, gsets):
    """The other descriptive metrics at 30 s, mvc_v1 minus each other system (the guards over all pairs)."""
    out = {}
    for s in SETS:
        ts, gs = sets[s], gsets[s]
        for q, (metric, pairs, key) in FURTHER.items():
            pids = ts.subset(pairs)
            if pids:
                out.setdefault(s, {})[q] = {x: keep(stats.compare(ts.rows(MVC), ts.rows(x), pids, ts.spk, metric,
                                                                  mode=ts.mode, wer_key=key or stats.WER_KEY))
                                            for x in OTHERS}
        for q in GUARDS:
            out[s]['guard_' + q] = {x: keep(stats.compare(gs.rows(MVC), gs.rows(x), gs.subset('all'), gs.spk, q,
                                                          mode=gs.mode)) for x in OTHERS}
    return out


def ranks(x):
    """Ranks with ties at their mean, as scipy.stats.rankdata."""
    _, inv, n = np.unique(np.asarray(x, float), return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[inv]


def agreement(ta, ka, tb, kb, systems):
    """analyze_mvc.agreement without scipy, for any two models: Spearman over all (pair, system) values that both have,
    and Kendall over the system means. (ta, ka) and (tb, kb) are a TestSet and the key of its rows."""
    xs, ys, means = [], [], []
    for n in systems:
        ra, rb = ta.rows(n), tb.rows(n)
        both = [k for k in rb if k in ra and not stats.failed(ra[k]) and not stats.failed(rb[k])
                and stats._value(ra[k], ka) and stats._value(rb[k], kb)]
        if not both:
            continue
        a, b = [ra[k][ka] for k in both], [rb[k][kb] for k in both]
        xs += a
        ys += b
        means.append((np.mean(a), np.mean(b)))
    s = [np.sign((a[0] - b[0]) * (a[1] - b[1])) for i, a in enumerate(means) for b in means[:i]]
    return {'spearman': float(np.corrcoef(ranks(xs), ranks(ys))[0, 1]), 'kendall': float(np.mean(s)),
            'n_values': len(xs), 'n_systems': len(means)}


def agreements(sets, esets):
    no_faiss = tuple(x for x in am.ECAPA_SYSTEMS if x != 'faiss')
    out = {}
    for s in SETS:
        w, e = sets[s], esets[s]
        for name, args in (('wavlm_ecapa', (w, WAVLM, e, am.ECAPA_KEY)), ('wavlm_resemblyzer', (w, WAVLM, w, SECS)),
                           ('ecapa_resemblyzer', (e, am.ECAPA_KEY, w, SECS))):
            out.setdefault(s, {})[name] = {'with_faiss': agreement(*args, am.ECAPA_SYSTEMS),
                                           'without_faiss': agreement(*args, no_faiss)}
    return out


def over_cap(sets):
    """Per system at 30 s: the pairs whose errors exceed their reference words, the source recordings of these pairs,
    the errors above the cap, and what they add to the corpus WER in points."""
    out = {}
    for s in SETS:
        ts = sets[s]
        pids = ts.subset('wer')
        for x in (MVC,) + OTHERS + ('source_copy',):
            if not ts.has(x):
                continue
            e = {k: ts.rows(x)[k][stats.WER_KEY] for k in pids}
            excess = {k: r['S'] + r['D'] + r['I'] - r['N'] for k, r in e.items()}
            bad = {k: v for k, v in excess.items() if v > 0}
            out.setdefault(s, {})[x] = {'pairs': len(bad), 'sources': sorted({ts.info[k]['source_utt'] for k in bad}),
                                        'errors': sum(bad.values()),
                                        'points': 100.0 * sum(bad.values()) / sum(r['N'] for r in e.values())}
    return out


# ── main ─────────────────────────────────────────────────────

def check_t1(res, t1):
    """What T1 gives too must come out the same: the 72 decisions and their p-values, the NL of the other systems, the
    shares at 30 s and the agreement with FAISS."""
    bad = []

    def same(what, a, b):
        if a is None or b is None or abs(a - b) > 1e-9:
            bad.append(f'{what}: {a} here, {b} in T1')
    for k, f in t1['families'].items():
        for h in f['hypotheses']:
            p, rej = res['main'][h['id']]
            same(h['id'], p, h['p_ni'] if k == 'NI' else h['p'])
            if rej != bool(h['reject']):
                bad.append(f'{h["id"]}: rejected {rej} here, {h["reject"]} in T1')
    for fam in ('nl', 'l'):
        for r in t1[fam]['strata'].values():
            if res['main'][r['id']][1] != bool(r['rejects']):
                bad.append(f'{r["id"]}: another decision in T1')
    for r in t1['rbn']:
        if res['main'][f'{r["id"]}-{r["set"]}'][1] != bool(r['passes']):
            bad.append(f'{r["id"]} {r["set"]}: another decision in T1')
    for x, strata in t1['nl_reference'].items():
        for g, r in (strata.get('strata') or strata).items():
            for q in ('est', 'lo', 'hi'):
                same(f'NL {x} {g} {q}', res['nl_by_length']['nl'][x]['30'][g][q], r[q])
    for g, r in t1['nl']['strata'].items():
        for q in ('est', 'lo', 'hi'):
            same(f'NL {g} {q}', res['nl_by_length']['nl'][MVC]['30'][g][q], r[q])
            same(f'unpaired NL {g} {q}', res['unpaired_nl'][MVC]['30'][g][q], r['summarize_value'][q])
    for r in t1['src_m9_strata']:
        same(f'share {r["set"]} {r["stratum"]}', res['nl_by_length']['share'][r['set']]['30'][r['stratum']]['share'],
             r['share_d_pos'][MVC]['share'])
    for s in SETS:
        a, b = t1['ecapa']['agreement'][s], res['agreement'][s]['wavlm_ecapa']['with_faiss']
        same(f'Spearman {s}', b['spearman'], a['spearman_rho'])
        same(f'Kendall {s}', b['kendall'], a['kendall_tau_means'])
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--mr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results'))
    ap.add_argument('--v1', default=os.path.join(ROOT, 'paper', 'journal_extension', 'results', 'v1'))
    ap.add_argument('--xr', default=os.path.join(ROOT, 'paper', 'mimi_vc', 'results', 'xmvc1'))
    ap.add_argument('--t1', default=os.path.join(ROOT, 'mvc', 'TEST_RESULTS_mvc_v1.json'))
    ap.add_argument('--x1', default=os.path.join(ROOT, 'mvc', 'EXPLORATORY_XMVC1_v1.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'mvc', 'REVIEW_CHECKS_mvc_v1.json'))
    ap.add_argument('--seeds', type=int, default=400)
    a = ap.parse_args(argv)
    frozen, am_sha = ax1.check_code()
    if os.path.exists(a.out):
        raise SystemExit(f'ERROR: {a.out} exists: an earlier output is never overwritten; give a new --out')
    D, tin, xin = load(a.mr, a.v1, a.xr)
    ax1.check_t1_inputs(a.t1, tin)
    x1 = json.load(open(a.x1))
    known = {i['sha256'] for group in x1['inputs'].values() for i in group}
    if any(i['sha256'] not in known for i in xin):
        raise SystemExit(f'ERROR: the X-mvc-1 rows are not those {a.x1} analysed')
    sets = D['m']
    res = {'main': decisions(sets), 'nl_by_length': nl_by_length(sets), 'unpaired_nl': unpaired_nl(sets['vctk2k'], D['x1']),
           'parallel_gap': parallel_gap(sets['vctk2k']), 'nl_sentences': nl_sentences(sets['vctk2k']),
           'third_model': third_model(sets), 'further': further(sets, D['guard']),
           'agreement': agreements(sets, D['ecapa']), 'over_cap': over_cap(sets)}
    t1 = json.load(open(a.t1))
    bad = check_t1(res, t1)
    if bad:
        raise SystemExit('ERROR: not the numbers of T1: ' + '; '.join(bad[:10]))
    runs = [with_seed(sets, seed) for seed in range(1, a.seeds + 1)]     # about 1.5 s each
    res['seeds'] = {'seeds': f'1 to {a.seeds}', 'B': stats.B, 'decisions': seed_table(res.pop('main'), runs),
                    'redraws_t1': max(h.get('redraws') or 0 for f in t1['families'].values() for h in f['hypotheses'])}
    res['seeds']['stable'] = sum(r['share_rejected'] == float(r['rejected']) for r in res['seeds']['decisions'].values())
    rel = [{'path': os.path.relpath(i['path'], ROOT), 'sha256': i['sha256']} for i in tin + xin]
    res.update(written=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
               script_sha256=at.sha256(os.path.abspath(__file__)), analyze_mvc_sha256=am_sha, frozen=frozen,
               inputs=list({i['path']: i for i in rel}.values()))
    with open(a.out, 'w') as fo:
        json.dump(res, fo, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ('inputs', 'seeds')}, indent=1, default=float))
    print('decisions not the same with every seed:')
    for i, r in res['seeds']['decisions'].items():
        if r['share_rejected'] != float(r['rejected']):
            print(' ', i, r)
    print(res['seeds']['stable'], 'of', len(res['seeds']['decisions']), 'decisions are the same with every seed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
