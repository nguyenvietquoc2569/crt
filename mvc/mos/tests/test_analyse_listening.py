"""Tests of mvc/mos/analyse_listening.py on simulated raters of a key made by build_stimuli.trials() (no audio, no real
rating): every screening rule of §8 at and next to its threshold, the estimand and the stratified bootstrap of §9.1
against a direct computation on unequal halves, replicates that are exactly 0, Holm over 2 and the 8-per-half rule, the
mixed model's Wald interval against statsmodels, the sensitivity variants of §9.4, the coverage ratio, the agreement
statistics against scipy, the breakdown by access route (one with raters in one half only), the sentences of §15, the
refusals (duplicate rater, both halves, unknown trial, incomplete or foreign exports, an export before the close, files
that do not belong together, a second run), what the screening mode prints, a complete run from files to the report with
the numbers of its tables, what the published files must not tell about a rater, get_export.sh, and the commands of
README.md."""
import csv
import hashlib
import io
import json
import os
import random
import re
import shlex
import subprocess
import sys
import tarfile
from contextlib import redirect_stdout
from datetime import timedelta
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyse_listening as al  # noqa: E402
import build_stimuli as bs  # noqa: E402

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')

DESIGN = json.loads((Path(__file__).resolve().parents[1] / 'design_mvc_v1.json').read_text())
MEAN = {'mos': {'nat': 4.6, 'mvc_v1': 3.9, 'crtal': 2.4, 'seedvc': 3.8, 'knnvc': 3.6},
        'smos': {'nat': 4.6, 'mvc_v1': 3.2, 'crtal': 1.7, 'seedvc': 4.1, 'knnvc': 3.8, 'src': 1.3}}
CONDITIONS = re.compile('mvc|crt|seed|knn|' + r'\bnat\b|\bsrc\b|mos', re.I)
CLOSED, EXPORTED = '2027-01-31T23:59', '23e5c246deb05ba3_20270204-030000'        # 3 days and some hours later (UTC)
INVITED = '2026-12-16T02:00:00.000Z'                                 # when the codes for invitations were issued


@pytest.fixture(scope='module')
def test():
    """(key, pages, items.json) of 32 items, as the builder makes them, but with the same ids and order in every run."""
    items = []
    for s in bs.SETS:
        for g in bs.CELLS:
            for rank in range(4):
                pid = f'{s}__{g}_{rank}'
                audio = {c: {'path': f'/{pid}_{c}.wav', 'kind': 'x', 'cut_s': None} for c in (*bs.CONDITIONS, 'ref')}
                if s == 'ltc2k' and rank == 3:
                    audio['ref']['cut_s'] = 10.0
                items.append({'set': s, 'genders': g, 'rank': rank, 'pair_id': pid, 'audio': audio,
                              'source_speaker': f'{s}{g[0]}{rank}', 'target_speaker': f'{s}{g[2]}{rank + 2}',
                              'has_P': s == 'vctk2k' and pid != 'vctk2k__M2M_3'})
    practice = [{'set': s, 'genders': g, 'condition': c, 'pair_id': f'{s}__{g}_p', 'source_speaker': 'a',
                 'target_speaker': 'b', 'audio': {k: {'path': f'/{s}{g}p_{k}.wav', 'kind': 'x', 'cut_s': None}
                                                  for k in (c, 'ref')}} for s, g, c in DESIGN['practice']]
    doc = {'design': DESIGN, 'items': items, 'practice': practice, 'inputs': {'rows': {}}}
    rng = random.Random(0)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(bs, 'secrets', SimpleNamespace(token_hex=lambda n: rng.randbytes(n).hex()))
        m.setattr(bs.random, 'SystemRandom', lambda: rng)
        pages, clips, trials = bs.trials(doc)
    key = {'trials': trials, 'clips': clips, 'design': DESIGN, 'dry_run': True,
           'items': [{k: v for k, v in it.items() if k != 'audio'} for it in items]}
    return key, pages, doc


def rater(test, n, half, rate=None, seed=None, route='open', noise=0.7, hearing='No', english='Advanced',
          device='In-ear earphones or earbuds', previous='No', headphone=True, stop=None, change=None):
    """A results file as the site exports it (server/core.ts resultsFor). rate(block, condition, item) gives the mean
    of a rating; change {(block, kind): [ratings]} replaces the first ratings of that kind; stop: answers of the SMOS
    block before the rater left (None: all of them)."""
    key, pages, _ = test
    rng = np.random.default_rng(n if seed is None else seed)
    rate = rate or (lambda b, c, i: MEAN[b][c])
    change = {k: list(v) for k, v in (change or {}).items()}
    resp = {'practice': [{'tid': t['tid'], 'stim': t['stim'], 'rating': 3, 'plays': 1, 'rt_ms': 900,
                          't': '2027-01-05T02:03:00.000Z', 'lang': 'vi'} for t in pages['practice']],
            'mos': [], 'smos': [], 'cmos': []}
    for b in al.BLOCKS:
        mine = [t for t in pages[b] if t.get('half', half) == half]
        for k in rng.permutation(len(mine)):
            t, info = mine[k], key['trials'][mine[k]['tid']]
            if info['kind'] == 'attention':
                v = info['expected']
            else:
                v = rate(b, info['condition'], info['pair_id']) + noise * rng.standard_normal()
                v = int(np.clip(round(v), 1, 5))
                v = {'gold': max(v, 3), 'gold_src': min(v, 3)}.get(info['kind'], v)
            if change.get((b, info['kind'])):
                v = change[b, info['kind']].pop(0)
            x = {'tid': t['tid'], 'stim': t['stim'], 'rating': v, 'rt_ms': 2000 + int(k), 'lang': 'vi',
                 't': '2027-01-05T02:30:00.000Z'}
            x.update({'plays': 1 + int(k) % 2} if b == 'mos' else {'ref': t['ref'], 'plays_ref': 1, 'plays_stim': 2})
            resp[b].append(x)
    if stop is not None:
        resp['smos'] = resp['smos'][:stop]
    done = stop is None
    return {'version': 1, 'rater_id': f'R{n:03d}', 'route': route, 'parity': n % 2, 'half': half,
            'started': '2027-01-05T02:00:00.000Z', 'finished': '2027-01-05T03:05:00.000Z' if done else None,
            'completed': '2027-01-05T03:07:00.000Z' if done else None, 'user_agent': 'Safari 26', 'config_title': 'x',
            'consent': {'at': '2027-01-05T02:00:00.000Z', 'lang': 'vi', 'sha256': 'f5'},
            'headphone': {'attempts': [], 'passed': headphone}, 'responses': resp,
            'block_ms': {'practice': 60000, 'mos': 20 * 60000, 'smos': 29 * 60000, 'cmos': 0},
            'background': {'age': '18–24', 'first_language': 'Vietnamese', 'english': english, 'hearing': hearing,
                           'device': device, 'previous_test': previous} if done else None}


def panel(test, a, b, **kw):
    """a raters of half A and b of half B: {rater: results file}."""
    rs = [rater(test, n, 'A' if n <= a else 'B', **kw) for n in range(1, a + b + 1)]
    return {r['rater_id']: r for r in rs}


def checked(test, *rs):
    key = test[0]
    want = al.session_trials(key)
    for r in rs:
        al.check_rater(r, key, want)
    return {r['rater_id']: r for r in rs}


# ── screening (§8) ───────────────────────────────────────────

@pytest.mark.parametrize('kw, rule', [
    ({}, None),
    ({'headphone': False}, 1),
    ({'change': {('mos', 'gold'): [2, 2]}}, None),                   # 2 of 16 gold trials at or under 2
    ({'change': {('mos', 'gold'): [2, 1, 2]}}, 2),                   # 3 of 16
    ({'change': {('mos', 'gold'): [3, 3, 3, 3]}}, None),
    ({'change': {('smos', 'gold_src'): [4, 5]}}, None),              # 2 of 8 gold_src trials at or over 4
    ({'change': {('smos', 'gold_src'): [4, 5, 4]}}, 3),              # 3 of 8
    ({'change': {('smos', 'gold_src'): [3, 3, 3, 3]}}, None),
    ({'change': {('mos', 'attention'): [3]}}, 4),
    ({'change': {('smos', 'attention'): [3]}}, 4),
    ({'stop': 97}, 5),
    ({'stop': 0}, 5)])
def test_every_screening_rule_at_its_threshold(test, kw, rule):
    res = checked(test, rater(test, 1, 'A', **kw))
    assert al.screen(res, test[0]) == {'R001': [rule] if rule else []}


def test_a_rater_is_complete_when_every_trial_has_an_answer(test):
    # "finished" counts; "completed", which a failed sound check also sets, does not
    left = rater(test, 1, 'A')
    left.update(completed=None, background=None)                     # closed the page before the six questions
    failed = rater(test, 2, 'A', headphone=False, stop=0)
    failed['completed'] = '2027-01-05T02:04:00.000Z'
    failed['responses']['mos'] = []
    assert al.screen(checked(test, left, failed), test[0]) == {'R001': [], 'R002': [1, 5]}


def test_the_answers_of_a_rater_who_stopped_are_not_used(test):
    r = rater(test, 1, 'A', stop=30, change={('mos', 'gold'): [1] * 5, ('mos', 'attention'): [1, 1]})
    assert al.screen(checked(test, r), test[0]) == {'R001': [5]}     # and not rules 2 and 4


def test_a_session_has_the_gold_and_attention_trials_the_rules_count(test):
    r = rater(test, 1, 'B')
    kinds = [test[0]['trials'][x['tid']]['kind'] for b in al.BLOCKS for x in r['responses'][b]]
    assert {k: kinds.count(k) for k in set(kinds)} == {'gold': 16, 'gold_src': 8, 'attention': 4, 'main': 152}
    assert (len(r['responses']['mos']), len(r['responses']['smos'])) == (82, 98)


def test_the_source_rule_leaves_same_gender_pairs_out(test):
    # 8 of the 16 src trials are of same-gender pairs: rated 5, they are no reason to exclude
    same = {it['pair_id'] for it in test[0]['items'] if it['genders'] in ('F2F', 'M2M')}
    r = rater(test, 1, 'A', rate=lambda b, c, i: 5 if c == 'src' and i in same else MEAN[b][c], noise=0)
    assert al.screen(checked(test, r), test[0]) == {'R001': []}


def test_no_constant_rater_survives(test):
    for v in range(1, 6):
        r = rater(test, 1, 'A')
        for b in al.BLOCKS:
            for x in r['responses'][b]:
                x['rating'] = v
        assert 4 in al.screen({'R001': r}, test[0])['R001']


def test_every_reason_is_listed_and_every_rule_can_be_ignored(test):
    r = rater(test, 1, 'A', headphone=False, change={('mos', 'gold'): [1] * 16, ('smos', 'gold_src'): [5] * 8,
                                                     ('mos', 'attention'): [1, 1], ('smos', 'attention'): [1, 1]})
    sc = al.screen({'R001': r}, test[0])
    assert sc == {'R001': [1, 2, 3, 4]} and set(al.REASONS) == {1, 2, 3, 4, 5}
    assert al.kept(sc, rules=(5,)) == ['R001'] and al.kept(sc, rules=(1, 5)) == [] and al.kept(sc) == []


# ── the estimand and its bootstrap (§9.1) ────────────────────

def test_estimand_and_bootstrap_against_a_direct_computation(test):
    key, n = test[0], 60
    res = panel(test, 3, 2)
    for part in al.PARTS:
        p = al.Panel(res, key, list(res), part, B_=n, seed=7)
        items = [it for it in key['items'] if part == 'pooled' or it['set'] == part or
                 part == ('same' if it['genders'][0] == it['genders'][2] else 'cross')]
        assert len(items) == (32 if part == 'pooled' else 16) and p.items == items
        d = {(r, i): v for r, i, v in al.lt_values(res, key, list(res), 'mos')}
        halves = {'A': ['R001', 'R002', 'R003'], 'B': ['R004', 'R005']}

        def m(it, raters):
            return sum(d[r, it['pair_id']] for r in raters) / len(raters)
        want = sum(m(it, halves['AB'[it['rank'] % 2]]) for it in items) / len(items)
        rng = np.random.default_rng(7)
        drawn = {h: rng.integers(0, len(rs), (n, len(rs))) for h, rs in halves.items()}
        strata = [(h, [it for it in items if it['set'] == s and 'AB'[it['rank'] % 2] == h])
                  for s in bs.SETS for h in 'AB']
        picks = [(h, its, rng.integers(0, len(its), (n, len(its)))) for h, its in strata if its]
        reps = [sum(m(its[k], [halves[h][j] for j in drawn[h][b]]) for h, its, pick in picks for k in pick[b]) /
                len(items) for b in range(n)]
        got = p.diff('mos', 'mvc_v1', 'crtal', test=True)
        assert got['est'] == pytest.approx(want, abs=1e-9)
        assert [got['lo'], got['hi']] == pytest.approx(list(np.percentile(reps, [2.5, 97.5])), abs=1e-9)
        assert got['se'] == pytest.approx(np.std(reps, ddof=1), abs=1e-9)
        assert got['p'] == al.stats.p_two_sided(np.round(reps, 9))


def test_a_replicate_of_0_counts_on_both_sides_of_the_p_value(test):
    # 3 and 6 raters: the means are thirds and sixths, so a difference of 0 comes out as 4e-16 or -4e-16 unless rounded
    key, n = test[0], 4000
    res = panel(test, 3, 6, rate=lambda b, c, i: {'mvc_v1': 3, 'crtal': 2.9}.get(c, MEAN[b][c]))
    p = al.Panel(res, key, list(res), B_=n)
    d = {(r, i): Fraction(int(v)) for r, i, v in al.lt_values(res, key, list(res), 'mos')}
    means = {}                                                       # (item, drawn raters) -> exact mean
    below = above = zero = 0
    for b in range(n):
        total = Fraction(0)
        for k in p.drawn[b]:
            h = al.half_of(p.items[k])
            at = (int(k), tuple(p.w[h][b]))
            if at not in means:
                means[at] = sum(int(w) * d[r, p.items[k]['pair_id']] for w, r in zip(p.w[h][b], p.raters[h])) / p.n[h]
            total += means[at]
        below, above, zero = below + (total <= 0), above + (total >= 0), zero + (total == 0)
    assert zero > 5
    assert p.diff('mos', 'mvc_v1', 'crtal', test=True)['p'] == min(1, 2 * min(1 + below, 1 + above) / (n + 1))


def test_the_numbers_the_addendum_fixes(test):
    assert (al.B, al.SEED, al.ALPHA) == (10000, 20260928, 0.05)
    res = panel(test, 1, 1)
    p, q = al.Panel(res, test[0], list(res)), al.Panel(res, test[0], list(res), B_=10000, seed=20260928)
    assert len(p.drawn) == 10000 and np.array_equal(p.drawn, q.drawn)
    values = al.lt_values(res, test[0], list(res), 'mos')
    assert np.array_equal(al.crossed(values)[1], al.crossed(values, 10000, 20260928)[1])


def test_every_item_weighs_the_same_whatever_its_half_has(test):
    # items of half A differ by 2, those of half B by 0: with 9 raters in A and 1 in B the pooled difference is still 1
    key = test[0]
    half_a = {it['pair_id'] for it in key['items'] if it['rank'] % 2 == 0}
    res = panel(test, 9, 1, noise=0, rate=lambda b, c, i: 4 if c == 'nat' else 1 if c == 'src' else
                4 if c == 'mvc_v1' and i in half_a else 2)
    p = al.Panel(res, key, list(res), B_=200)
    assert p.diff('mos', 'mvc_v1', 'crtal')['est'] == 1.0
    est, _ = al.by_ratings(p, 'mos')
    assert est == pytest.approx(2 * 9 / 10)                          # the mean over ratings weighs the raters instead
    assert al.crossed(al.lt_values(res, key, list(res), 'mos'), B_=50)[0] == pytest.approx(est)


def test_the_bootstrap_of_the_rating_weighted_mean(test):
    key, n = test[0], 40
    res = panel(test, 4, 2)
    p = al.Panel(res, key, list(res), B_=n, seed=3)
    d = {(r, i): v for r, i, v in al.lt_values(res, key, list(res), 'smos')}
    est, reps = al.by_ratings(p, 'smos')
    assert est == pytest.approx(np.mean(list(d.values())))
    rng = np.random.default_rng(3)
    drawn = {h: rng.integers(0, len(p.raters[h]), (n, len(p.raters[h]))) for h in 'AB'}
    for b in (0, 17, n - 1):
        total = [d[p.raters[h][j], p.items[k]['pair_id']] for k in p.drawn[b] for h in [al.half_of(p.items[k])]
                 for j in drawn[h][b]]
        assert reps[b] == pytest.approx(np.mean(total)) and len(total) == 6 * 16


def test_statistics_over_the_same_raters_and_items_share_their_draws(test):
    res = panel(test, 3, 3)
    a, b = (al.Panel(res, test[0], list(res), B_=100) for _ in range(2))
    assert np.array_equal(a.drawn, b.drawn) and np.array_equal(a.w['A'], b.w['A'])
    x, y = a.level('smos', 'mvc_v1')[1] - a.level('smos', 'crtal')[1], b.diff('smos', 'mvc_v1', 'crtal')
    assert y['se'] == pytest.approx(np.std(x, ddof=1))


# ── family LT ────────────────────────────────────────────────

@pytest.mark.parametrize('p, flags', [((0.024, 0.049), (True, True)), ((0.026, 0.049), (False, False)),
                                      ((0.051, 0.001), (False, True)), ((0.2, 0.6), (False, False))])
def test_holm_over_two(p, flags):
    rows = {h: {'est': 1.0, 'lo': 0.0, 'hi': 2.0, 'p': x} for h, x in zip(al.LT, p)}
    lt = al.decide(rows, {'A': 8, 'B': 8}, True)
    assert lt['tested'] and tuple(lt['rows'][h]['reject'] for h in al.LT) == flags
    lt = al.decide(rows, {'A': 8, 'B': 7}, False)
    assert all(lt['rows'][h]['reject'] is None and lt['rows'][h]['decision'] == 'descriptive' for h in al.LT)


def test_at_least_eight_raters_in_each_half(test):
    for a, b, tested in ((8, 8, True), (8, 7, False), (7, 12, False)):
        res = panel(test, a, b)
        lt = al.family_lt(al.Panel(res, test[0], list(res)))
        assert lt['tested'] is tested and lt['n'] == {'A': a, 'B': b}
        for h in al.LT:                                              # with fewer: CI and p-value, but no decision
            x = lt['rows'][h]
            assert x['p'] < 0.01 and x['lo'] > 0 and x['reject'] is (True if tested else None)
            assert x['decision'] == ('mvc_v1 higher' if tested else 'descriptive')


def test_the_direction_of_a_rejection(test):
    worse = panel(test, 8, 8, rate=lambda b, c, i: {'mvc_v1': 2, 'crtal': 3.5}.get(c, MEAN[b][c]))
    lt = al.family_lt(al.Panel(worse, test[0], list(worse)))
    assert all(lt['rows'][h]['est'] < 0 and lt['rows'][h]['decision'] == 'CRT-AL higher' for h in al.LT)
    same = panel(test, 8, 8, rate=lambda b, c, i: {'mvc_v1': 3, 'crtal': 3}.get(c, MEAN[b][c]))
    lt = al.family_lt(al.Panel(same, test[0], list(same)))
    assert all(lt['rows'][h]['decision'] == 'no difference shown' for h in al.LT)


# ── the secondary model (§9.2) ───────────────────────────────

def test_the_mixed_model_and_its_wald_interval(test):
    pytest.importorskip('statsmodels')
    import pandas as pd
    import statsmodels.formula.api as smf
    rng = np.random.default_rng(5)
    by_rater, by_item = {}, {}

    def rate(b, c, i):
        return MEAN[b][c] + (by_item.setdefault(i, 0.5 * rng.standard_normal()) if c == 'mvc_v1' else 0)
    res = panel(test, 4, 3, rate=rate)
    for k, r in enumerate(res.values()):                             # a rater effect on the difference
        by_rater[r['rater_id']] = k % 2
        for x in r['responses']['mos']:
            if test[0]['trials'][x['tid']]['condition'] == 'crtal' and k % 2:
                x['rating'] = min(5, x['rating'] + 1)
    d = al.lt_values(res, test[0], list(res), 'mos')
    got = al.mixed(d)
    df = pd.DataFrame(d, columns=['r', 'i', 'd']).assign(g=0)
    fit = smf.mixedlm('d ~ 1', df, groups='g', re_formula='0',
                      vc_formula={'r': '0 + C(r)', 'i': '0 + C(i)'}).fit(reml=True)
    assert got['mu'] == pytest.approx(float(fit.fe_params.iloc[0]), abs=2e-3)
    assert got['se'] == pytest.approx(float(fit.bse_fe.iloc[0]), rel=0.03)
    assert (got['hi'] - got['lo']) == pytest.approx(2 * 1.959964 * got['se'])
    assert got['sigma2_rest'] == pytest.approx(float(fit.scale), rel=0.05)
    assert min(got['sigma2_rater'], got['sigma2_item']) > 0.05       # both matter to the interval here


def test_a_model_that_cannot_be_fitted_is_reported_as_such():
    assert 'error' in al.mixed([(f'R{r}', f'i{i}', 1.0) for r in range(4) for i in range(6)])


# ── descriptive analyses (§9.3) ──────────────────────────────

def test_coverage_is_the_ratio_formed_in_every_replicate(test):
    flat = {'nat': 5, 'mvc_v1': 3, 'crtal': 2, 'seedvc': 5, 'knnvc': 4, 'src': 1}
    res = panel(test, 2, 2, noise=0, rate=lambda b, c, i: flat[c])
    for part in al.PARTS:
        p = al.Panel(res, test[0], list(res), part, B_=50)
        for c, want in (('mvc_v1', 0.5), ('crtal', 0.25), ('seedvc', 1.0), ('knnvc', 0.75)):
            x = p.coverage(c)
            assert (x['est'], x['lo'], x['hi']) == (want, want, want) and x['replicates_nat_below_src'] == 0
    res = panel(test, 3, 3)
    p = al.Panel(res, test[0], list(res), B_=80)
    (x, rx), (s, rs), (n, rn) = (p.level('smos', c) for c in ('knnvc', 'src', 'nat'))
    got = p.coverage('knnvc')
    assert got['est'] == pytest.approx((x - s) / (n - s))
    assert got['hi'] == pytest.approx(np.percentile((rx - rs) / (rn - rs), 97.5))


def test_coverage_leaves_out_the_replicates_without_a_span_and_counts_them(test):
    # on half of the items the natural target is rated 1 above the source, on the others 1 below, by 3 raters per half
    up = {it['pair_id'] for k, it in enumerate(test[0]['items']) if k % 8 < 5}
    key = test[0]
    res = panel(test, 3, 3, noise=0, rate=lambda b, c, i: 3)
    for n, r in enumerate(res.values()):
        for x in r['responses']['smos']:
            t = key['trials'][x['tid']]
            if t['kind'] != 'attention' and t['condition'] in ('nat', 'src'):
                higher = (t['condition'] == 'nat') == (t['pair_id'] in up)
                x['rating'] = 3 if higher else 2 - (n % 3 == 0)      # thirds, so that 0 is not exact in floating point
    p = al.Panel(res, key, list(res), B_=3000)
    nat, src = ({k: [Fraction(int(p.y['smos'][r, p.items[k]['pair_id'], c])) for r in p.raters[al.half_of(p.items[k])]]
                 for k in range(32)} for c in ('nat', 'src'))
    spans = [sum(int(w) * (a - b) for k in p.drawn[rep] for w, a, b in zip(
        p.w[al.half_of(p.items[k])][rep], nat[k], src[k])) for rep in range(3000)]
    x = p.coverage('mvc_v1')
    assert x['replicates_undefined'] == sum(v == 0 for v in spans) > 5
    assert x['replicates_nat_below_src'] == sum(v < 0 for v in spans) > 5


def test_a_span_that_is_0_but_for_the_last_digit(test):
    # the source gets the ratings of the natural target, turned round: the same mean, added up in another order
    key, res = test[0], panel(test, 3, 3, noise=1.5, rate=lambda b, c, i: 3)
    for n in range(40):
        rng = np.random.default_rng(n)
        for h in al.HALVES:
            ids = [it['pair_id'] for it in key['items'] if al.half_of(it) == h]
            v = rng.integers(1, 6, (3, 16))
            for r, row in zip([r for r in res.values() if r['half'] == h], v):
                for x in r['responses']['smos']:
                    t = key['trials'][x['tid']]
                    if t['kind'] != 'attention' and t['condition'] in ('nat', 'src'):
                        x['rating'] = int(row[::1 if t['condition'] == 'nat' else -1][ids.index(t['pair_id'])])
        p = al.Panel(res, key, list(res), B_=50)
        if p.level('smos', 'nat')[0] != p.level('smos', 'src')[0]:
            break
    assert abs(p.level('smos', 'nat')[0] - p.level('smos', 'src')[0]) < 1e-12 and p.coverage('mvc_v1') is None


def test_coverage_without_a_span_is_not_estimable(test):
    res = panel(test, 1, 1, noise=0, rate=lambda b, c, i: 3)
    assert al.Panel(res, test[0], list(res), B_=20).coverage('mvc_v1') is None


def test_rank_statistics_agree_with_scipy():
    from scipy.stats import kendalltau, spearmanr
    rng = np.random.default_rng(1)
    x, y = rng.integers(0, 6, (20, 12)).astype(float), rng.integers(0, 6, (20, 12)).astype(float)
    assert al.spearman(x, y) == pytest.approx([spearmanr(a, b)[0] for a, b in zip(x, y)])
    assert al.kendall(x, y) == pytest.approx([kendalltau(a, b)[0] for a, b in zip(x, y)])
    assert np.isnan(al.spearman(np.ones((1, 4)), x[:1, :4]))[0]


def objective(test, f=lambda block, c, i: MEAN[block][c]):
    key = test[0]
    out = {s: {(it['pair_id'], c): f(b, c, it['pair_id']) for it in key['items'] for c in al.CONVERTED}
           for b, s in al.AGREEMENT}
    for it in key['items']:
        out['ECAPA SIM'][it['pair_id'], 'source_copy'] = 1.0
        if it['has_P']:
            out['ECAPA SIM'][it['pair_id'], 'target_copy'] = 5.0
    return out


def test_agreement_with_the_objective_scores(test):
    res = panel(test, 3, 3)
    p = al.Panel(res, test[0], list(res), B_=60)
    cells = {(b, it['pair_id'], c): p.item_means(b, c)[0][k] for b in al.BLOCKS for c in al.CONVERTED
             for k, it in enumerate(p.items)}
    for sign in (1, -1):
        got = al.agreement(p, objective(test, lambda b, c, i: sign * cells[b, i, c]))
        assert len(got) == 4
        for x in got.values():
            assert x['rho']['est'] == pytest.approx(sign) and x['tau']['est'] == pytest.approx(sign)
            assert x['cells'] == 128 and abs(x['rho']['lo']) <= 1


def test_agreement_against_a_direct_computation(test):
    from scipy.stats import kendalltau, spearmanr
    key, n, rng = test[0], 300, np.random.default_rng(5)
    res = panel(test, 3, 3, noise=1.2, rate=lambda b, c, i: 3)       # systems alike: their means are often equal
    p = al.Panel(res, key, list(res), B_=n)
    tenths = {(it['pair_id'], c): int(rng.integers(1, 6)) for it in key['items'] for c in al.CONVERTED}
    scores = {s: {k: v / 10 for k, v in tenths.items()} for _, s in al.AGREEMENT}
    got = al.agreement(p, scores)['SMOS and ECAPA SIM']
    rho, tau, ties = [], [], 0
    for b in (None, *range(n)):                                      # in integers: sums of 3 ratings, and tenths
        x, y = [], []
        for k in range(32) if b is None else p.drawn[b]:
            h, pid = al.half_of(p.items[k]), p.items[k]['pair_id']
            w = (1, 1, 1) if b is None else p.w[h][b]
            x.append([sum(int(v) * int(p.y['smos'][r, pid, c]) for v, r in zip(w, p.raters[h]))
                      for c in al.CONVERTED])
            y.append([tenths[pid, c] for c in al.CONVERTED])
        x, y = np.array(x), np.array(y)
        rho.append(spearmanr(x.ravel(), y.ravel())[0])
        tau.append(kendalltau(x.sum(0), y.sum(0))[0])
        ties += len(set(x.sum(0))) < 4 or len(set(y.sum(0))) < 4
    assert ties > 20
    for name, v in (('rho', rho), ('tau', tau)):
        assert got[name]['est'] == pytest.approx(v[0], abs=1e-9)
        assert [got[name]['lo'], got[name]['hi']] == pytest.approx(list(np.percentile(v[1:], [2.5, 97.5])), abs=1e-9)
        assert got[name]['se'] == pytest.approx(np.std(v[1:], ddof=1), abs=1e-9)


def test_ecapa_coverage_uses_the_items_with_a_parallel_recording(test):
    got = al.ecapa_coverage(objective(test)['ECAPA SIM'], test[0]['items'])
    assert got['n'] == 15 and got['mvc_v1'] == pytest.approx((3.2 - 1) / 4)


def test_background_sessions_plays_and_items(test):
    res = panel(test, 2, 1)
    res['R002']['background'] = None
    bg = al.background(res, list(res))
    assert bg['english'] == {'Advanced': 2, 'not answered': 1}
    assert set(bg) == set(res['R001']['background']) - {'hearing'}   # raters were told it serves a sensitivity analysis
    s = al.session_minutes(res, list(res))
    assert s['wall'] == {'median': 65, 'min': 65, 'max': 65} and s['trial_screens']['median'] == 50
    assert al.session_minutes(res, []) == {'wall': None, 'trial_screens': None}
    assert al.plays(res, list(res))['SMOS sample'] == {'mean': 2.0, 'max': 2}
    notes = al.item_notes(test[2])
    assert len(notes['cut_reference']) == 4 and notes['without_P']['vctk2k'] == ['vctk2k__M2M_3']
    assert len(notes['without_P']['ltc2k']) == 16 and notes['ltc_source_and_target'] == [
        'ltc2kF2', 'ltc2kF3', 'ltc2kM2', 'ltc2kM3']


# ── sensitivity (§9.4) ───────────────────────────────────────

def variants(test, res):
    """(primary analysis, sensitivity(), {first words that tell a variant: the raters it analyses})."""
    raters = []

    class Spy(al.Panel):
        def __init__(self, res, key, keep, *more):
            raters.append(set(keep))
            super().__init__(res, key, keep, *more)
    sc = al.screen(res, test[0])
    primary = al.family_lt(al.Panel(res, test[0], al.kept(sc)))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(al, 'Panel', Spy)
        got = al.sensitivity(res, test[0], sc, primary)
    return primary, got, raters


def named(got, word):
    return next(v for k, v in got.items() if word in k)


def test_the_sensitivity_variants_leave_out_the_raters_they_name(test):
    rs = [rater(test, n, 'AB'[n % 2]) for n in range(1, 17)] + [
        rater(test, 17, 'A', hearing='Yes'), rater(test, 18, 'A', hearing='Not sure'),
        rater(test, 19, 'A', english='Basic'), rater(test, 20, 'B', device='Other'),
        rater(test, 21, 'B', previous='Yes'), rater(test, 22, 'B', previous='Not sure'),
        rater(test, 23, 'B', hearing='Prefer not to say'), rater(test, 24, 'A', change={('mos', 'attention'): [1]}),
        rater(test, 25, 'A', headphone=False), rater(test, 26, 'B', stop=40)]
    primary, got, raters = variants(test, checked(test, *rs))
    assert primary['n'] == {'A': 11, 'B': 12} and len(got) == 5
    everyone = {f'R{n:03d}' for n in range(1, 27)}
    kept = everyone - {'R024', 'R025', 'R026'}
    assert raters == [kept, kept | {'R024'}, kept - {'R017', 'R018', 'R019', 'R020'}, kept - {'R021'}]
    assert named(got, 'ignored')['n'] == {'A': 12, 'B': 12} and named(got, 'stratified')['n'] == primary['n']
    assert all(v['changed'] == [] for v in got.values())


def test_the_variants_by_the_six_answers_give_decisions_and_no_number(test):
    _, got, _ = variants(test, panel(test, 8, 8))
    for word in ('hearing', 'earlier'):
        assert named(got, word) == {'decisions': {h: 'mvc_v1 higher' for h in al.LT}, 'changed': []}
    for word in ('unstratified', 'stratified bootstrap', 'ignored'):
        assert set(named(got, word)) == {'decisions', 'changed', 'rows', 'n'}


def test_the_unstratified_bootstrap_is_the_journals():
    import listening_analysis as journal
    rng = np.random.default_rng(3)
    for share in (1, 0.8, 0.3):                                      # 0.3: draws without any rating, to be drawn again
        values = [(f'R{r}', f'i{i}', float(rng.integers(-4, 5))) for r in range(4) for i in range(5)
                  if rng.random() < share]
        (a, x), (b, y) = al.crossed(values), journal.crossed(values)
        assert a == b and np.array_equal(x, y) and len(x) == 10000


def test_the_two_bootstraps_of_the_mean_over_ratings_are_not_the_same(test):
    res = panel(test, 9, 8)
    key, keep = test[0], list(res)
    _, got, _ = variants(test, res)
    for h, b in al.LT.items():
        free, strict = named(got, 'unstratified')['rows'][h], named(got, 'stratified bootstrap')['rows'][h]
        assert free['se'] == pytest.approx(np.std(al.crossed(al.lt_values(res, key, keep, b))[1], ddof=1))
        assert strict['se'] == pytest.approx(np.std(al.by_ratings(al.Panel(res, key, keep), b)[1], ddof=1))
        assert free['est'] == pytest.approx(strict['est']) and free['se'] != strict['se']


def test_a_decision_that_a_variant_changes_is_named(test):
    # every rater finds mvc_v1 better by 1, but for two of half A, who find it worse by 4 and answered Yes on hearing
    rs = [rater(test, n, 'AB'[n % 2], noise=0, rate=lambda b, c, i: {'mvc_v1': 4, 'crtal': 3}.get(c, MEAN[b][c]))
          for n in range(1, 17)]
    for n in (2, 4):
        rs[n - 1] = rater(test, n, 'A', noise=0, hearing='Yes',
                          rate=lambda b, c, i: {'mvc_v1': 1, 'crtal': 5}.get(c, MEAN[b][c]))
    primary, got, _ = variants(test, checked(test, *rs))
    assert all(x['decision'] == 'no difference shown' for x in primary['rows'].values())
    assert {k: v['changed'] for k, v in got.items() if v['changed']} == {
        next(k for k in got if 'hearing' in k): ['LT-1', 'LT-2']}
    assert named(got, 'hearing')['decisions'] == {h: 'mvc_v1 higher' for h in al.LT}


def test_whether_lt_is_confirmatory_is_judged_once(test):
    # 8 and 8 kept: a variant that leaves one out still decides
    rs = [rater(test, n, 'AB'[n % 2], previous='Yes' if n == 2 else 'No') for n in range(1, 17)]
    primary, got, _ = variants(test, checked(test, *rs))
    assert primary['tested'] and all(v['changed'] == [] for v in got.values())
    assert named(got, 'earlier')['decisions'] == {h: 'mvc_v1 higher' for h in al.LT}
    # 7 and 9 kept, 9 and 9 without rules 2-4: descriptive all the same
    rs = [rater(test, n, 'A' if n < 10 else 'B', change={('mos', 'attention'): [1]} if n < 3 else None)
          for n in range(1, 19)]
    primary, got, _ = variants(test, checked(test, *rs))
    assert primary['n'] == {'A': 7, 'B': 9} and named(got, 'ignored')['n'] == {'A': 9, 'B': 9}
    for v in got.values():
        assert v['decisions'] == {h: 'descriptive' for h in al.LT} and v['changed'] == []
        assert all(x['reject'] is None for x in v.get('rows', {}).values())


def test_a_variant_that_leaves_a_half_empty(test):
    rs = [rater(test, n, 'AB'[n % 2], previous='No' if n % 2 else 'Yes') for n in range(1, 17)]
    _, got, _ = variants(test, checked(test, *rs))
    assert named(got, 'earlier') == {'decisions': {h: 'not estimable' for h in al.LT}, 'changed': ['LT-1', 'LT-2']}
    _, got, _ = variants(test, checked(test, *rs[:4]))               # few raters: nothing to tell
    assert named(got, 'earlier') == {'decisions': {h: 'descriptive' for h in al.LT}, 'changed': []}


# ── by access route ──────────────────────────────────────────

def listed(res, disabled=(), **more):
    """raters.json's list for res, plus raters who never agreed (more: {rater: (route, half, used[, time of issue])}).
    On the open route a code is issued when the rater has agreed; codes for invitations existed before."""
    rows = [{'rater_id': r['rater_id'], 'route': r['route'], 'half': r['half'], 'disabled': r['rater_id'] in disabled,
             'created_at': r['started'] if r['route'] == 'open' else INVITED, 'first_used': 'x',
             'consent_at': r['started']} for r in res.values()]
    return rows + [{'rater_id': k, 'route': a, 'half': h, 'disabled': False, 'created_at': (*at, INVITED)[0],
                    'first_used': 'x' if used else None, 'consent_at': None} for k, (a, h, used, *at) in more.items()]


def counts(half, **more):
    """A column of flow(): the counts given, the excluded by their rule (rule1=...), and 0 elsewhere."""
    names = {'issued': 'codes issued', 'used': 'codes used', 'agreed': 'agreed to take part',
             'passed': 'passed the sound check', 'completed': 'completed both blocks', 'kept': 'kept',
             **{f'rule{k}': f'excluded: {v} (rule {k})' for k, v in al.REASONS.items()}}
    assert list(half) == list(names.values())
    return half == {v: more.get(k, 0) for k, v in names.items()}


def test_the_breakdown_by_route(test):
    rs = [rater(test, n, 'AB'[n % 2], route='open') for n in range(1, 7)] + [
        rater(test, 7, 'A', route='invite'), rater(test, 8, 'A', route='invite', change={('mos', 'gold'): [1] * 3}),
        rater(test, 9, 'A', route='invite', stop=3), rater(test, 10, 'B', route='open', headphone=False)]
    res = checked(test, *rs)
    codes = listed(res, R011=('invite', 'B', False), R012=('open', 'B', True))
    sc = al.screen(res, test[0])
    out = al.by_route(res, test[0], sc, codes)
    a, b = out['invite']['halves']['A'], out['invite']['halves']['B']
    assert counts(a, issued=3, used=3, agreed=3, passed=3, completed=2, kept=1, rule2=1, rule5=1)
    assert counts(b, issued=1)
    assert out['invite']['lt'] == {'LT-1': None, 'LT-2': None}       # kept raters in one half only
    assert counts(out['open']['halves']['A'], issued=3, used=3, agreed=3, passed=3, completed=3, kept=3)
    assert counts(out['open']['halves']['B'], issued=5, used=5, agreed=4, passed=3, completed=4, kept=3, rule1=1)
    alone = al.Panel(res, test[0], [f'R{n:03d}' for n in range(1, 7)])
    assert out['open']['lt'] == {h: alone.diff(b, 'mvc_v1', 'crtal') for h, b in al.LT.items()}
    both = al.flow(res, sc, codes)
    assert counts(both['A'], issued=6, used=6, agreed=6, passed=6, completed=5, kept=4, rule2=1, rule5=1)


def shown(md):
    """{heading: lines} of the sections of the listeners' file; '' holds the text before the first one."""
    head, *rest = md.split('\n## ')
    return {'': head, **{x.split('\n')[0]: [y for y in x.split('\n')[1:] if y] for x in rest}}


def test_what_is_told_about_the_listeners_of_each_route(test):
    for few, routes in ((1, False), (9, False), (10, True), (0, False)):
        rs = [rater(test, n, 'AB'[n % 2], route='open', english='Basic') for n in range(1, 12)] + [
            rater(test, n, 'AB'[n % 2], route='invite') for n in range(12, 12 + few)] + [
            rater(test, 40, 'A', route='invite', stop=5)]            # not kept, so not counted
        res = checked(test, *rs)
        got = shown(al.render_listeners(res, al.screen(res, test[0])))
        want = [f'Kept raters: {11 + few}']
        if routes:
            want += ['Kept raters of the invite route: 10', 'Kept raters of the open route: 11']
        assert list(got)[1:] == want
        assert ('by access route, because one of them has fewer' in got['']) == (few in (1, 9))
        advanced = f'Advanced ({few}), ' if few else ''
        assert f'- english: {advanced}Basic (11)' in got[want[0]]
        if routes:
            assert '- english: Advanced (10)' in got[want[1]] and '- english: Basic (11)' in got[want[2]]


def test_fewer_than_ten_kept_raters_show_nothing_about_themselves(test):
    for n, given in ((5, True), (4, False)):
        res = panel(test, 5, n)
        res['R040'] = rater(test, 40, 'B', stop=5)                   # not kept
        got = al.render_listeners(res, al.screen(res, test[0]))
        assert ('## ' in got, ' median' in got, 'english' in got, 'Plays' in got) == (given,) * 4
        assert ('Nothing is given, because there are fewer than 10 kept raters' in got) == (not given)


def test_the_listeners_file(test):
    res = panel(test, 5, 6)
    for r, end in (('R001', '02:30'), ('R002', '05:20'), ('R003', '03:15')):
        res[r]['finished'] = f'2027-01-05T{end}:00.000Z'
    res['R002']['block_ms'] = {'mos': 600000, 'smos': None}
    for x in res['R011']['responses']['mos']:
        x['plays'] = 9
    res['R011']['headphone']['passed'] = False                       # not kept, so not counted
    res['R004']['background'].update(hearing='Yes', device='Other')
    res['R005']['background'] = None
    md = al.render_listeners(res, al.screen(res, test[0]))
    got = shown(md)
    assert list(got)[1:] == ['Kept raters: 10'] and got['Kept raters: 10'] == [
        '- Session: median 65 min from the consent to the last rating, pauses included (30 to 200); median 50 min on '
        'the trial screens.',
        '- Plays per trial: MOS clip mean 1.50, at most 2; SMOS reference mean 1.00, at most 1; SMOS sample mean 2.00, '
        'at most 2.',
        '- age: 18–24 (9), not answered (1)', '- first_language: Vietnamese (9), not answered (1)',
        '- english: Advanced (9), not answered (1)',
        '- device: In-ear earphones or earbuds (8), Other (1), not answered (1)',
        '- previous_test: No (9), not answered (1)']
    assert 'hearing are not counted' in got[''] and not re.search(r'R\d{3}', md)


# ── the sentences of §15 ─────────────────────────────────────

def sentences(test, res):
    o = al.analyse(res, test[0], test[2], listed(res), {'codes': {'issued': len(res), 'max': 500}}, objective(test))
    return o, ' '.join(o['wording'])


def report(o, **more):
    return al.render({**o, 'script_sha256': 'x', 'inputs': [], 'closed': 'C', 'exported': 'E', 'late': 0, 'missing': 0,
                      'versions': {}, **more})


def tables(md, title):
    """The tables of a section of the report: [{first cell of a row: {column: cell}}]."""
    out, now = [], []
    for line in md.split(f'## {title}\n')[1].split('\n## ')[0].split('\n') + ['']:
        if line.startswith('|'):
            now.append([c.strip() for c in line.strip('|').split('|')])
        elif now:
            head, _, *rows = now
            out.append({r[0]: dict(zip(head[1:], r[1:], strict=True)) for r in rows})
            now = []
    return out


def test_the_sentences_of_the_paper(test):
    o, text = sentences(test, panel(test, 8, 8))
    assert 'LT-1: listeners rated mvc_v1 as more natural than CRT-AL' in text
    assert 'LT-2: listeners rated mvc_v1 as more similar to the target speaker than CRT-AL' in text
    assert 'SMOS: listeners rated Seed-VC as more similar to the target speaker than mvc_v1' in text
    assert 'Any sentence of the abstract on the listening test says so too' in text
    assert 'descriptive listening test' not in text
    _, text = sentences(test, panel(test, 8, 7))
    assert '"a descriptive listening test"' in text and 'no decision' in text and 'Holm over 2' not in text
    flat = {'nat': 4.6, 'mvc_v1': 3, 'crtal': 3, 'seedvc': 3, 'knnvc': 3, 'src': 1.3}
    _, text = sentences(test, panel(test, 8, 8, rate=lambda b, c, i: flat[c]))
    assert 'LT-1: no difference in rated naturalness shown' in text
    assert 'LT-2: no difference in rated similarity' in text
    worse = panel(test, 8, 8, rate=lambda b, c, i: {'mvc_v1': 2, 'crtal': 3.6}.get(c, MEAN[b][c]))
    o, text = sentences(test, worse)
    assert 'LT-1: listeners rated CRT-AL as more natural than mvc_v1' in text and 'beside the H1 result' in text
    for word in ('comparable', 'matches', 'parity'):
        assert word not in report(o)


def test_lt_2_is_the_smos_block_everywhere(test):
    o, _ = sentences(test, panel(test, 8, 9, rate=lambda b, c, i: MEAN[b][c] - 0.8 * ((b, c) == ('mos', 'mvc_v1'))))
    for h, b in al.LT.items():
        x = o['lt']['rows'][h]
        assert o['mixed'][h]['mu'] == pytest.approx(x['est'], abs=0.05)
        assert next(s for s in o['wording'] if s.startswith(h)).count(f'(Δ {al.ci(x)}, ') == 1
        for y in ('seedvc', 'knnvc'):
            s = next(s for s in o['wording'] if s.startswith(b.upper()) and al.NAME[y] in s)
            assert f'Δ {al.ci(o["diffs"][b][f"mvc_v1 - {y}"]["pooled"])}, descriptive' in s
    one, two = (o['lt']['rows'][h]['est'] for h in al.LT)
    assert two - one > 0.5                                           # the two blocks cannot be taken for each other


def test_no_descriptive_comparison_carries_a_p_value(test):
    o, _ = sentences(test, panel(test, 8, 8))
    for group in (*o['diffs'].values(), o['smos_by_gender'], *o['levels'].values(), o['lt_per_set'], o['coverage']):
        for parts in group.values():
            assert all('p' not in x for x in parts.values() if x)


def test_an_empty_half_is_reported_without_numbers(test):
    res = panel(test, 3, 0)
    o, _ = sentences(test, res)
    assert o['lt']['rows'] == {'LT-1': None, 'LT-2': None} and o['sensitivity'] == {} and o['agreement'] is None
    (rows,) = tables(report(o), 'mvc_v1 against the other systems')
    for name in ('LT-1: MOS, mvc_v1 - CRT-AL', 'LT-2: SMOS, mvc_v1 - CRT-AL', 'SMOS, mvc_v1 - Seed-VC'):
        assert (rows[name]['Δ [95 % CI]'], rows[name]['SE'], rows[name]['p'] in ('n/a', '–')) == ('n/a', 'n/a', True)
    assert rows['LT-1: MOS, mvc_v1 - CRT-AL']['Decision (Holm over 2)'] == 'n/a'


def test_nobody_is_kept(test):
    res = checked(test, rater(test, 1, 'A', stop=5), rater(test, 2, 'B', change={('mos', 'attention'): [1]}))
    o, text = sentences(test, res)
    assert o['kept_per_half'] == {'A': 0, 'B': 0} and o['mixed'] is None and 'LT-1' not in text
    assert 'not estimable (no rater)' in report(o)


def test_what_is_reported_whatever_the_result(test):
    for res in (panel(test, 8, 8), panel(test, 2, 0)):
        _, text = sentences(test, res)
        for words in ('gold rules of §8', 'favours the natural anchors', 'non-native listeners', 'both access routes',
                      'CRT-AL as a low anchor', 'not compared with MOS values from other papers',
                      'two sittings did not apply', 'Development draw (§0.2 item 6)'):
            assert words in text


def test_numbers_as_text():
    assert [al.f(x) for x in (-0.001, 0.0049, -0.005001, 1.5, None)] == ['0.00', '0.00', '-0.01', '1.50', 'n/a']
    assert al.f(2, 0) == '2' and al.f(-0.0004, 3) == '0.000'
    assert al.ci({'est': 0.2, 'lo': 0.0, 'hi': 0.4}) == '0.20 [0.00, 0.40]'          # contains 0, and shows it
    assert al.ci({'est': 0.2, 'lo': -0.004, 'hi': 0.4}) == '0.20 [0.00, 0.40]'
    assert al.ci({'est': 0.2, 'lo': 0.004, 'hi': 0.4}) == '0.200 [0.004, 0.400]'     # excludes 0, and shows that too
    assert al.ci({'est': -0.2, 'lo': -0.4, 'hi': -0.0003}) == '-0.2000 [-0.4000, -0.0003]'
    assert al.ci(None) == 'n/a'


# ── refusals ─────────────────────────────────────────────────

def refuses(call, *words):
    with pytest.raises(SystemExit) as e:
        call()
    assert all(w in str(e.value) for w in words), e.value
    return str(e.value)


def test_a_results_file_that_does_not_fit_the_key(test):
    other = rater(test, 2, 'B')

    def broken(change):
        r = rater(test, 1, 'A')
        change(r['responses']['mos'], r)
        return refuses(lambda: checked(test, r), 'R001')
    assert 'not in the key' in broken(lambda m, r: m[0].update(tid='ffffffffffff'))
    foreign = next(x for x in other['responses']['mos'] if 'rank' in test[0]['trials'][x['tid']])
    assert 'other half' in broken(lambda m, r: m.append(foreign))
    assert 'answered twice' in broken(lambda m, r: m.append(dict(m[0])))
    assert 'wrong block' in broken(lambda m, r: m.append(dict(r['responses']['smos'][0])))
    assert 'another clip' in broken(lambda m, r: m[0].update(stim=m[1]['stim']))
    smos = [x for x in rater(test, 1, 'A')['responses']['smos'] if 'rank' in test[0]['trials'][x['tid']]]
    ref = next(x['ref'] for x in smos if x['ref'] != smos[0]['ref'])
    for wrong in (ref, smos[0]['stim'], None):                       # another item's reference, the sample itself, none
        assert 'another clip' in broken(lambda m, r: next(
            x for x in r['responses']['smos'] if x['tid'] == smos[0]['tid']).update(ref=wrong))
    for v in (0, 6, None, 3.5, True, '4'):
        assert 'no rating' in broken(lambda m, r: m[0].update(rating=v))
    assert 'have no answer' in broken(lambda m, r: m.pop())
    assert 'marked not finished' in broken(lambda m, r: r.update(finished=None))
    assert 'not a results file' in broken(lambda m, r: r.update(half='C'))


def test_no_message_about_a_rater_names_a_condition(test):
    r = rater(test, 1, 'A')
    r['responses']['mos'][0]['stim'] = r['responses']['mos'][1]['stim']
    assert not CONDITIONS.search(refuses(lambda: checked(test, r)))


def bundle(res, raters=None, status=None, deleted=3):
    """{file: bytes} of an export of res, with the raters list and the status saved in it."""
    raters = raters or listed(res)
    status = status or {'open_registration': False, 'codes': {'issued': len(raters) + deleted, 'max': 500, 'left': 1}}
    return {k: json.dumps(v).encode() for k, v in (
        *((f'results/listening_{r["rater_id"]}.json', r) for r in res.values()),
        ('raters.json', {'raters': raters, 'halves': {}}), ('status.json', status))}


def export(folder, files):
    """The folder the site's export makes."""
    (folder / 'results').mkdir(parents=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / 'answers.csv').write_text('not read\n')
    return folder


def stream(folder):
    """The tar stream of an export."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode='w|') as tar:
        tar.add(folder, folder.name)
    return out.getvalue()


def said_by(argv, stdin=None):
    """What the command prints."""
    with redirect_stdout(io.StringIO()) as said, pytest.MonkeyPatch.context() as m:
        if stdin is not None:
            m.setattr(sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(stdin)))
        al.main([str(a) for a in argv])
    return said.getvalue()


def test_the_same_rater_twice(test):
    files = bundle(panel(test, 1, 1))
    files['results/listening_R001_copy.json'] = files['results/listening_R001.json']
    refuses(lambda: al.load_export(files, test[0]), 'R001', 'twice')


def test_an_export_that_is_not_complete(test):
    res = panel(test, 2, 1)
    raters = listed(res, R007=('open', 'A', True))                   # who never agreed has no results file
    for clips in (True, False):
        def load(files):
            return al.load_export(files, test[0], clips)
        got, people, status = load(bundle(res, raters))
        assert (list(got), len(people), status['codes']['issued']) == (['R001', 'R002', 'R003'], 4, 7)
        for name in ('raters.json', 'status.json'):
            refuses(lambda: load({k: v for k, v in bundle(res).items() if k != name}), 'holds no', name)
        short = {k: v for k, v in bundle(res).items() if 'R002' not in k}
        refuses(lambda: load(short), 'R002', 'completed sessions only')
        refuses(lambda: load(bundle(res, raters[1:])), 'R001', 'deleted since')
        refuses(lambda: load(bundle(res, [dict(raters[0], consent_at=None), *raters[1:]])), 'R001')
        for change in ({'half': 'B'}, {'route': 'invite'}):
            refuses(lambda: load(bundle(res, [dict(raters[0], **change), *raters[1:]])), 'R001', 'half or the route')


# ── the close (§7.1) ─────────────────────────────────────────

def test_times():
    assert al.when('2027-01-31T23:59') == al.when('2027-01-31T16:59:00.000Z') == al.LAST_CLOSE
    assert al.clock(al.when('2027-01-31T17:00:00Z')) == '01 Feb 2027, 00:00 (+07:00)'


def test_what_the_final_analysis_asks_of_the_close(test):
    key, late, early = test[0], al.LAST_CLOSE, al.when('2027-01-20T12:00')

    def close(a, b, closed, made=None, deleted=0, change=None, on=False, **codes):
        res = panel(test, a, b)
        for r, v in (change or {}).items():
            res[r].update(v)
        people = listed(res, **codes)
        status = {'open_registration': on, 'codes': {'issued': len(people) + deleted}}
        return al.after_the_close(res, key, people, status, closed, made or closed + al.GRACE)
    assert [len(x) for x in close(1, 0, late)[:2]] == [1, 1]         # at the last close, with whoever there is
    refuses(lambda: close(10, 10, late, on=True), 'not closed')
    refuses(lambda: close(10, 10, late + timedelta(minutes=1)), '31 Jan 2027, 23:59')
    refuses(lambda: close(10, 10, late, made=late + timedelta(days=3, seconds=-1)), '3 days of grace')

    # an earlier close is the stopping rule's: 10 kept raters in each half, but for those deleted since
    assert len(close(10, 10, early)[0]) == 20 and close(10, 10, early, deleted=3)[3] == 0
    refuses(lambda: close(10, 9, early), '10 and 9 raters are kept')
    refuses(lambda: close(12, 9, early), '12 and 9 raters are kept')
    refuses(lambda: close(10, 10, early, change={'R001': {'headphone': {'attempts': [], 'passed': False}}}), '9 and 10')
    for a, b in ((10, 9), (9, 10)):
        res, _, _, missing = close(a, b, early, deleted=1)
        assert (len(res), missing) == (19, 1)
    refuses(lambda: close(9, 9, early, deleted=1), '9 and 9')
    assert close(9, 9, early, deleted=2)[3] == 2 and close(9, 9, late, deleted=2)[3] == 0

    # a session counts if it began before the close: an invitation may be used after it
    begun = {'R001': {'started': '2027-01-20T12:00:00+07:00', 'route': 'invite'},
             'R002': {'started': '2027-01-20T04:59:59.999Z'}}
    res, people, n, _ = close(11, 10, early, change=begun)
    assert n == 1 and len(res) == len(people) == 20 and 'R001' not in res and 'R002' in res
    assert {x['rater_id'] for x in people} == set(res)
    refuses(lambda: close(10, 10, early, change=begun), '9 and 10')  # nor does it count for the stopping rule

    # nobody can register once registration is closed, so an earlier time is wrong, however many raters are left
    last = {'R011': {'started': '2027-01-20T12:00:00+07:00'}}
    refuses(lambda: close(11, 10, early, change=last, deleted=9), 'R011 registered after 20 Jan 2027, 12:00')
    assert len(close(11, 10, early + timedelta(minutes=1), change=last)[0]) == 21
    assert close(10, 10, early, R030=('invite', 'A', False, '2027-01-22T00:00:00Z'))[2] == 0     # a code nobody used
    last['R011']['started'] = '2027-01-31T23:59:00+07:00'            # but the last close is a rule, not an event
    assert close(11, 10, late, change=last)[2] == 1
    refuses(lambda: close(11, 10, late - timedelta(minutes=1), change=last), 'R011 registered after')


def test_an_early_close_counts_the_screened_raters(test):
    res, early = panel(test, 10, 10), al.when('2027-01-20T12:00')
    gold = [x for x in res['R001']['responses']['mos'] if test[0]['trials'][x['tid']]['kind'] == 'gold']
    for x in gold[:3]:
        x['rating'] = 1                                              # answered every trial, but excluded by rule 2
    status = {'open_registration': False, 'codes': {'issued': 20}}
    refuses(lambda: al.after_the_close(res, test[0], listed(res), status, early, early + al.GRACE), '9 and 10')


@pytest.mark.parametrize('text', ['2027-01-31', '2027-W04-7', '2027-01-31T23', '31 Jan 2027 23:59', '2027-02-31T10:00',
                                  ''])
def test_the_close_needs_a_date_and_a_time_of_day(text, capsys):
    with pytest.raises(SystemExit):
        al.main(['final', '--export', '-', '--closed', text])
    assert 'argument --closed: invalid' in capsys.readouterr().err
    assert al.closing('2027-01-31T23:59') == al.closing('2027-01-31 16:59:00Z') == al.LAST_CLOSE


def test_the_report_tells_of_raters_missing_after_an_early_close(test):
    o, _ = sentences(test, panel(test, 8, 8))
    said = 'takes 10 kept raters in each half (§7.1), but 4 of these are missing here'
    assert said in report(o, missing=4) and 'closed early' not in report(o)


# ── from files to the report ─────────────────────────────────

def files(test, tmp_path, res, **more):
    """Every input of a final run, with made-up rows: the arguments of the command."""
    key, _, doc = json.loads(json.dumps([test[0], None, test[2]]))
    mr, v1 = tmp_path / 'mr', tmp_path / 'v1'
    pids = {s: [it['pair_id'] for it in doc['items'] if it['set'] == s] for s in bs.SETS}
    has_p = {it['pair_id'] for it in doc['items'] if it['has_P']}
    rows = {}

    def add(path, row):
        rows.setdefault(Path(path), []).append(json.dumps(row))
    for s in bs.SETS:
        for k, c in enumerate(al.CONVERTED):
            tree, system = bs.SYSTEMS[c]
            for j, p in enumerate(pids[s] + [f'{s}__other']):
                add(bs.rows_path(tree, s, mr / 'm', v1 / 'm'),
                    {'pair_id': p, 'system': system, 'utmos': 2 + k + j / 100, 'sim_wavlm': k / 10 + j / 1000})
                add(mr / 'dnsmos' / f'{s}_30_{system}.jsonl', {'pair_id': p, 'system': system, 'P808': 3 + k / 10})
                add((mr if c == 'mvc_v1' else v1) / 'x2/ecapa' / f'{s}_30.jsonl',
                    {'pair_id': p, 'system': system, 'sim_ecapa': 0.1 + k / 10 + j / 1000})
        for p in pids[s]:
            add(v1 / 'x2/ecapa' / f'{s}_30.jsonl', {'pair_id': p, 'system': 'source_copy', 'sim_ecapa': 0.1})
            if p in has_p:
                add(v1 / 'x2/ecapa' / f'{s}_30.jsonl', {'pair_id': p, 'system': 'target_copy', 'sim_ecapa': 0.6})
        add(bs.rows_path('t4', s, mr / 'm', v1 / 'm'), {'pair_id': pids[s][0], 'system': 'freevc', 'utmos': None})
    for path, lines in rows.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines) + '\n')
    for c in al.CONVERTED:
        doc['inputs']['rows'][c] = {s: {'sha256': bs.sha256(bs.rows_path(bs.SYSTEMS[c][0], s, mr / 'm', v1 / 'm'))}
                                    for s in bs.SETS}
    private = tmp_path / 'private'
    private.mkdir()
    (private / 'items.json').write_text(json.dumps(doc))
    key['items_sha256'] = bs.sha256(private / 'items.json')
    (private / 'key.json').write_text(json.dumps(key))
    (tmp_path / 'manifest.json').write_text(json.dumps({'items_sha256': key['items_sha256'],
                                                        'key_sha256': bs.sha256(private / 'key.json')}))
    folder = export(tmp_path / EXPORTED, bundle(res, **more))
    return ['final', '--export', str(folder), '--closed', CLOSED, '--key', str(private / 'key.json'),
            '--items', str(private / 'items.json'), '--manifest', str(tmp_path / 'manifest.json'),
            '--mvc_results', str(mr), '--journal_results', str(v1), '--out', str(tmp_path / 'out'),
            '--ratings', str(tmp_path / 'ratings.csv')]


def results(tmp_path):
    return (json.loads((tmp_path / 'out.json').read_text()), (tmp_path / 'out.md').read_text(),
            list(csv.DictReader(io.StringIO((tmp_path / 'ratings.csv').read_text()))),
            (tmp_path / 'ratings_listeners.md').read_text())


def uneven(b, c, i):
    """Means that differ between the sets and the gender strata, and not by the same amount for every condition."""
    k = {'nat': 0.2, 'mvc_v1': 1, 'crtal': -0.6, 'seedvc': 0.4, 'knnvc': -1, 'src': 0.1}[c]
    return MEAN[b][c] - 0.3 + k * (0.5 * ('ltc2k' in i) + 0.35 * (i.split('__')[1][:3] in bs.CROSS))


@pytest.fixture(scope='module')
def run(test, tmp_path_factory):
    """(folder, raters, argv, o, report, ratings, listeners) of a complete run: 8 raters kept in half A and 9 in half B,
    one of them by an invite code; R002 left before the six questions, R018 in the SMOS block, R019 failed an attention
    trial, R020 the sound check, R021 began after the close, the owner of R022 never agreed, R003 was disabled later,
    and 2 raters were deleted."""
    tmp = tmp_path_factory.mktemp('run')
    rs = [rater(test, n, 'AB'[n % 2], rate=uneven, route='invite' if n == 5 else 'open',
                hearing='Yes' if n == 4 else 'No') for n in range(1, 18)]
    rs += [rater(test, 18, 'A', stop=5), rater(test, 19, 'A', change={('smos', 'attention'): [1]}),
           rater(test, 20, 'B', headphone=False, stop=0), rater(test, 21, 'B')]
    rs[1].update(completed=None, background=None)
    rs[18].update(finished='2027-01-05T08:00:00.000Z')               # a long session, but not of a kept rater
    rs[19].update(completed='2027-01-05T02:04:00.000Z')              # the site sets it after a failed sound check too
    rs[19]['responses']['mos'] = []
    rs[20]['started'] = '2027-01-31T17:00:00.000Z'
    res = checked(test, *rs)
    argv = files(test, tmp, res, raters=listed(res, disabled=('R003',), R022=('open', 'A', False)), deleted=2)
    assert 'written' in said_by(argv)
    return tmp, rs, argv, *results(tmp)


def test_the_inputs_of_a_complete_run(run):
    tmp, rs, argv, o, md, _, _ = run
    named = [tuple(x) for x in o['inputs']]
    together = subprocess.run('shasum -a 256 results/* | shasum -a 256', shell=True, cwd=tmp / EXPORTED,
                              capture_output=True, text=True).stdout
    assert named[2] == (f'export/{EXPORTED}/results/*', together.split()[0])
    assert {'key.json', 'items.json', 'manifest.json', f'export/{EXPORTED}/raters.json',
            f'export/{EXPORTED}/status.json'} <= {k for k, _ in named}
    given = [p for d in (EXPORTED, 'private', 'mr', 'v1') for p in (tmp / d).rglob('*.json*')]
    assert sorted(v for _, v in named[:2] + named[3:]) == sorted(
        bs.sha256(p) for p in [*given, tmp / 'manifest.json'] if p.parent.name != 'results')
    assert all(f'- `{k}`: {v}\n' in md for k, v in named) and str(tmp) not in md and str(tmp) not in json.dumps(o)
    assert o['script_sha256'] == bs.sha256(al.__file__) and o['script_sha256'] in md
    assert 'DRY RUN' in md and 'nan' not in md.lower() and 'None' not in md
    assert f'numpy {np.__version__}' in md
    refuses(lambda: al.main(argv), 'exists')                         # once


def test_what_the_repository_gets(run):
    """The report and the .json name no rater but the disabled one, and the .json has no part unknown to this test."""
    _, _, _, o, md, _, listeners = run
    assert set(re.findall(r'R\d{3}', md + json.dumps(o))) == {'R003'} and not re.search(r'R\d{3}', listeners)
    assert set(o) == {
        'script_sha256', 'stats_sha256', 'dry_run', 'closed', 'exported', 'late', 'missing', 'raters', 'kept_per_half',
        'codes', 'lt', 'mixed', 'levels', 'diffs', 'smos_by_gender', 'coverage', 'ecapa_coverage', 'ecapa_coverage_980',
        'agreement', 'sensitivity', 'lt_per_set', 'routes', 'items', 'disabled_in_export', 'wording', 'inputs',
        'versions'}
    assert all(set(x) == {'halves', 'lt'} for x in o['routes'].values())
    for word in ('hearing:', 'english:', 'age:', 'Session: median', 'Plays per trial:'):
        assert word not in md


def test_the_json_has_no_more_decimals_than_the_report(run):
    """With all of them, the version from before a withdrawal would give back the ratings of the rater who withdrew."""
    def numbers(x, name=''):
        for k, v in x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ():
            yield from [(k, v)] if isinstance(v, float) else numbers(v, k)
    found = list(numbers({k: v for k, v in run[3].items() if not k.startswith('ecapa')}))
    assert len(found) > 400 and all(v == round(v, 4 if k == 'p' else 2) for k, v in found)
    x = {'est': 0.11234, 'lo': 0.00131, 'hi': 0.21256, 'se': 0.05678, 'p': 0.04123}             # the limit is not 0
    assert al.rounded({'LT-1': x, 'ecapa': 0.12345, 'ids': ['R001', 0.12345, 3, None, True]}) == {
        'LT-1': {'est': 0.112, 'lo': 0.001, 'hi': 0.213, 'se': 0.06, 'p': 0.0412}, 'ecapa': 0.12345,
        'ids': ['R001', 0.12, 3, None, True]}
    assert al.ci(x) == al.ci(al.rounded(x)) == '0.112 [0.001, 0.213]' and str(al.rounded(-0.001)) == '0.0'


def test_a_complete_run_after_an_early_close(test, tmp_path):
    argv = files(test, tmp_path, panel(test, 10, 9), deleted=1)
    argv[argv.index('--closed') + 1] = '2027-01-20T12:00'
    said_by(argv)
    o, md, *_ = results(tmp_path)
    assert o['missing'] == 1 and 'but 1 of these are missing here' in md


def test_the_ratings_for_publication(test, run):
    _, rs, _, _, _, rows, _ = run
    trials = test[0]['trials']
    assert list(rows[0]) == ['rater_id', 'route', 'half', 'kept', 'excluded_by_rules', 'block', 'position', 'trial',
                             'kind', 'item', 'set', 'genders', 'condition', 'rating']
    # R018 stopped, R020 failed the sound check, R021 came after the close: their answers are not used, so not given out
    want = []
    for r in [*rs[:17], rs[18]]:
        for b in ('mos', 'smos'):
            for k, x in enumerate(r['responses'][b], 1):
                t = trials[x['tid']]
                want.append([r['rater_id'], r['route'], r['half'], *(('0', '4') if r is rs[18] else ('1', '')), b,
                             str(k), x['tid'], t['kind'], t['pair_id'], t['set'], t['genders'], t['condition'],
                             str(x['rating'])])
    assert len(want) == 18 * 180 and [list(r.values()) for r in rows] == want


def test_no_rating_of_a_rater_who_failed_the_sound_check_or_stopped_is_given_out(test):
    for r, n in ((rater(test, 1, 'A', headphone=False), 0), (rater(test, 1, 'A', stop=97), 0),
                 (rater(test, 1, 'A', change={('mos', 'attention'): [1]}), 180)):
        assert len(list(al.rating_rows(checked(test, r), test[0]))) == n


def direct(rows, key):
    """level(block, condition, part): the mean over the items of each item's mean over the kept raters (§9.1), from the
    published ratings."""
    items = {it['pair_id']: it for it in key['items']}
    by = {}
    for r in rows:
        if r['kept'] == '1' and r['kind'] in ('main', 'gold', 'gold_src'):
            by.setdefault((r['block'], r['condition'], r['item']), []).append(int(r['rating']))

    def level(block, c, part):
        use = [p for p, it in items.items() if part in (
            'pooled', it['set'], 'same' if it['genders'][0] == it['genders'][2] else 'cross')]
        assert len(use) == (32 if part == 'pooled' else 16)
        return sum(sum(by[block, c, p]) / len(by[block, c, p]) for p in use) / len(use)
    return level


COLUMNS = {'Pooled': 'pooled', 'VCTK-2k': 'vctk2k', 'LTC-2k': 'ltc2k', 'Same gender': 'same', 'Cross gender': 'cross'}
NAMES = {'natural target': 'nat', 'mvc_v1': 'mvc_v1', 'CRT-AL': 'crtal', 'Seed-VC': 'seedvc', 'kNN-VC': 'knnvc',
         'natural source': 'src'}


def test_every_level_and_difference_of_the_report(test, run):
    *_, o, md, rows, _ = run
    level, shown = direct(rows, test[0]), []

    def cell(text, want, x):
        assert text == al.ci(x) and x['lo'] <= x['est'] <= x['hi']
        assert float(text.split(' ')[0]) == pytest.approx(want, abs=0.00501)
        shown.append(text)
    for title, b in (('MOS (naturalness)', 'mos'), ('SMOS (similarity to the target speaker)', 'smos')):
        levels, diffs = tables(md, title)
        assert list(levels) == [n for n in NAMES if b == 'smos' or n != 'natural source']
        for name, row in levels.items():
            assert list(row) == list(COLUMNS)[:5 if b == 'smos' else 3]
            for column, text in row.items():
                c, part = NAMES[name], COLUMNS[column]
                cell(text, level(b, c, part), o['levels'][b][c][part])
        lt = {'mos': 'LT-1', 'smos': 'LT-2'}[b]
        assert list(diffs) == [f'mvc_v1 - CRT-AL ({lt})', 'mvc_v1 - Seed-VC', 'mvc_v1 - kNN-VC',
                               'mvc_v1 - natural target', 'CRT-AL - natural target']
        for name, row in diffs.items():
            assert list(row) == ['Pooled', 'VCTK-2k', 'LTC-2k']
            x, y = (NAMES[n.split(' (')[0]] for n in name.split(' - '))
            for column, text in row.items():
                part = COLUMNS[column]
                got = o['diffs'][b][f'{x} - {y}'][part] if y != 'crtal' else (
                    o['lt']['rows'][lt] if part == 'pooled' else o['lt_per_set'][lt][part])
                cell(text, level(b, x, part) - level(b, y, part), got)
    (by_gender,) = tables(md, 'SMOS by gender stratum')
    assert list(by_gender) == ['mvc_v1 - CRT-AL', 'mvc_v1 - Seed-VC', 'mvc_v1 - kNN-VC']
    for name, row in by_gender.items():
        for column, text in row.items():
            y, part = NAMES[name.split(' - ')[1]], COLUMNS[column]
            cell(text, level('smos', 'mvc_v1', part) - level('smos', y, part),
                 o['smos_by_gender'][f'mvc_v1 - {y}'][part])
    (coverage,) = tables(md, 'Coverage of the way from the source to the target speaker')
    assert list(coverage) == ['mvc_v1', 'CRT-AL', 'Seed-VC', 'kNN-VC']
    for k, (name, row) in enumerate(coverage.items()):
        for column, part in zip(('Listeners, pooled', *list(COLUMNS)[1:]), COLUMNS.values(), strict=True):
            c, s, n = (level('smos', v, part) for v in (NAMES[name], 'src', 'nat'))
            cell(row[column], (c - s) / (n - s), o['coverage'][NAMES[name]][part])
        # ECAPA: source 0.1, target 0.6, system 0.1 + k / 10 + j / 1000 on the 7 items (j) with a parallel recording
        js = [j for j, it in enumerate(x for x in test[0]['items'] if x['set'] == 'vctk2k') if it['has_P']]
        assert len(js) == 15 and row['ECAPA, the items'] == al.f((k / 10 + sum(js) / len(js) / 1000) / 0.5)
        assert row['ECAPA, 980 pairs'] == ('0.522', '0.070', '0.943', '0.834')[k]
    assert len(set(shown)) > 0.95 * len(shown)                       # a swapped column or row would show


def test_the_main_table_of_the_report(run):
    *_, o, md, _, _ = run
    (rows,) = tables(md, 'mvc_v1 against the other systems')
    assert list(rows) == ['LT-1: MOS, mvc_v1 - CRT-AL', 'LT-2: SMOS, mvc_v1 - CRT-AL', 'SMOS, mvc_v1 - Seed-VC',
                          'SMOS, mvc_v1 - kNN-VC', 'MOS, mvc_v1 - Seed-VC', 'MOS, mvc_v1 - kNN-VC']
    for h in al.LT:
        x, m = o['lt']['rows'][h], o['mixed'][h]
        row = next(v for k, v in rows.items() if k.startswith(h))
        assert list(row.values()) == [al.ci(x), al.f(x['se']), f'{x["p"]:.4f}', x['decision'],
                                      f'{m["mu"]:.2f} [{m["lo"]:.2f}, {m["hi"]:.2f}]']
        assert x['decision'] == 'mvc_v1 higher' and x['reject'] is True
    assert o['lt']['rows']['LT-1']['est'] != o['lt']['rows']['LT-2']['est']
    for name, row in rows.items():
        if 'LT-' not in name:
            b, y = name.split(', ')[0].lower(), NAMES[name.split(' - ')[1]]
            x = o['diffs'][b][f'mvc_v1 - {y}']['pooled']
            assert list(row.values()) == [al.ci(x), al.f(x['se']), '–', 'descriptive', '–']


def test_the_rest_of_the_report(run):
    _, rs, _, o, md, _, listeners = run
    assert ('Collection closed on 31 Jan 2027, 23:59 (+07:00); the export was made on 04 Feb 2027, 10:00 (+07:00). '
            'Kept: 17 raters (half A 8, half B 9; target 10, at least 8 for a decision). Codes issued: 24 of at most '
            '500, deleted ones included.') in md
    (flow,) = tables(md, 'Raters')
    a, b = ({k: int(v[f'Half {h}']) for k, v in flow.items()} for h in 'AB')
    assert counts(a, issued=11, used=10, agreed=10, passed=10, completed=9, kept=8, rule4=1, rule5=1)
    assert counts(b, issued=10, used=10, agreed=10, passed=9, completed=9, kept=9, rule1=1, rule5=1)
    assert 'because they began after the close (§7.1): 1.' in md and 'whose code is disabled: R003.' in md

    (agreement,) = tables(md, 'Agreement with the objective scores')
    for (name, row), x in zip(agreement.items(), o['agreement'].values(), strict=True):
        assert list(row.values()) == [al.ci(x['rho']), '128', al.ci(x['tau'])] and 'and' in name
    assert list(agreement) == ['MOS and UTMOS', 'MOS and DNSMOS P808', 'SMOS and WavLM-SV SIM', 'SMOS and ECAPA SIM']

    (variants,) = tables(md, 'Sensitivity analyses')
    assert len(variants) == 5
    for name, row in variants.items():
        x = o['sensitivity'][name]
        cells = list(row.values())
        if 'answered' in name:                                       # no number that tells whose answers are missing
            assert cells == ['not given', 'mvc_v1 higher', 'mvc_v1 higher', 'none']
            assert set(x) == {'decisions', 'changed'}
        else:
            lt = [x['rows'][h] for h in al.LT]
            assert cells == [f'{x["n"]["A"]} / {x["n"]["B"]}',
                             *(f'{al.ci(v)}, p {v["p"]:.4f}: {v["decision"]}' for v in lt), 'none']
    assert next(v for k, v in variants.items() if 'ignored' in k)['Raters A / B'] == '9 / 9'

    routes = md.split('## By access route\n')[1].split('\n## ')[0]
    invite, open_ = routes.split('### open')
    lt = o['routes']['open']['lt']
    assert 'LT-1 n/a, LT-2 n/a' in invite and f'LT-1 {al.ci(lt["LT-1"])}, LT-2 {al.ci(lt["LT-2"])} on' in open_

    assert 'are in a file of their own' in md.split('## Sessions and listeners\n')[1].split('\n## ')[0]
    got = shown(listeners)                                           # one rater by invitation, so nothing by route
    assert list(got)[1:] == ['Kept raters: 17'] and 'by access route, because one of them has fewer than 10' in got['']
    for line in ('- Session: median 65 min from the consent to the last rating, pauses included (65 to 65); median 50 '
                 'min on the trial screens.', '- english: Advanced (16), not answered (1)',
                 '- Plays per trial: MOS clip mean 1.50, at most 2; SMOS reference mean 1.00, at most 1; SMOS sample '
                 'mean 2.00, at most 2.'):
        assert line in got['Kept raters: 17']
    items = md.split('## Items\n')[1].split('\n## ')[0]
    assert 'cut to 10 s (4): ltc2k__F2F_3, ltc2k__F2M_3, ltc2k__M2F_3, ltc2k__M2M_3.' in items
    assert 'VCTK-2k vctk2k__M2M_3; LTC-2k 16 of 16' in items


def test_the_numbers_of_the_report_stand_in_their_own_cells(test):
    o, _ = sentences(test, panel(test, 8, 8))
    for h, p, se, mu in (('LT-1', 0.0123, 0.456, 1.5), ('LT-2', 0.0345, 0.678, 2.5)):
        o['lt']['rows'][h].update(p=p, se=se)
        o['mixed'][h].update(mu=mu)
    o['coverage']['crtal']['same'].update(replicates_undefined=12, replicates_nat_below_src=345)
    md = report(o)
    (rows,) = tables(md, 'mvc_v1 against the other systems')
    one, two = (next(list(v.values()) for k, v in rows.items() if k.startswith(h)) for h in al.LT)
    assert one[1:3] == ['0.46', '0.0123'] and two[1:3] == ['0.68', '0.0345']
    assert one[4].startswith('1.50 [') and two[4].startswith('2.50 [')
    assert 'The author chose to confirm only against CRT-AL (addendum §1); every other comparison is descriptive.' in md
    assert 'undefined in at most 12 of the 10000 replicates' in md and 'below the source in at most 345 of them' in md


def test_an_interval_that_ends_at_0_contains_0(test):
    o, _ = sentences(test, panel(test, 8, 8))
    for lo, hi in ((0.0, 0.4), (-0.4, 0.0), (-0.1, 0.2)):
        o['diffs']['mos']['mvc_v1 - knnvc']['pooled'].update(est=(lo + hi) / 2, lo=lo, hi=hi)
        said = next(x for x in al.wording(o) if x.startswith('MOS') and 'kNN-VC' in x)
        assert said.startswith('MOS, mvc_v1 - kNN-VC: ') and said.endswith('the interval contains 0.')


def test_a_report_with_enough_raters_on_both_routes_and_changed_decisions(test):
    rs = [rater(test, n, 'AB'[n % 2], route='open' if n < 11 else 'invite', hearing='Yes' if n == 1 else 'No')
          for n in range(1, 21)]
    o, _ = sentences(test, checked(test, *rs))
    name = next(k for k in o['sensitivity'] if 'hearing' in k)
    o['sensitivity'][name].update(changed=['LT-2'], decisions={'LT-1': 'mvc_v1 higher', 'LT-2': 'no difference shown'})
    (rows,) = tables(report(o), 'Sensitivity analyses')
    assert list(rows[name].values()) == ['not given', 'mvc_v1 higher', 'no difference shown', 'LT-2']
    assert 'no decision that a variant could change' not in report(o)
    o, _ = sentences(test, checked(test, *rs[:14]))
    assert 'no decision that a variant could change' in report(o)
    open_only, _ = sentences(test, checked(test, *rs[:10]))
    assert 'No rater came by the invite route.' in report(open_only)


def test_the_published_files_do_not_tell_who_gave_which_answer(test, tmp_path):
    """The answers of one kept rater to the six questions are exchanged with those of another one of the half and the
    route: nothing that is published changes, but for the checksum of the results files."""
    out = []
    for name, who in (('a', 'R002'), ('b', 'R006')):
        (tmp_path / name).mkdir()
        rs = [rater(test, n, 'AB'[n % 2], rate=uneven) for n in range(1, 18)]
        for r in rs:
            if r['rater_id'] == who:
                r['background'].update(hearing='Yes', english='Basic', device='Other', previous_test='Yes', age='45–54')
        said_by(files(test, tmp_path / name, checked(test, *rs)))
        o, md, rows, listeners = results(tmp_path / name)
        hashes = {v for _, v in o.pop('inputs')}
        for v in hashes:
            md = md.replace(v, '')
        out.append((o, md, rows, listeners, hashes))
    (a, b) = out
    assert a[:4] == b[:4] and len(a[4] - b[4]) == 1
    assert '- english: Advanced (16), Basic (1)' in a[3]


def test_the_export_as_a_stream(test, run, tmp_path):
    tmp, _, argv, *got = run
    data = stream(tmp / EXPORTED)
    more = [*argv[:1], '--export', '-', *argv[3:-4], '--out', str(tmp_path / 'out'), '--ratings',
            str(tmp_path / 'ratings.csv')]
    said_by(more, stdin=data)
    assert list(results(tmp_path)) == got
    for broken in (b'', data[:100], data[:len(data) // 2]):
        for f in tmp_path.iterdir():
            f.unlink()
        refuses(lambda: said_by(more, stdin=broken), 'ERROR')
        assert not list(tmp_path.iterdir())
    for name in ('x', 'y'):
        export(tmp_path / 'two' / name, bundle(panel(test, 1, 0)))
    two = io.BytesIO()
    with tarfile.open(fileobj=two, mode='w|') as tar:
        tar.add(tmp_path / 'two/x', 'x')
        tar.add(tmp_path / 'two/y', 'y')
    refuses(lambda: said_by(more, stdin=two.getvalue()), '2 folders')


def test_a_stream_cut_off_anywhere_is_refused_or_complete(test, tmp_path):
    data = stream(export(tmp_path / EXPORTED, bundle(panel(test, 1, 1))))

    def load(d):
        with pytest.MonkeyPatch.context() as m:
            m.setattr(sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(d)))
            return al.load_export(al.read_export('-')[1], test[0], clips=False)
    whole, refused = load(data), 0
    cuts = (*range(0, len(data), 512), *range(1, len(data), 4999))   # between the blocks of the tar format, and within
    for at in cuts:
        try:
            assert load(data[:at]) == whole
        except SystemExit:
            refused += 1
    assert refused > 0.6 * len(cuts)


def test_nothing_is_written_unless_everything_is(test, tmp_path, monkeypatch):
    argv = files(test, tmp_path, panel(test, 1, 1))

    def written():
        return [p.name for p in tmp_path.iterdir() if p.suffix in ('.md', '.csv') or p.name == 'out.json']
    with monkeypatch.context() as m:
        m.setattr(al, 'render', lambda o: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            al.main(argv)
    assert written() == []
    for flag, name in (('--ratings', 'ratings.csv'), ('--out', 'out')):
        wrong = list(argv)
        wrong[wrong.index(flag) + 1] = str(tmp_path / 'no/such' / name)
        refuses(lambda: al.main(wrong), 'no folder')
        assert written() == []
    for name in ('out.md', 'out.json', 'ratings.csv', 'ratings_listeners.md'):       # one of them is enough to stop
        (tmp_path / name).write_text('old')
        refuses(lambda: al.main(argv), name, 'exists')
        assert written() == [name] and (tmp_path / name).read_text() == 'old'
        (tmp_path / name).unlink()
    (tmp_path / EXPORTED).rename(tmp_path / 'export')
    refuses(lambda: al.main([*argv[:2], str(tmp_path / 'export'), *argv[3:]]), 'not a name the site gives')
    refuses(lambda: al.main([*argv[:2], str(tmp_path / 'gone_20270204-030000'), *argv[3:]]), 'raters.json')
    (tmp_path / 'manifest.json').unlink()
    refuses(lambda: al.main(argv), 'no file', 'manifest.json')
    assert written() == []


def test_inputs_that_do_not_belong_together(test, tmp_path):
    argv = files(test, tmp_path, panel(test, 1, 1))
    items, manifest = tmp_path / 'private/items.json', tmp_path / 'manifest.json'

    def changed(path, change, *words):
        old = path.read_text()
        assert change(old) != old
        path.write_text(change(old))
        refuses(lambda: al.main(argv), *words)
        path.write_text(old)
    changed(items, lambda t: t + ' ', 'do not belong together')
    changed(tmp_path / 'private/key.json', lambda t: t + ' ', 'do not belong together')
    changed(manifest, lambda t: json.dumps({**json.loads(t), 'items_sha256': 'x'}), 'do not belong together')
    changed(Path(bs.rows_path('mvc', 'vctk2k', tmp_path / 'mr/m', '')), lambda t: t + '\n',
            'not the file the items were drawn from')
    dns = tmp_path / 'mr/dnsmos/ltc2k_30_knnvc.jsonl'
    changed(dns, lambda t: t.replace('"P808": 3.3', '"P808": NaN', 1), 'no P808')
    changed(dns, lambda t: t.split('\n', 1)[1], 'DNSMOS P808: no row')
    changed(dns, lambda t: t + t.split('\n', 1)[0] + '\n', 'two rows')
    ecapa = tmp_path / 'v1/x2/ecapa/vctk2k_30.jsonl'
    for row in ('source_copy', 'target_copy'):
        changed(ecapa, lambda t: '\n'.join([x for x in t.split('\n') if row not in x or 'M2M_2' not in x]),
                'ECAPA SIM: no row', 'vctk2k__M2M_2', row)
    assert not (tmp_path / 'out.md').exists() and not (tmp_path / 'ratings.csv').exists()
    said_by(argv)                                                    # and with everything as it was, it runs


# ── the screening mode ───────────────────────────────────────

def blind(key):
    """The key without a condition."""
    return {**key, 'trials': {k: {a: b for a, b in t.items() if a != 'condition'} for k, t in key['trials'].items()},
            'clips': {}}


def test_the_screening_mode_says_kept_or_excluded_and_nothing_else(test, tmp_path):
    rs = [rater(test, 1, 'A'), rater(test, 2, 'B', change={('mos', 'gold'): [1] * 5, ('smos', 'attention'): [1]}),
          rater(test, 3, 'B', stop=0)]
    status = {'open_registration': True, 'codes': {'issued': 3, 'max': 500}}
    folder = export(tmp_path / EXPORTED, bundle(checked(test, *rs), status=status))
    (tmp_path / 'key.json').write_text(json.dumps(blind(test[0])))   # it reads no condition (§8)
    argv = ['screen', '--export', folder, '--key', tmp_path / 'key.json']
    said = said_by(argv)
    assert said.split('\n') == [
        'R001 (half A): kept',
        'R002 (half B): excluded: rated natural target speech 2 or lower on more than 2 of the 16 gold trials; gave '
        'another answer than the one asked on an attention trial',
        '3 raters in the export, 2 have answered every trial. Kept: half A 1, half B 0. The stopping rule (at least 10 '
        'in each half) is not met.', '']
    assert said_by([*argv[:2], '-', *argv[3:]], stdin=stream(folder)) == said


@pytest.mark.parametrize('a, b, met', [(10, 10, True), (12, 10, True), (10, 9, False), (9, 10, False), (14, 8, False)])
def test_the_stopping_rule_asks_10_of_each_half(test, tmp_path, a, b, met):
    folder = export(tmp_path / EXPORTED, bundle(panel(test, a, b)))
    (tmp_path / 'key.json').write_text(json.dumps(blind(test[0])))
    said = said_by(['screen', '--export', folder, '--key', tmp_path / 'key.json'])
    assert (f'Kept: half A {a}, half B {b}. The stopping rule (at least 10 in each half) is '
            f'{"met" if met else "not met"}.\n') in said


def test_the_frozen_statistics_module(monkeypatch):
    assert bs.sha256(al.stats.__file__) == al.STATS_SHA256
    monkeypatch.setattr(al, 'STATS_SHA256', '0' * 64)
    refuses(lambda: al.main(['screen', '--export', 'x', '--key', 'y']), 'not the frozen version')


# ── get_export.sh and the commands of README.md ──────────────

README = (Path(al.HERE) / 'README.md').read_text(encoding='utf-8')
STUBS = {'ssh': '[ "$1" = u@h ] || exit 5; shift; exec "$@"', 'sudo': 'exec "$@"',
         'k3s': '[ "$FAIL" = k3s ] && { echo "no cluster" >&2; exit 1; }; printf 10.0.0.1',
         'curl': '''
for a in "$@"; do case "$a" in
  *SECRET*) echo "the token is on the command line" >&2; exit 9;;
  @*) grep -q "^Authorization: Bearer SECRET$" "${a#@}" && token=1;; esac; done
[ "$token" ] || exit 8
url="${@: -1}"; what=${url##*/}
[ "$url" = "http://10.0.0.1:8790/listening-test/api/admin/$what" ] || exit 7
[ "$FAIL" = "$what" ] && { echo "curl: (22) $what" >&2; exit 22; }
case "$what" in
  export) case "$*" in *\'{"completed_only": false}\'*) ;; *) exit 6;; esac
          cp -R "$MADE" "$DATA/export/"; printf \'{"ok":true,"dir":"/data/export/%s","raters":2}\' "${MADE##*/}";;
  raters|status) cat "$MADE.$what";;
esac'''}


@pytest.fixture
def server(test, tmp_path):
    """Stand-ins for ssh, sudo, k3s and the admin API, and the data folder of a server with an older export in it.
    run(command, fail): a command with get_export.sh in it, in which the step called fail goes wrong."""
    name, files = '23e5c246deb05ba3_20270120-050607', bundle(panel(test, 1, 1))
    made, data = tmp_path / 'made' / name, tmp_path / 'data'
    made.parent.mkdir()
    for k in ('raters', 'status'):
        (made.parent / f'{name}.{k}').write_bytes(files.pop(f'{k}.json'))
    export(made, files)
    export(data / 'export/older', {})
    (data / 'admin_token').write_text('SECRET')
    (data / 'private').mkdir()
    (data / 'private/key.json').write_text(json.dumps(test[0]))
    script = (Path(al.HERE) / 'get_export.sh').read_text()
    assert script.count('/var/lib/ceai-mos') == 1
    (tmp_path / 'bin').mkdir()
    for k, v in {**{k: f'#!/bin/bash\n{v}\n' for k, v in STUBS.items()},
                 'get_export.sh': script.replace('/var/lib/ceai-mos', str(data))}.items():
        (tmp_path / 'bin' / k).write_text(v)
        (tmp_path / 'bin' / k).chmod(0o755)
    env = {'PATH': f'{tmp_path / "bin"}:{os.environ["PATH"]}', 'CEAI_VM': 'u@h', 'MADE': str(made), 'DATA': str(data),
           'MOS_DATA_DIR': str(data), 'HOME': str(tmp_path), 'PYTHONDONTWRITEBYTECODE': '1',
           'COPYFILE_DISABLE': '1'}                                  # macOS's tar adds ._ files, the server's does not

    def run(command, fail='', **more):
        return subprocess.run(command.replace('mvc/mos/get_export.sh', 'get_export.sh'), shell=True, cwd=al.ROOT,
                              env={**env, 'FAIL': fail, **more}, capture_output=True, stdin=subprocess.DEVNULL)
    return SimpleNamespace(run=run, name=name, left=lambda: sorted(p.name for p in (data / 'export').iterdir()),
                           folder=data / 'export' / name)


def test_get_export(server):
    got = server.run('mvc/mos/get_export.sh')
    assert got.returncode == 0 and got.stderr == b''
    with tarfile.open(fileobj=io.BytesIO(got.stdout)) as tar:
        assert {'raters.json', 'status.json', 'results/listening_R001.json', 'results/listening_R002.json'} < {
            m.name.partition('/')[2] for m in tar if m.name.startswith(server.name)}
    assert server.left() == ['older']                                # no copy of the answers stays behind
    got = server.run('mvc/mos/get_export.sh keep')
    assert got.returncode == 0 and server.left() == sorted([server.name, 'older'])
    assert {'raters.json', 'status.json'} < {p.name for p in server.folder.iterdir()}


@pytest.mark.parametrize('fail', ['k3s', 'export', 'raters', 'status'])
def test_a_get_export_that_fails_sends_nothing_and_leaves_nothing(server, fail):
    got = server.run('mvc/mos/get_export.sh', fail=fail)
    assert got.returncode != 0 and got.stdout == b'' and got.stderr and server.left() == ['older']


def test_get_export_asks_for_the_server(server):
    got = server.run('mvc/mos/get_export.sh', CEAI_VM='')
    assert got.returncode != 0 and b'CEAI_VM' in got.stderr and got.stdout == b''


@pytest.mark.parametrize('word', ['kep', 'Keep', 'keep it', '""x'])
def test_get_export_knows_one_word(server, word):
    got = server.run(f'mvc/mos/get_export.sh {word}')
    assert got.returncode == 2 and b'Only "keep" or nothing' in got.stderr and got.stdout == b''
    assert server.left() == ['older']


def commands():
    """The lines of README.md that run the script on an export."""
    return [x.strip() for x in README.split('\n') if 'get_export.sh' in x and 'analyse_listening.py ' in x]


def test_the_screening_command_of_the_readme(server):
    screen, _ = commands()
    got = server.run(screen)
    assert got.returncode == 0 and got.stderr == b'' and server.left() == ['older']
    assert got.stdout.decode().split('\n')[:2] == ['R001 (half A): kept', 'R002 (half B): kept']
    got = server.run(screen, fail='raters')
    assert got.returncode != 0 and got.stdout == b'' and b'ERROR: no complete export' in got.stderr


def test_the_final_command_of_the_readme(monkeypatch, tmp_path):
    _, final = commands()
    assert subprocess.run(['bash', '-n', '-c', final], capture_output=True).returncode != 0     # not without the time
    before, _, argv = final.replace('<time>', CLOSED).partition(
        ' | .venv-stats/bin/python mvc/mos/analyse_listening.py ')
    assert before == 'mvc/mos/get_export.sh keep'                    # the final export stays until publication
    monkeypatch.setattr(al, 'run_final', lambda a: a)
    monkeypatch.setenv('MOS_DATA_DIR', str(tmp_path))
    a = al.main(shlex.split(argv))
    assert (a.mode, a.export, a.closed) == ('final', '-', al.LAST_CLOSE)
    assert a.ratings == str(tmp_path / 'LISTENING_RATINGS_mvc_v1.csv')
    monkeypatch.delenv('MOS_DATA_DIR')
    assert not al.main(shlex.split(argv)).ratings.startswith(al.ROOT)   # the repository is public
