"""Tests of mvc/analysis/review_checks.py (DEVIATIONS_mvc_v1.md, "Checks made during the review of the paper"): every
number recomputed another way on the synthetic T1 rows of test_analyze_mvc.py, the pooled p-values against the p-values
of the joined replicates, the self-check against T1, the refusals and, where the T1 rows are on this Mac, a run with two
seeds."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, HERE.parent / 'analysis'):
    sys.path.insert(0, str(p))
import analyze_mvc as am  # noqa: E402
import review_checks as rc  # noqa: E402
import stats  # noqa: E402
import test_analyze_mvc as tam  # noqa: E402

MVC, CRT, SRC, SETS, OTHERS = rc.MVC, rc.CRT, rc.SRC, rc.SETS, rc.OTHERS
T1 = REPO / 'mvc' / 'TEST_RESULTS_mvc_v1.json'
ROWS = REPO / 'paper' / 'mimi_vc' / 'results' / 'm' / 't1'


@pytest.fixture(scope='module')
def world():
    w = tam.make_world()
    for d in w.values():
        for p in d['pairs']:
            u = p['pair_id'].split('__')[1]
            p.update(source_utt=u, shared_sentence_id=u.split('_')[1])
    return tam.make_sets(w)


def by_stratum(ts, g):
    return [p for p in ts.pairs if (p['genders'][0] == p['genders'][2]) == (g == 'same')]


def mean(rows, key, pairs):
    return float(np.mean([rows[p['pair_id']][key] for p in pairs]))


# ── seeds ────────────────────────────────────────────────────

def test_bootstrap_seed_changes_the_replicates_and_is_restored(world):
    ts = world[0]['vctk2k']
    old = stats.bootstrap.__defaults__
    call = lambda: stats.level(ts.rows(MVC), ts.subset('all'), ts.spk, 'sim_wavlm', mode=ts.mode)  # noqa: E731
    a = call()
    with rc.bootstrap_seed(7):
        b = call()
    with pytest.raises(RuntimeError):
        with rc.bootstrap_seed(8):
            raise RuntimeError
    assert stats.bootstrap.__defaults__ == old and old[2] == stats.SEED and call() == a
    assert a['est'] == b['est'] and a['lo'] != b['lo']
    d = stats.Design([ts.spk[k][0] for k in ts.subset('all')], [ts.spk[k][1] for k in ts.subset('all')], ts.mode)
    x = [ts.rows(MVC)[k]['sim_wavlm'] for k in ts.subset('all')]
    assert b['lo'] == float(np.percentile(stats.bootstrap(d, x, stats._mean, seed=7)[1], 2.5))


@pytest.mark.parametrize('shift', [-1.2, 0.0, 0.4, 2.0])
def test_pooled_p_is_the_p_of_the_joined_replicates(shift):
    rng, B = np.random.default_rng(3), 500
    reps = [rng.standard_normal(B) + shift for _ in range(6)]
    one = [am.ni_p(r, 1, 0.5) for r in reps]
    assert rc.pooled_p(one, False, B) == pytest.approx(am.ni_p(np.concatenate(reps), 1, 0.5), abs=1e-12)
    if abs(shift) > 0.3:          # the smaller side is the same one in every run
        two = [stats.p_two_sided(r) for r in reps]
        assert rc.pooled_p(two, True, B) == pytest.approx(stats.p_two_sided(np.concatenate(reps)), abs=1e-12)


def test_decisions_are_the_72_of_the_plan(world):
    sets = world[0]
    d = rc.decisions(sets)
    assert len(d) == 72 and sum(p is None for p, _ in d.values()) == 12
    fams = am.build_families(sets)
    for k, f in fams.items():
        for h in f['hypotheses']:
            assert d[h['id']] == (h['p_ni'] if k == 'NI' else h['p'], bool(h['reject']))
    assert d['NL1s'][1] == am.nl_family(sets['vctk2k'])['strata']['same']['rejects']
    assert d['L2c'][1] == am.family_l(sets)['strata']['L2c']['rejects']


def test_seed_table():
    main = {'NI-a-1': (0.004, True), 'S-a-1': (0.5, False), 'NL1s': (None, False)}
    runs = [{'NI-a-1': (0.003, True), 'S-a-1': (0.4, False), 'NL1s': (None, True)},
            {'NI-a-1': (0.006, False), 'S-a-1': (0.6, False), 'NL1s': (None, False)}]
    t = rc.seed_table(main, runs)
    assert t['NI-a-1']['share_rejected'] == 0.5 and t['S-a-1']['share_rejected'] == 0 and t['NL1s']['share_rejected'] == 0.5
    assert (t['NI-a-1']['p_min'], t['NI-a-1']['p_max'], t['NI-a-1']['B_pooled']) == (0.003, 0.006, 20000)
    assert 'p_min' not in t['NL1s'] and t['NI-a-1']['p_pooled'] == pytest.approx(0.0045, abs=1e-4)


# ── leakage ──────────────────────────────────────────────────

def test_nl_by_length_uses_each_lengths_rows_and_the_same_target_copy(world):
    sets = world[0]
    v, res = sets['vctk2k'], rc.nl_by_length(sets)
    for b in rc.BUDGETS:
        for g in stats.STRATA:
            P = [p for p in by_stratum(v, g) if p['P']]
            want = mean(v.rows(MVC + SRC, b), 'sim_wavlm', P) - mean(v.rows('target_copy' + SRC), 'sim_wavlm', P)
            assert res['nl'][MVC][str(b)][g]['est'] == pytest.approx(want, abs=1e-12)
            assert res['nl'][MVC][str(b)][g]['n'] == len(P)
    assert set(res['nl']['seedvc']) == {'3', '30'}                       # no 180 s rows
    a = res['nl'][MVC]
    for b in ('3', '180'):
        for g in stats.STRATA:
            assert res['change'][b][g]['est'] == pytest.approx(a[b][g]['est'] - a['30'][g]['est'], abs=1e-12)
    assert a['30']['same']['est'] == am.nl_family(v)['strata']['same']['est']


def test_shares_leave_out_the_short_references_at_180_s_only(world):
    sets = world[0]
    ts, res = sets['ltc2k'], rc.nl_by_length(sets)['share']['ltc2k']
    for b in rc.BUDGETS:
        for g in stats.STRATA:
            P = [p for p in by_stratum(ts, g) if not (b == 180 and p['R']['180']['shortfall'])]
            s, t = ts.rows(MVC + SRC, b), ts.rows(MVC, b)
            d = [s[p['pair_id']]['sim_wavlm'] - t[p['pair_id']]['sim_wavlm'] for p in P]
            assert res[str(b)][g] == {'share': pytest.approx(np.mean(np.array(d) > 0)), 'n': len(P)}
    assert sum(res['180'][g]['n'] for g in stats.STRATA) == len(ts.pairs) - len(ts.shortfall) < len(ts.pairs)


def test_parallel_gap(world):
    v = world[0]['vctk2k']
    res = rc.parallel_gap(v)
    for x in (MVC, CRT, 'freevc'):
        R = v.rows(x + SRC)
        with_p, without = ([p for p in v.pairs if bool(p['P']) == w] for w in (True, False))
        assert res[x]['all'] == pytest.approx(mean(R, 'sim_wavlm', with_p) - mean(R, 'sim_wavlm', without), abs=1e-12)
        same = [[p for p in by_stratum(v, 'same') if bool(p['P']) == w] for w in (True, False)]
        assert res[x]['same'] == pytest.approx(mean(R, 'sim_wavlm', same[0]) - mean(R, 'sim_wavlm', same[1]), abs=1e-12)


def test_nl_sentences(world):
    v = world[0]['vctk2k']
    res = rc.nl_sentences(v)
    nl = am.nl_family(v, beside=False)['strata']
    for g in stats.STRATA:
        assert res[g]['est'] == pytest.approx(nl[g]['est'], abs=1e-12) and res[g]['n_sentences'] == 2
        if not res[g]['speakers']['empty'] and not nl[g]['redraws']:     # the same draws as stats.compare
            assert res[g]['speakers']['se'] == pytest.approx(nl[g]['se'], abs=1e-12)
            assert res[g]['speakers']['lo'] == pytest.approx(nl[g]['lo'], abs=1e-12)
    one = copy.copy(v)
    one.info = {k: dict(p, shared_sentence_id='x') for k, p in v.info.items()}
    for g, r in rc.nl_sentences(one).items():
        assert r['se_ratio'] == 1.0                                      # one sentence: nothing more is drawn


def test_nl_sentences_widens_the_error_of_a_sentence_effect(world):
    v = copy.copy(world[0]['vctk2k'])
    v.R = {30: dict(v.R[30])}
    v.R[30][MVC + SRC] = {k: dict(r, sim_wavlm=r['sim_wavlm'] + 0.5 * (v.info[k]['shared_sentence_id'] == '001'))
                          for k, r in v.rows(MVC + SRC).items()}
    assert all(r['se_ratio'] > 2 for r in rc.nl_sentences(v).values())


def test_unpaired_nl_covers_every_system(world):
    v = world[0]['vctk2k']
    x1 = copy.copy(v)
    x1.R = {30: {rc.X1: v.rows(MVC), rc.X1 + SRC: v.rows(MVC + SRC), 'target_copy': v.rows('target_copy'),
                 'target_copy' + SRC: v.rows('target_copy' + SRC)}}
    res = rc.unpaired_nl(v, x1)
    assert set(res) == {MVC, rc.X1, *OTHERS} and res[rc.X1]['30']['same']['est'] == res[MVC]['30']['same']['est']
    assert set(res[MVC]) == {'3', '30', '180'} and set(res['seedvc']) == {'3', '30'}
    for x in (MVC,) + OTHERS:
        for b in res[x]:
            for g in stats.STRATA:
                S = by_stratum(v, g)
                want = mean(v.rows(x + SRC, int(b)), 'sim_wavlm', S) - mean(v.rows('target_copy' + SRC), 'sim_wavlm',
                                                                            [p for p in S if p['P']])
                assert res[x][b][g]['est'] == pytest.approx(want, abs=1e-12), (x, b, g)


# ── further models and metrics ───────────────────────────────

def test_third_model(world):
    sets = world[0]
    res = rc.third_model(sets)
    for s in SETS:
        ts = sets[s]
        for x in OTHERS:
            assert res['target'][s][x]['est'] == pytest.approx(
                mean(ts.rows(MVC), rc.SECS, ts.pairs) - mean(ts.rows(x), rc.SECS, ts.pairs), abs=1e-12)
            for g in stats.STRATA:
                S = by_stratum(ts, g)
                assert res['source'][s][x][g]['est'] == pytest.approx(
                    mean(ts.rows(MVC + SRC), rc.SECS, S) - mean(ts.rows(x + SRC), rc.SECS, S), abs=1e-12)
    v = sets['vctk2k']
    P = [p for p in by_stratum(v, 'cross') if p['P']]
    assert res['nl']['seedvc']['cross']['est'] == pytest.approx(
        mean(v.rows('seedvc' + SRC), rc.SECS, P) - mean(v.rows('target_copy' + SRC), rc.SECS, P), abs=1e-12)


def test_further_metrics_against_summed_counts(world):
    sets, gsets = world[0], world[3]
    res = rc.further(sets, gsets)
    assert 'mcd' in res['vctk2k'] and 'mcd' not in res['ltc2k']          # no parallel recordings on LTC-2k

    def wer(ts, x, key, cap, c=''):
        E = [ts.rows(x)[k][key] for k in ts.subset('wer')]
        e = [r[c + 'S'] + r[c + 'D'] + r[c + 'I'] for r in E]
        n = [r[c + 'N'] for r in E]
        return 100 * sum(min(a, b) if cap else a for a, b in zip(e, n)) / sum(n)
    for s in SETS:
        ts = sets[s]
        for x in OTHERS:
            for q, args in {'cer': ('wer_large_v3', True, 'c'), 'wer_uncapped': ('wer_large_v3', False),
                            'wer_base': ('wer_base', True)}.items():
                assert res[s][q][x]['est'] == pytest.approx(wer(ts, MVC, *args) - wer(ts, x, *args), abs=1e-9), (s, x, q)
            G = gsets[s]
            assert res[s]['guard_hnr'][x]['est'] == pytest.approx(
                mean(G.rows(MVC), 'hnr', ts.pairs) - mean(G.rows(x), 'hnr', ts.pairs), abs=1e-9)
    v = sets['vctk2k']
    P = [p for p in v.pairs if p['P']]
    assert res['vctk2k']['mcd']['knnvc']['est'] == pytest.approx(
        mean(v.rows(MVC), 'mcd_db', P) - mean(v.rows('knnvc'), 'mcd_db', P), abs=1e-9)


def test_ranks_with_ties():
    x = [3.0, 1.0, 2.0, 2.0, 5.0, 1.0, 2.0]
    want = [sum(b < a for b in x) + (sum(b == a for b in x) + 1) / 2 for a in x]
    assert list(rc.ranks(x)) == want


def test_agreement(world):
    sets, esets = world[0], world[1]
    ts, es = sets['ltc2k'], esets['ltc2k']
    names = (MVC, CRT, 'knnvc', 'seedvc')
    res = rc.agreement(ts, 'sim_wavlm', es, 'sim_ecapa', names)
    a = np.array([ts.rows(n)[k]['sim_wavlm'] for n in names for k in es.rows(n)])
    b = np.array([es.rows(n)[k]['sim_ecapa'] for n in names for k in es.rows(n)])
    ra, rb = (np.argsort(np.argsort(x)) for x in (a, b))                 # no ties in continuous values
    assert res['spearman'] == pytest.approx(1 - 6 * np.sum((ra - rb) ** 2) / (len(a) * (len(a) ** 2 - 1)), abs=1e-9)
    ma, mb = ([np.mean([t.rows(n)[k][q] for k in es.rows(n)]) for n in names] for t, q in
              ((ts, 'sim_wavlm'), (es, 'sim_ecapa')))
    c = [np.sign(ma[i] - ma[j]) * np.sign(mb[i] - mb[j]) for i in range(4) for j in range(i)]
    assert res['kendall'] == pytest.approx(sum(c) / 6) and res['n_systems'] == 4 and res['n_values'] == len(a)
    allm = rc.agreements(sets, esets)
    assert set(allm['vctk2k']) == {'wavlm_ecapa', 'wavlm_resemblyzer', 'ecapa_resemblyzer'}
    w = allm['vctk2k']['wavlm_ecapa']
    assert w['with_faiss']['n_systems'] == w['without_faiss']['n_systems'] + 1


def test_over_cap(world):
    ts = copy.copy(world[0]['vctk2k'])
    ts.R = {30: dict(ts.R[30])}
    k = ts.subset('wer')[0]
    R = {p: dict(r) for p, r in ts.rows(MVC).items()}
    R[k]['wer_large_v3'] = {'S': 12, 'D': 0, 'I': 5, 'N': 12}
    ts.R[30][MVC] = R
    res = rc.over_cap({'vctk2k': ts, 'ltc2k': world[0]['ltc2k']})['vctk2k'][MVC]
    assert (res['pairs'], res['errors'], res['sources']) == (1, 5, [ts.info[k]['source_utt']])
    assert res['points'] == pytest.approx(100 * 5 / (12 * len(ts.subset('wer'))))


# ── self-check, refusals, the real rows ──────────────────────

def test_main_never_overwrites(tmp_path):
    out = tmp_path / 'x.json'
    out.write_text('old')
    with pytest.raises(SystemExit, match='never overwritten'):
        rc.main(['--out', str(out)])
    assert out.read_text() == 'old'


@pytest.mark.skipif(not ROWS.exists(), reason='the T1 rows are not on this machine')
def test_real_rows_repeat_t1_and_a_changed_t1_is_refused(tmp_path, monkeypatch):
    out = tmp_path / 'rc.json'
    assert rc.main(['--out', str(out), '--seeds', '2']) == 0
    r = json.loads(out.read_text())
    assert len(r['seeds']['decisions']) == 72 and r['seeds']['redraws_t1'] == 0
    t = json.load(open(T1))
    s = t['levels']['ltc2k']
    for x in OTHERS:                                                     # T1's levels and the paired difference
        if 'secs' in s[MVC] and 'secs' in s[x]:
            assert r['third_model']['target']['ltc2k'][x]['est'] == pytest.approx(
                s[MVC]['secs']['est'] - s[x]['secs']['est'], abs=1e-9)
    res = dict(r, main={i: (d['p'], d['rejected']) for i, d in r['seeds']['decisions'].items()})
    assert rc.check_t1(res, t) == []
    bad = copy.deepcopy(t)
    bad['families']['S']['hypotheses'][3]['p'] += 1e-3
    bad['nl_reference']['knnvc']['strata']['same']['est'] += 1e-3
    bad['rbn'][0]['passes'] = not bad['rbn'][0]['passes']
    bad['ecapa']['agreement']['ltc2k']['spearman_rho'] += 1e-3
    assert len(rc.check_t1(res, bad)) == 4
