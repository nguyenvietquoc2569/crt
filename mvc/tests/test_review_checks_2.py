"""Tests of mvc/analysis/review_checks_2.py (DEVIATIONS_mvc_v1.md, "Checks made after the second review of the paper"):
every number recomputed another way on the synthetic T1 rows of test_analyze_mvc.py, the self-check against the
published numbers, the refusals and, where the rows are on this Mac, a run that must repeat the committed output."""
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
import analyze_xmvc1 as ax1  # noqa: E402
import review_checks_2 as rc2  # noqa: E402
import stats  # noqa: E402
import test_analyze_mvc as tam  # noqa: E402

MVC, SRC = rc2.MVC, rc2.SRC
OUT = REPO / 'mvc' / 'REVIEW_CHECKS_2_mvc_v1.json'
ROWS = [REPO / 'paper' / 'mimi_vc' / 'results' / d for d in ('m', 'xmvc1', 'xmvc2', 'xmvc4', 'xmvc7')]


@pytest.fixture(scope='module')
def world():
    sets, esets, _, _ = tam.make_sets(tam.make_world())
    return sets, esets


def stratum_pairs(ts, g, with_p):
    return [p for p in ts.pairs if stats.stratum(p['genders']) == g and (p.get('P') or not with_p)
            and p['source_speaker'] in ts.src_e]


def mean(rows, key, pairs):
    return float(np.mean([rows[p['pair_id']][key] for p in pairs]))


# ── NL ───────────────────────────────────────────────────────

@pytest.mark.parametrize('x', [MVC, 'knnvc', 'freevc'])
def test_nl_is_the_mean_difference_over_the_pairs_of_each_stratum(world, x):
    sets, esets = world
    ts, es = sets['vctk2k'], esets['vctk2k']
    res = rc2.nl(ts, es, systems=(x,))[x]
    for g in stats.STRATA:
        P, every = stratum_pairs(ts, g, True), stratum_pairs(ts, g, False)
        assert len(P) < len(every)
        r = res[g]
        assert r['paired']['est'] == pytest.approx(mean(ts.rows(x + SRC), 'sim_wavlm', P)
                                                   - mean(ts.rows('target_copy' + SRC), 'sim_wavlm', P))
        assert r['unpaired']['est'] == pytest.approx(mean(ts.rows(x + SRC), 'sim_wavlm', every)
                                                     - mean(ts.rows('target_copy' + SRC), 'sim_wavlm', P))
        assert r['ecapa']['est'] == pytest.approx(mean(es.rows(x + SRC), 'sim_ecapa', P)
                                                  - mean(es.rows('target_copy' + SRC), 'sim_ecapa', P))
        assert r['unpaired']['n_x'] == len(every) and r['unpaired']['n_target_copy'] == len(P)
        for k in ('paired', 'unpaired', 'ecapa'):
            assert r[k]['lo'] < r[k]['est'] < r[k]['hi']
        assert r['paired']['metric'] == 'sim_wavlm' and r['ecapa']['metric'] == am.ECAPA_KEY
        assert r['paired']['target_copy_failures'] == r['ecapa']['target_copy_failures'] == 0
        assert 'p' not in r['paired'] and 'rejects' not in r['ecapa']      # no decision


def test_nl_of_mvc_v1_is_that_of_the_t1_analysis(world):
    """The same functions as analyze_mvc: nl_family with pairing and with ECAPA, unpaired_nl beside it."""
    sets, esets = world
    res = rc2.nl(sets['vctk2k'], esets['vctk2k'], systems=(MVC,))[MVC]
    fam = am.nl_family(sets['vctk2k'])['strata']
    eca = am.ecapa_checks(sets, esets)['nl']['strata']
    for g in stats.STRATA:
        for q in ('est', 'lo', 'hi'):
            assert res[g]['paired'][q] == fam[g][q]
            assert res[g]['unpaired'][q] == fam[g]['summarize_value'][q]
            assert res[g]['ecapa'][q] == eca[g][q]


# ── copies ───────────────────────────────────────────────────

def test_copies_are_levels_and_paired_differences_over_all_pairs(world):
    sets, _ = world
    systems, diffs = ('source_copy', 'mimi_copy_src', am.COPY), {'a': ('source_copy', 'mimi_copy_src'),
                                                                 'b': (am.COPY, 'source_copy')}
    res = rc2.copies(sets, systems=systems, diffs=diffs)
    assert set(res) == set(am.SETS)
    for s, r in res.items():
        ts = sets[s]
        for x in systems:
            assert r['levels'][x]['est'] == pytest.approx(mean(ts.rows(x), 'utmos', ts.pairs))
            assert r['levels'][x]['n'] == len(ts.pairs)
        for k, (a, b) in diffs.items():
            d = r['diff'][k]
            assert d['est'] == pytest.approx(mean(ts.rows(a), 'utmos', ts.pairs) - mean(ts.rows(b), 'utmos', ts.pairs))
            assert d['lo'] < d['est'] < d['hi'] and d['n'] == len(ts.pairs)
            assert (d['sys_a'], d['sys_b'], d['metric']) == (a, b, 'utmos') and 'p' not in d


# ── self-check ───────────────────────────────────────────────

def fake_res():
    rng = np.random.default_rng(3)

    def ci():
        e = float(rng.normal(0, 0.02))
        return {'est': e, 'lo': e - 0.02, 'hi': e + 0.02}
    res = {'nl': {x: {g: {k: ci() for k in ('paired', 'unpaired', 'ecapa')} for g in stats.STRATA}
                  for x in rc2.NL_SYSTEMS},
           'copies': {s: {'levels': {x: ci() for x in rc2.COPIES}, 'diff': {}} for s in am.SETS}}
    nl = res['nl']
    t1 = {'nl': {'strata': {g: dict(nl[MVC][g]['paired'], summarize_value=nl[MVC][g]['unpaired'])
                            for g in stats.STRATA}},
          'ecapa': {'nl': {'strata': {g: nl[MVC][g]['ecapa'] for g in stats.STRATA}}},
          'levels': {s: {x: {'utmos': res['copies'][s]['levels'][x]} for x in (rc2.COPY, rc2.JOURNAL_COPY)}
                     for s in am.SETS}}
    x1, x4 = rc2.ax1.X, rc2.ax4.X
    runs = {'X-mvc-1': {'nl': {g: {x1: nl[x1][g]['paired']} for g in stats.STRATA}},
            'X-mvc-4': {'nl': {g: {x4: nl[x4][g]['paired']} for g in stats.STRATA}},
            'X-mvc-2': {'nl': {g: {'levels': {x: nl[x][g]['paired'] for x in rc2.ax2.XS}} for g in stats.STRATA}}}
    rc1 = {'unpaired_nl': {x1: {'30': {g: nl[x1][g]['unpaired'] for g in stats.STRATA}}}}
    x7 = {'sets': {s: {'levels': {rc2.TOKEN_COPY: {'utmos': res['copies'][s]['levels'][rc2.TOKEN_COPY]}}}
                   for s in am.SETS}}
    return tuple(copy.deepcopy(o) for o in (res, t1, runs, rc1, x7))     # no dict shared between them


def test_check_passes_on_the_published_numbers_and_names_every_difference():
    res, t1, runs, rc1, x7 = fake_res()
    assert rc2.check(res, t1, runs, rc1, x7) == []
    assert rc2.NL_SYSTEMS == (MVC, 'mvc_r1x300', 'mvc_v1_temp1', 'mvc_v1_norelax', 'mvc_r1s1')
    changes = [(lambda t1, runs, rc1, x7: runs['X-mvc-2']['nl']['cross']['levels']['mvc_v1_norelax'], 'hi',
                'X-mvc-2 NL mvc_v1_norelax cross'),
               (lambda t1, runs, rc1, x7: t1['nl']['strata']['same']['summarize_value'], 'lo', 'T1 unpaired NL same'),
               (lambda t1, runs, rc1, x7: t1['ecapa']['nl']['strata']['cross'], 'est', 'T1 ECAPA NL cross'),
               (lambda t1, runs, rc1, x7: rc1['unpaired_nl']['mvc_r1x300']['30']['same'], 'est',
                'REVIEW_CHECKS unpaired NL mvc_r1x300 same'),
               (lambda t1, runs, rc1, x7: runs['X-mvc-4']['nl']['same']['mvc_r1s1'], 'lo', 'X-mvc-4 NL same'),
               (lambda t1, runs, rc1, x7: t1['levels']['ltc2k'][rc2.JOURNAL_COPY]['utmos'], 'hi',
                'T1 UTMOS ltc2k mimi_copy_src'),
               (lambda t1, runs, rc1, x7: x7['sets']['vctk2k']['levels'][rc2.TOKEN_COPY]['utmos'], 'est',
                'X-mvc-7 UTMOS vctk2k source_copy_e32')]
    for where, q, label in changes:
        res, t1, runs, rc1, x7 = fake_res()
        where(t1, runs, rc1, x7)[q] += 1e-6
        bad = rc2.check(res, t1, runs, rc1, x7)
        assert len(bad) == 1 and bad[0].startswith(label), (label, bad)
    res, t1, runs, rc1, x7 = fake_res()
    res['nl']['mvc_v1_temp1']['same']['paired']['est'] = None
    assert len(rc2.check(res, t1, runs, rc1, x7)) == 1


# ── refusals ─────────────────────────────────────────────────

def write_rows(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return str(path)


def test_read_keeps_the_named_systems_and_refuses_others_and_missing_files(world, tmp_path):
    ts = world[0]['vctk2k']
    pid = ts.pairs[0]['pair_id']
    row = {'pair_id': pid, 'set': 'vctk2k', 'budget': 30, 'utmos': 3.0}
    a = write_rows(tmp_path / 'a.jsonl', [dict(row, system='mvc_r1s1'), dict(row, system=MVC)])
    parts, ins = rc2.read([a], 'vctk2k', ts.pairs, 'X', ('mvc_r1s1',))
    assert list(parts[0][1][30]) == ['mvc_r1s1'] and ins[0]['rows'] == 2 and len(ins[0]['sha256']) == 64
    with pytest.raises(SystemExit, match='mvc_v1'):
        rc2.read([a], 'vctk2k', ts.pairs, 'X', ('mvc_r1s1',), allowed=('mvc_r1s1',))
    with pytest.raises(SystemExit, match='missing'):
        rc2.read([str(tmp_path / 'no.jsonl')], 'vctk2k', ts.pairs, 'X', ('mvc_r1s1',))
    b = write_rows(tmp_path / 'b.jsonl', [dict(row, system='mvc_r1s1', budget=3)])
    with pytest.raises(SystemExit, match='budget'):
        rc2.read([b], 'vctk2k', ts.pairs, 'X', ('mvc_r1s1',))


def test_check_inputs_refuses_rows_that_the_runs_did_not_analyse(tmp_path):
    t1 = tmp_path / 't1.json'
    t1.write_text(json.dumps({'script_sha256': ax1.ANALYZE_MVC_SHA256, 'inputs': [{'path': 'a', 'sha256': 'A'}]}))
    runs = {r: {'inputs': {'x': [{'sha256': r}]}} for r in rc2.RUNS}
    x7 = {'inputs': {'x_mvc_7': [{'sha256': 'X7'}]}}
    ok = {r: [{'path': r, 'sha256': r}] for r in rc2.RUNS}
    rc2.check_inputs(str(t1), [{'path': 'a', 'sha256': 'A'}], runs, ok, x7, [{'path': 'x', 'sha256': 'X7'}])
    with pytest.raises(SystemExit, match='not inputs'):
        rc2.check_inputs(str(t1), [{'path': 'b', 'sha256': 'B'}], runs, ok, x7, [])
    with pytest.raises(SystemExit, match='X-mvc-2'):
        rc2.check_inputs(str(t1), [], runs, dict(ok, **{'X-mvc-2': [{'path': 'y', 'sha256': 'X-mvc-4'}]}), x7, [])
    with pytest.raises(SystemExit, match='X-mvc-7'):
        rc2.check_inputs(str(t1), [], runs, ok, x7, [{'path': 'z', 'sha256': 'A'}])


def test_main_never_overwrites(tmp_path):
    out = tmp_path / 'out.json'
    out.write_text('{}')
    with pytest.raises(SystemExit, match='exists'):
        rc2.main(['--out', str(out)])


@pytest.mark.skipif(not all(d.exists() for d in ROWS), reason='the rows of T1 and the runs are not on this computer')
def test_a_run_on_the_rows_repeats_the_committed_output(tmp_path):
    out = tmp_path / 'rc2.json'
    assert rc2.main(['--out', str(out)]) == 0
    got = json.loads(out.read_text())
    if OUT.exists():
        want = json.loads(OUT.read_text())
        assert got['nl'] == want['nl'] and got['copies'] == want['copies']
        assert got['inputs'] == want['inputs']
