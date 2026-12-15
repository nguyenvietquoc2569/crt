"""Tests of X-mvc-3 (DEVIATIONS_mvc_v1.md, "X-mvc-3"):
  - mvc/jobs/xmvc3_loudness.py on synthetic WAVs with stand-ins for the two models whose output depends on the level: the
    own-level scores repeat the stored ones, the others are those of the clip at -26 LUFS, nothing of a score is printed,
    finished files are kept, and a changed clip, a failed or double row, a missing file or a changed scorer stops it;
  - job_xmvc3.slurm and submit_xmvc3.sh with fakes (refusals, what they call, what they write);
  - mvc/analysis/analyze_xmvc3.py on synthetic scores (recomputed independently; no p value or decision; refusals) and,
    where the T1 and Dev rows are on this Mac, on the stored scores of every real row plus a known offset per system: the
    own-level results must be those of TEST_RESULTS_mvc_v1.json and of the Dev rows, and the change the offsets.
pyloudnorm is not in .venv-stats: a stand-in measures the RMS level there. With the package itself:
  uvx --with numpy --with soundfile --with soxr --with librosa --with scipy --with pyloudnorm --with pytest python -m pytest -q mvc/tests/test_xmvc3.py"""
import base64
import hashlib
import json
import math
import os
import subprocess
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

try:
    import pyloudnorm
except ModuleNotFoundError:
    class Meter:
        def __init__(self, rate):
            pass

        def integrated_loudness(self, x):
            p = float(np.mean(np.square(x)))
            return -0.691 + 10 * math.log10(p) if p else -math.inf
    pyloudnorm = sys.modules['pyloudnorm'] = types.ModuleType('pyloudnorm')
    pyloudnorm.Meter = Meter

HERE = Path(__file__).resolve().parent
MVC_DIR = HERE.parent
REPO = MVC_DIR.parent
JOBS = MVC_DIR / 'jobs'
for p in (HERE, MVC_DIR / 'analysis', JOBS):
    sys.path.insert(0, str(p))
import analyze_xmvc3 as ax  # noqa: E402
import test_analyze_mvc as tam  # noqa: E402
import test_t1_jobs as t1t  # noqa: E402
import test_xmvc1 as tx1  # noqa: E402
import xmvc3_loudness as xl  # noqa: E402

at, stats, am = ax.at, ax.stats, ax.am


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wj(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))


def rj(path):
    return [json.loads(x) for x in open(path)]


# ── xmvc3_loudness.py ────────────────────────────────────────

METRICS = '''import base64, wave
import numpy as np
SR = 16000
def load_wav(path):
    with wave.open(path) as f:
        return (np.frombuffer(f.readframes(f.getnframes()), '<i2') / 32768).astype(np.float32)
def emb(row, key):
    return np.frombuffer(base64.b64decode(row[key]), '<f4')
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
class UTMOS:
    def __init__(self, device):
        assert device == 'cpu'
    def score(self, x):
        return 3 + 5 * float(np.sqrt(np.mean(x ** 2)))
class WavLMSV:
    def __init__(self, name, device):
        assert (name, device) == ('wavlm', 'cpu')
    def embed(self, x):
        return np.array([1, 20 * np.abs(x).mean(), x.max()], np.float32)
'''


def tone(path, amp, i, n=16000):
    t = np.arange(n) / 16000
    x = amp * np.sin(2 * np.pi * (150 + 10 * i) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(16000)
        f.writeframes((x * 32767).astype('<i2').tobytes())


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """Every metric file of work() with two pairs per system; the second pair has no @src row."""
    (tmp_path / 'journal').mkdir()
    (tmp_path / 'journal' / 'metrics.py').write_text(METRICS)
    monkeypatch.setattr(xl, 'METRICS_SHA256', sha(tmp_path / 'journal' / 'metrics.py'))
    M = xl.module(str(tmp_path / 'journal' / 'metrics.py'), 'fake_metrics', xl.METRICS_SHA256)
    mos, sv = M.UTMOS('cpu'), M.WavLMSV('wavlm', 'cpu')
    roots = [str(tmp_path / k) for k in ('journal', 'test', 'xmvc2', 'dev')]
    pack = lambda v: base64.b64encode(np.asarray(v, '<f4').tobytes()).decode()  # noqa: E731
    i = 0
    for name, p, systems in xl.work(*roots):
        rows, src = [], []
        for s in systems:
            for pid in ('p1', 'p2'):
                i += 1
                wav = tmp_path / 'wav' / name / s / f'{pid}.wav'
                tone(wav, 0.01 + 0.4 * (i % 7) / 7, i)
                x = M.load_wav(str(wav))
                c, cs = np.float32([1, 2, 0.1 * (i % 3)]), np.float32([0.2, 1, 1])
                r = dict(pair_id=pid, set=name.split('_')[0], budget=30, system=s, wav=str(wav), other=1)
                rows.append(dict(r, utmos=mos.score(x), sim_wavlm=M.cosine(sv.embed(x), c), ref_emb_wavlm=pack(c)))
                if pid == 'p1':
                    src.append(dict(r, system=s + '@src', sim_wavlm=M.cosine(sv.embed(x), cs), ref_emb_wavlm=pack(cs)))
        wj(f'{p}.jsonl', rows + [dict(rows[0], system='not_scored')])
        wj(f'{p}_src.jsonl', src + [dict(src[0], system='not_scored@src')])
    argv = [x for k, v in zip(('journal', 'test', 'xmvc2', 'dev'), roots) for x in (f'--{k}', v)]
    argv += ['--wavlm', 'wavlm', '--out', str(tmp_path / 'out'), '--device', 'cpu', '--threads', '2']
    return types.SimpleNamespace(tmp=tmp_path, argv=argv, roots=roots, M=M, mos=mos, sv=sv, out=tmp_path / 'out')


def test_scores_at_the_own_level_and_at_26_lufs(tree, capsys):
    assert xl.main(tree.argv) == 0
    text = capsys.readouterr().out
    n = 0
    for name, p, systems in xl.work(*tree.roots):
        stored = {(r['pair_id'], r['system']): r for r in rj(f'{p}.jsonl')}
        src = {(r['pair_id'], r['system']): r for r in rj(f'{p}_src.jsonl')}
        out = rj(tree.out / 'scores' / f'{name}.jsonl')
        assert [(r['pair_id'], r['system']) for r in out] == [(q, s) for s in systems for q in ('p1', 'p2')]
        for r in out:
            q = stored[(r['pair_id'], r['system'])]
            x = tree.M.load_wav(q['wav'])
            lo = pyloudnorm.Meter(16000).integrated_loudness(x.astype(np.float64))
            y = (x.astype(np.float64) * 10 ** ((-26 - lo) / 20)).astype(np.float32)
            assert pyloudnorm.Meter(16000).integrated_loudness(y.astype(np.float64)) == pytest.approx(-26, abs=1e-3)
            assert r['lufs'] == pytest.approx(lo) and r['utmos_own'] == q['utmos'] and r['sim_own'] == q['sim_wavlm']
            assert r['utmos_n26'] == pytest.approx(tree.mos.score(y), abs=1e-6)
            c = tree.M.emb(q, 'ref_emb_wavlm')
            assert r['sim_n26'] == pytest.approx(tree.M.cosine(tree.sv.embed(y), c), abs=1e-6)
            assert (r['utmos_n26'] > r['utmos_own']) == (lo < -26)
            s = src.get((r['pair_id'], r['system'] + '@src'))
            assert (s is not None) == ('sim_src_own' in r) == ('sim_src_n26' in r) == (r['pair_id'] == 'p1')
            if s:
                assert r['sim_src_own'] == s['sim_wavlm']
                assert r['sim_src_n26'] == pytest.approx(
                    tree.M.cosine(tree.sv.embed(y), tree.M.emb(s, 'ref_emb_wavlm')), abs=1e-6)
            assert (r['set'], r['budget']) == (q['set'], 30) and 'wav' not in r and 'other' not in r
            n += 1
        assert f'{name}: {2 * len(systems)} clips of {len(systems)} systems, {len(systems)} with a source centroid; ' \
               f'own-level scores not identical to the stored ones on 0 rows, largest |Δ| 0; silent 0' in text
    assert n == 2 * sum(len(s) for _, _, s in xl.work(*tree.roots))
    assert len(text.strip().splitlines()) == len(xl.work(*tree.roots))              # one line per file, no score
    inp = json.loads((tree.out / 'inputs.json').read_text())
    assert inp == {f'{p}{x}.jsonl': sha(f'{p}{x}.jsonl') for _, p, _ in xl.work(*tree.roots) for x in ('', '_src')}
    assert not list(tree.out.rglob('*.part'))


def test_a_finished_file_is_kept(tree, capsys):
    xl.main(tree.argv)
    f = tree.out / 'scores' / 'ltc2k_mvc.jsonl'
    before = {p: sha(p) for p in (tree.out / 'scores').iterdir()}
    f.unlink()
    keep = tree.out / 'scores' / 'vctk2k_mvc.jsonl'
    keep.write_text('kept\n')
    capsys.readouterr()
    xl.main(tree.argv)
    assert keep.read_text() == 'kept\n' and sha(f) == before[f]
    assert capsys.readouterr().out.count('already scored, skipped') == len(before) - 1


def test_scorer_refusals(tree, monkeypatch):
    p = xl.work(*tree.roots)[0][1]
    good = Path(f'{p}.jsonl').read_text()
    rows = rj(f'{p}.jsonl')

    def fails(msg):
        with pytest.raises(SystemExit, match=msg):
            xl.main(tree.argv)
        assert not (tree.out / 'scores' / 'vctk2k_mvc.jsonl').exists()
    for bad, msg in (([dict(rows[0], utmos=rows[0]['utmos'] + 2e-3)] + rows[1:], 'of the stored one'),
                     ([dict(rows[0], sim_wavlm=float('nan'))] + rows[1:], 'of the stored one'),
                     ([dict(rows[0], error='x')] + rows[1:], 'has an error'), (rows + rows[:1], 'twice'),
                     ([r for r in rows if r['system'] != 'mvc_v1'], 'no rows of')):
        wj(f'{p}.jsonl', bad)
        fails(msg)
    Path(f'{p}.jsonl').write_text(good)
    monkeypatch.setattr(xl, 'DNSMOS_SHA256', '0' * 64)
    fails('differs from its frozen sha256')
    monkeypatch.undo()
    fails('metrics.py differs from its frozen sha256')


def test_scorer_needs_every_file_before_it_starts(tree):
    Path(f'{xl.work(*tree.roots)[-1][1]}_src.jsonl').unlink()
    with pytest.raises(SystemExit, match='missing: nothing scored'):
        xl.main(tree.argv)
    assert not tree.out.exists()


def test_moved_paths_and_a_silent_clip():
    seen = []
    M = types.SimpleNamespace(SR=16000, load_wav=lambda p: seen.append(p) or np.zeros(16000, np.float32))
    D = types.SimpleNamespace(normalize_lufs=lambda x, lufs: x)
    load = xl.loader(M, D)
    x, y, lo = load('/datastore/nvquoc/crt/mimi_vc/a.wav')
    assert seen == ['/datastore/ceai/crt/mimi_vc/a.wav'] and lo is None and x is y
    load('/datastore/ceai/crt/mimi_vc/b.wav')
    assert seen[1] == '/datastore/ceai/crt/mimi_vc/b.wav'


def test_frozen_hashes_and_the_work_list():
    frozen = dict(reversed(x.split()[:2]) for x in open(MVC_DIR / 'FREEZE_mvc_v1.sha256') if len(x.split()) >= 2)
    assert frozen['mvc/dnsmos.py'] == xl.DNSMOS_SHA256 == sha(MVC_DIR / 'dnsmos.py')
    assert frozen['/datastore/ceai/crt/mimi_vc/benchmark/journal/metrics.py'] == xl.METRICS_SHA256
    w = xl.work('J', 'T', 'X', 'E')
    assert len(w) == len({n for n, _, _ in w}) == 18 and len({p for _, p, _ in w}) == 18
    assert {s for _, _, ss in w[:8] for s in ss} == {'mvc_v1', 'cand_pm18_rq', 'source_copy', 'target_copy', 'knnvc',
                                                      'freevc', 'seedvc', 'facodec', 'mvc_v1_temp1', 'mvc_v1_norelax'}
    assert {r for _, a, b, _, _ in ax.DEV for r in (a, b)} == set(xl.DEV_RUNS)


# ── job_xmvc3.slurm, submit_xmvc3.sh ─────────────────────────

LOG = '\n## X-mvc-3 (16 Dec 2026, exploratory, §9)\n\n- Decided.\n'
ENV = '''WORK_DIR={w}; J=$WORK_DIR/benchmark/journal; DATA_STORAGE=$WORK_DIR/data_storage; MVC=$DATA_STORAGE/mvc
python() {{ echo "PYTHONPATH=$PYTHONPATH $*" >> {w}/calls; case "$*" in
  *t1_check.py\\ frozen*) return ${{SIM_FROZEN:-0}} ;;
  *xmvc3_loudness.py*) mkdir -p $X/scores; echo '{{}}' > $X/inputs.json; echo row > $X/scores/a.jsonl; return ${{SIM_SCORE:-0}} ;;
esac; }}
sha256sum() {{ shasum -a 256 "$@"; }}
'''


class Job:
    def __init__(self, tmp, log=LOG):
        self.W = tmp / 'mimi_vc'
        self.C, self.M = self.W / 'mvc', self.W / 'data_storage' / 'mvc'
        (self.C / 'jobs').mkdir(parents=True)
        (self.C / 'jobs' / 't1_lib.sh').symlink_to(JOBS / 't1_lib.sh')
        (self.C / 'jobs' / 'env.sh').write_text(ENV.format(w=self.W))
        (self.C / 'DEVIATIONS_mvc_v1.md').write_text('# log\n' + log)
        (self.M / 'xmvc2').mkdir(parents=True)
        for s in ('vctk2k', 'ltc2k'):
            (self.M / 'xmvc2' / f'{s}.done').write_text('job 1\n')
        self.pyln = tmp / 'seedvc' / 'pyloudnorm'
        self.pyln.mkdir(parents=True)
        (self.pyln / '__init__.py').write_text('')
        self.X, self.calls = self.M / 'xmvc3', self.W / 'calls'

    def run(self, **env):
        text = (JOBS / 'job_xmvc3.slurm').read_text()
        text = text.replace('/datastore/ceai/crt/envs/seedvc/lib/python3.12/site-packages/pyloudnorm', str(self.pyln))
        text = text.replace('/datastore/ceai/crt/mimi_vc', str(self.W))
        self.calls.unlink(missing_ok=True)
        e = dict(os.environ, SLURM_JOB_ID='77', SLURM_CPUS_PER_TASK='8', **env)
        p = subprocess.run(['bash', '-c', text], capture_output=True, text=True, env=e)
        return p.returncode, p.stdout + p.stderr, self.calls.read_text().splitlines() if self.calls.exists() else []


def test_job(tmp_path):
    j = Job(tmp_path)
    rc, out, calls = j.run()
    assert rc == 0, out
    assert len(calls) == 2 and 't1_check.py frozen --freeze' in calls[0] and calls[0].startswith('PYTHONPATH= ')
    for x in (f'PYTHONPATH={j.X}/site ', f'--journal {j.W}/benchmark/journal ', f'--test {j.M}/test ',
              f'--xmvc2 {j.M}/xmvc2 ', f'--dev {j.M}/eval ', f'--out {j.X} ', '--threads 8',
              f'--wavlm {j.W}/benchmark/journal/models/wavlm-base-plus-sv '):
        assert x in calls[1] + ' ', x
    assert (j.X / 'files.sha256').read_text() == ''.join(
        f'{sha(j.X / f)}  {f}\n' for f in ('inputs.json', 'scores/a.jsonl'))
    assert (j.X / 'done').read_text().startswith('job 77 ') and (j.X / 'site' / 'pyloudnorm' / '__init__.py').exists()
    rc, out, calls = j.run()
    assert rc == 1 and 'X-mvc-3 is done; nothing run' in out and calls == []


def test_job_refusals(tmp_path):
    for i, (make, env, msg, n) in enumerate((
            (lambda j: (j.C / 'DEVIATIONS_mvc_v1.md').write_text('X-mvc-3\n'), {}, 'log the decision first', 0),
            (lambda j: (j.M / 'xmvc2' / 'ltc2k.done').unlink(), {}, 'X-mvc-2 is not done on ltc2k', 0),
            (lambda j: None, {'SIM_FROZEN': '1'}, 'nothing run', 1), (lambda j: None, {'SIM_SCORE': '1'}, 'scoring stopped', 2))):
        j = Job(tmp_path / str(i))
        make(j)
        rc, out, calls = j.run(**env)
        assert rc == 1 and msg in out and len(calls) == n and not (j.X / 'done').exists(), msg


def test_job_follows_the_ceai_rules():
    s = (JOBS / 'job_xmvc3.slurm').read_text()
    for x in ('#SBATCH --account=uit', '#SBATCH --partition=normal', '#SBATCH --gres=gpu:2g.35gb:1',
              '#SBATCH --time=04:00:00', '#SBATCH --job-name=mvc_xmvc3'):
        assert x in s, x


class Queue(t1t.Queue):
    def __init__(self, tmp, log=LOG):
        super().__init__(tmp)
        self.D = self.R / 'data_storage' / 'mvc'
        (self.D / 'xmvc2').mkdir(parents=True)
        (self.R / 'mvc' / 'DEVIATIONS_mvc_v1.md').write_text('# log\n' + log)
        (self.R / 'bin' / 'sleep').write_text(f'#!/bin/bash\necho "sleep $1" >> {self.log}\n'
                                              f'[ -z "$SIM_DONE" ] || touch {self.D}/xmvc2/ltc2k.done\n')
        (self.R / 'bin' / 'sleep').chmod(0o755)

    def run(self, **env):
        script = self.tmp / 'submit_xmvc3.sh'
        script.write_text((JOBS / 'submit_xmvc3.sh').read_text().replace('/datastore/ceai/crt/mimi_vc', str(self.R)))
        e = dict(os.environ, POLL='0', PATH=f'{self.R}/bin:{os.environ["PATH"]}', **env)
        p = subprocess.run(['bash', str(script)], capture_output=True, text=True, env=e)
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        self.log.unlink(missing_ok=True)
        return p.returncode, p.stdout + p.stderr, lines


def test_submit(tmp_path):
    q = Queue(tmp_path)
    (q.D / 'xmvc2' / 'vctk2k.done').write_text('job 1\n')
    rc, out, log = q.run(SIM_DONE='1')                                  # it waits until the second set is done
    assert rc == 0 and log == ['sleep 300', 'slot_wait', 'submit job_xmvc3.slurm  in journal'], (out, log)
    assert out.count('waiting for X-mvc-2') == 1
    rc, out, log = q.run()
    assert rc == 0 and log == ['slot_wait', 'submit job_xmvc3.slurm  in journal']
    (q.D / 'xmvc2' / 'ltc2k.done').unlink()
    rc, out, log = q.run()
    assert rc == 1 and 'not done after 24 h; nothing submitted' in out and log == ['sleep 300'] * 288
    (q.D / 'xmvc3').mkdir()
    (q.D / 'xmvc3' / 'done').write_text('job 2\n')
    rc, out, log = q.run()
    assert rc == 1 and 'X-mvc-3 is done; nothing submitted' in out and log == []
    rc, out, log = Queue(tmp_path / 'b', log='X-mvc-3\n').run()
    assert rc == 1 and 'log the decision first; nothing submitted' in out and log == []


# ── analyze_xmvc3.py on synthetic scores ─────────────────────

REMOTE = '/datastore/ceai/crt/mimi_vc'
KEYS = ('utmos', 'sim', 'sim_src')


def argv_of(tmp, **kw):
    a = dict(x3=tmp / 'x3', mr=tmp / 'mr', v1=tmp / 'j' / 'v1', xr=tmp / 'xr', dev=tmp / 'dev', t1=tmp / 't1.json',
             dev_pairs=tmp / 'dev.jsonl', s100=tmp / 's100.txt', out=tmp / 'X.md')
    a.update(kw)
    return [x for k, v in a.items() for x in (f'--{k}', str(v))]


def roots_of(argv):
    v = dict(zip(argv[::2], argv[1::2]))
    D = REMOTE + '/data_storage/mvc'
    return ((REMOTE + '/benchmark/journal', str(Path(v['--v1']).parent)), (D + '/test', v['--mr']),
            (D + '/xmvc2', v['--xr']), (D + '/eval', v['--dev']))


def finish(argv):
    """inputs.json, files.sha256 and done of the score files under --x3, as the job writes them."""
    x3, roots = Path(argv[1]), roots_of(argv)
    (x3 / 'inputs.json').write_text(json.dumps({f'{p}{x}.jsonl': sha(ax.local(f'{p}{x}.jsonl', roots)) for _, p, _ in
                                                xl.work(*[r for r, _ in roots]) for x in ('', '_src')}))
    relist(x3)
    (x3 / 'done').write_text('job 77 2026-12-16 05:40:00\n')


def relist(x3):
    fs = ['inputs.json'] + sorted(f'scores/{p.name}' for p in (x3 / 'scores').glob('*.jsonl'))
    (x3 / 'files.sha256').write_text(''.join(f'{sha(x3 / f)}  {f}\n' for f in fs))


def write_world(tmp):
    rng = np.random.default_rng(3)
    pairs = {'vctk2k': tam.vctk_pairs(), 'ltc2k': tam.ltc_pairs(),
             'dev': [dict(p, pair_id='dev' + p['pair_id'][5:], set='dev') for p in tam.ltc_pairs()]}
    s100 = [p['pair_id'] for p in pairs['dev'][::2]]
    (tmp / 'j' / 'v1' / 'pairs').mkdir(parents=True)
    for s in ('vctk2k', 'ltc2k'):
        wj(tmp / 'j' / 'v1' / 'pairs' / f'{s}.jsonl', pairs[s])
    wj(tmp / 'dev.jsonl', pairs['dev'])
    (tmp / 's100.txt').write_text('\n'.join(s100) + '\n')
    src_e = sorted({p['source_speaker'] for p in pairs['vctk2k']})[1:]                # one speaker without a source E
    (tmp / 'j' / 'v1' / 'pairs' / 'vctk2k_source_E.json').write_text(json.dumps(
        {**{k: {'paths': ['x']} for k in src_e}, 's00': {'paths': []}}))
    argv, data = argv_of(tmp), {}
    for name, p, systems in xl.work(*[r for r, _ in roots_of(argv)]):
        s = name.split('_')[0]
        for x in ('', '_src'):
            f = Path(ax.local(f'{p}{x}.jsonl', roots_of(argv)))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f'{name}{x}\n')
        rows = []
        for n in systems:
            for q in pairs[s]:
                if (n == 'target_copy' and not q['P']) or (s == 'dev' and 'full' not in n and q['pair_id'] not in s100):
                    continue
                r = dict(pair_id=q['pair_id'], set=s, budget=30, system=n, lufs=-30 + rng.normal())
                for k in KEYS:
                    if k != 'sim_src' or s != 'vctk2k' or q['source_speaker'] in src_e:
                        r[f'{k}_own'] = 3 + rng.normal() if k == 'utmos' else 0.8 + 0.1 * rng.random()
                        r[f'{k}_n26'] = r[f'{k}_own'] + 0.05 * rng.normal()
                rows.append(r)
                data.setdefault((s, n), {})[q['pair_id']] = r
        wj(tmp / 'x3' / 'scores' / f'{name}.jsonl', rows)
    finish(argv)

    def est(s, a, b, k, pids=None):
        A, B = data[(s, a)], data[(s, b)]
        return float(np.mean([A[i][k] - B[i][k] for i in (A if pids is None else pids)]))
    strata = {(s, g): [p['pair_id'] for p in pairs[s] if stats.stratum(p['genders']) == g and
                       (s != 'vctk2k' or p['source_speaker'] in src_e)] for s in ('vctk2k', 'ltc2k') for g in stats.STRATA}
    nl = {g: [p['pair_id'] for p in pairs['vctk2k'] if p['P'] and p['pair_id'] in strata[('vctk2k', g)]]
          for g in stats.STRATA}
    H = [{'set': s, 'sys_b': b, 'metric': m, 'est': est(s, ax.MVC, b, f'{k}_own')} for s in ax.SETS for b in ax.COMPARATORS
         for k, m in (('utmos', 'utmos'), ('sim', 'sim_wavlm'))]
    (tmp / 't1.json').write_text(json.dumps({
        'families': {'H1': {'hypotheses': [h for h in H if h['sys_b'] == ax.CRT]},
                     'S': {'hypotheses': [h for h in H if h['sys_b'] != ax.CRT]}},
        'nl': {'strata': {g: {'est': est('vctk2k', ax.MVC, 'target_copy', 'sim_src_own', nl[g])} for g in stats.STRATA}},
        'l': {'strata': {f'{s}{g}': {'set': s, 'stratum': g, 'est': est(s, ax.MVC, 'knnvc', 'sim_src_own', v)}
                         for (s, g), v in strata.items()}}}))
    return argv, types.SimpleNamespace(pairs=pairs, s100=s100, data=data, est=est, strata=strata, nl=nl)


@pytest.fixture(scope='module')
def analysed(tmp_path_factory):
    argv, w = write_world(tmp_path_factory.mktemp('x3'))
    assert ax.main(argv) == 0
    out = Path(argv[argv.index('--out') + 1])
    return json.loads(out.with_suffix('.json').read_text()), out.read_text(), w, argv


def close(h, want, n, mode):
    for k in ('own', 'n26', 'change'):
        x = h[k]
        assert x['est'] == pytest.approx(want[k], abs=1e-12) and x['lo'] <= x['est'] <= x['hi']
        assert (x['n'], x['mode'], x['B'], x['fail_a'], x['fail_b']) == (n, mode, stats.B, 0, 0)
    assert h['change']['est'] == pytest.approx(h['n26']['est'] - h['own']['est'], abs=1e-12)


def test_differences_recomputed_independently(analysed):
    res, md, w, _ = analysed
    for s in ax.SETS:
        hs = res['sets'][s]['differences']
        assert [(h['sys_a'], h['sys_b'], h['quantity']) for h in hs] == \
            [(ax.MVC, b, q) for b in ax.COMPARATORS for q in ('utmos', 'sim')] + \
            [(v, ax.MVC, q) for v in xl.VARIANTS for q in ('utmos', 'sim')]
        for h in hs:
            a, b, q = h['sys_a'], h['sys_b'], h['quantity']
            own, n26 = (w.est(s, a, b, f'{q}_{k}') for k in ('own', 'n26'))
            close(h, {'own': own, 'n26': n26, 'change': n26 - own}, len(w.pairs[s]), at.MODE[s])
            assert f'| {a} − {b} | {am.civ(h["own"])} | {am.civ(h["n26"])} | {am.civ(h["change"])} | {len(w.pairs[s])} |' in md
        lv = res['sets'][s]['levels']
        assert set(lv) == {ax.MVC, *ax.COMPARATORS, *xl.VARIANTS, 'source_copy'}
        for n, r in lv.items():
            for k, _ in ax.LEVELS:
                assert r[k]['est'] == pytest.approx(np.mean([x[k] for x in w.data[(s, n)].values()]), abs=1e-12)


def test_leakage_uses_the_pairs_of_l_and_nl(analysed):
    res, md, w, _ = analysed
    for s in ax.SETS:
        src = {h['id']: h for h in res['sets'][s]['src']}
        want = [f'X3-L-{s}-{g}' for g in stats.STRATA] + (
            [f'X3-NL-{n}-{g}' for n in (ax.MVC, ax.CRT, 'knnvc') for g in stats.STRATA] if s == 'vctk2k' else [])
        assert list(src) == want
        for i, h in src.items():
            pids = w.strata[(s, h['stratum'])] if i.startswith('X3-L-') else w.nl[h['stratum']]
            own, n26 = (w.est(s, h['sys_a'], h['sys_b'], f'sim_src_{k}', pids) for k in ('own', 'n26'))
            close(h, {'own': own, 'n26': n26, 'change': n26 - own}, len(pids), at.MODE[s])
    assert md.count('(NL) |') == 6


def test_dev_comparisons(analysed):
    res, md, w, _ = analysed
    assert [(d['id'], d['a'], d['b']) for d in res['dev']] == [x[:3] for x in ax.DEV]
    for d in res['dev']:
        ids = w.s100 if d['set'] == 'dev_s100' else [p['pair_id'] for p in w.pairs['dev']]
        assert d['n_pairs'] == len(ids)
        A, B = (w.data[('dev', r.split('/')[1])] for r in (d['a'], d['b']))
        info = {p['pair_id']: stats.stratum(p['genders']) for p in w.pairs['dev']}
        for k, h in d['quantities'].items():
            pids = [i for i in ids if not k.startswith('sim_src') or info[i] == k[8:]]
            q = 'sim_src' if k.startswith('sim_src') else k
            own, n26 = (float(np.mean([A[i][f'{q}_{x}'] - B[i][f'{q}_{x}'] for i in pids])) for x in ('own', 'n26'))
            close(h, {'own': own, 'n26': n26, 'change': n26 - own}, len(pids), stats.LINKED)


def test_no_p_value_or_decision_and_the_header(analysed):
    res, md, _, _ = analysed
    assert not tx1.keys(res) & tx1.FORBIDDEN_KEYS
    for word in ('holm', 'p value', 'p-value', '| p |', 'reject', 'favour', 'better', 'worse', 'significan', 'improv'):
        assert word not in md.lower(), word
    head = md.split('## vctk2k')[0]
    for x in ('# Exploratory addition X-mvc-3', '**Exploratory (§9).**', '**Descriptive only.**', 'never replaces or relabels',
              f'B = {stats.B}, seed {stats.SEED}', 'largest |difference|'):
        assert x in head, x
    assert res['max_diff_to_t1'] < 1e-12 and res['frozen'] == am.FROZEN and res['done'].startswith('job 77')
    assert len(res['inputs']) == 19 + 36 + 6                  # inputs.json and 18 score files; 36 metric files; lists, T1


def test_analysis_refusals(tmp_path, analysed):
    with pytest.raises(SystemExit, match='an earlier output is never overwritten'):
        ax.main(analysed[3])

    def edit_rows(name, fn, again=True):
        def edit(argv):
            x3 = Path(argv[1])
            wj(x3 / 'scores' / f'{name}.jsonl', fn(rj(x3 / 'scores' / f'{name}.jsonl')))
            if again:
                relist(x3)
        return edit

    def t1(argv):
        p = Path(argv[argv.index('--t1') + 1])
        d = json.loads(p.read_text())
        d['families']['S']['hypotheses'][0]['est'] += 0.002
        p.write_text(json.dumps(d))
    for i, (edit, msg) in enumerate((
            (edit_rows('ltc2k_mvc', lambda r: r[1:]), '1/0 rows missing'),
            (edit_rows('ltc2k_mvc', lambda r: r + r[:1]), 'twice or not expected'),
            (edit_rows('ltc2k_mvc', lambda r: r[::-1], again=False), 'is not the file files.sha256 lists'),
            (edit_rows('dev_e1__T0_w0', lambda r: [dict(x, system='other') for x in r]), 'twice or not expected'),
            (lambda a: (Path(a[1]) / 'scores' / 'vctk2k_xmvc2.jsonl').unlink(), 'vctk2k_xmvc2.jsonl missing'),
            (lambda a: (Path(a[1]) / 'done').unlink(), 'done missing'),
            (lambda a: Path(ax.local(xl.work(*[r for r, _ in roots_of(a)])[0][1] + '.jsonl', roots_of(a))).write_text('x'),
             'is not the file the job read'),
            (t1, 'is not the published'))):
        d = tmp_path / str(i)
        d.mkdir()
        argv, _ = write_world(d)
        edit(argv)
        with pytest.raises(SystemExit, match=msg):
            ax.main(argv)
        assert not (d / 'X.md').exists()


def test_a_metric_file_whose_path_prefix_moved(tmp_path):
    """The journal's rows were rewritten on ceai to name their new home; no other difference is accepted."""
    argv, _ = write_world(tmp_path)
    p = xl.work(*[r for r, _ in roots_of(argv)])[1][1] + '.jsonl'
    here = Path(ax.local(p, roots_of(argv)))
    here.write_text('{"wav": "/datastore/nvquoc/crt/a.wav", "src": "/datastore/nvquoc/crt/b.wav", "utmos": 3.1}\n')
    own = sha(here)
    (tmp_path / 'moved').write_text(here.read_text().replace('/nvquoc/', '/ceai/'))
    there = sha(tmp_path / 'moved')
    x3, md = Path(argv[1]), tmp_path / 'X.md'
    (x3 / 'inputs.json').write_text(json.dumps({**json.loads((x3 / 'inputs.json').read_text()), p: there}))
    relist(x3)
    assert own != there and ax.main(argv) == 0
    res = json.loads(md.with_suffix('.json').read_text())
    assert [x for x in res['inputs'] if 'sha256_on_ceai' in x] == [
        {'path': str(here), 'sha256': own, 'sha256_on_ceai': there}]
    assert f'`{here}` sha256 {own}; on ceai {there}, only the path prefix differs' in md.read_text()
    md.unlink()
    md.with_suffix('.json').unlink()
    here.write_text(here.read_text().replace('3.1', '3.2'))
    with pytest.raises(SystemExit, match='is not the file the job read'):
        ax.main(argv)
    assert not md.exists()


# ── analyze_xmvc3.py on the real rows of this Mac ────────────

RES = REPO / 'paper' / 'mimi_vc' / 'results'
V1 = REPO / 'paper' / 'journal_extension' / 'results' / 'v1'
T1 = MVC_DIR / 'TEST_RESULTS_mvc_v1.json'
PAIRED = REPO / 'paper' / 'mimi_vc' / 'manuscript' / '03_results' / 'dev_paired.json'


@pytest.mark.skipif(not (RES / 'dev_eval').exists() or not (V1 / 'm' / 't4').exists() or not PAIRED.exists(),
                    reason='the T1 and Dev rows are not on this machine')
def test_real_rows_give_the_published_numbers(tmp_path, capsys):
    """Stored scores of every real row as the own-level scores, and a fixed offset per system and score at -26 LUFS; the
    X-mvc-2 variants are mvc_v1's rows under other names. The own-level estimates and CIs are then the published ones
    (families H1, S, L, NL; dev_paired.json), and every change is the difference of two offsets with a CI of width 0."""
    xr = tmp_path / 'xr'
    for s, p in xl.PART.items():
        for x in ('', '_src'):
            rows = [r for r in rj(RES / 'm' / p / 'metrics' / f'{s}_30{x}.jsonl') if r['system'].split('@')[0] == ax.MVC]
            wj(xr / 'm' / p / 'metrics' / f'{s}_30{x}.jsonl',
               [dict({k: r[k] for k in ('pair_id', 'utmos', 'sim_wavlm') if k in r}, system=r['system'].replace(ax.MVC, v))
                for v in xl.VARIANTS for r in rows])
    argv = argv_of(tmp_path, mr=RES, v1=V1, xr=xr, dev=RES / 'dev_eval', t1=T1, s100=MVC_DIR / 'pairs' / 'dev_s100.txt',
                   dev_pairs=RES / 'r1_meta' / 'pairs' / 'dev.jsonl')
    roots, off = roots_of(argv), {}
    for name, p, systems in xl.work(*[r for r, _ in roots]):
        src = {(r['pair_id'], r['system'].split('@')[0]): r['sim_wavlm'] for r in rj(ax.local(f'{p}_src.jsonl', roots))}
        rows = []
        for r in rj(ax.local(f'{p}.jsonl', roots)):
            if r['system'] not in systems:
                continue
            o = off.setdefault((name.split('_')[0] if name[:3] != 'dev' else name, r['system']),
                               {k: round(0.01 * (len(off) % 7) * m, 4) for k, m in zip(KEYS, (1, .1, .2))})
            own = dict(utmos=r['utmos'], sim=r['sim_wavlm'])
            if (r['pair_id'], r['system']) in src:
                own['sim_src'] = src[(r['pair_id'], r['system'])]
            rows.append(dict(pair_id=r['pair_id'], set=name.split('_')[0], budget=30, system=r['system'], lufs=-30.0,
                             **{f'{k}_own': v for k, v in own.items()}, **{f'{k}_n26': v + o[k] for k, v in own.items()}))
        wj(tmp_path / 'x3' / 'scores' / f'{name}.jsonl', rows)
    finish(argv)
    assert ax.main(argv) == 0
    capsys.readouterr()
    res, pub = json.loads((tmp_path / 'X.json').read_text()), json.loads(T1.read_text())
    assert res['max_diff_to_t1'] == 0

    def same(h, want, a, b, q):
        assert (h['own']['est'], h['own']['lo'], h['own']['hi'], h['own']['n']) == \
            (want['est'], want['lo'], want['hi'], want['n']), h.get('id')
        for k in ('est', 'lo', 'hi'):
            assert h['change'][k] == pytest.approx(a[q] - b[q], abs=1e-9)
    H = {(h['set'], h['sys_b'], h['metric']): h for f in ('H1', 'S') for h in pub['families'][f]['hypotheses']}
    L = {(x['set'], x['stratum']): x for x in pub['l']['strata'].values()}
    n = 0
    for s in ax.SETS:
        for h in res['sets'][s]['differences']:
            q, a, b = h['quantity'], off[(s, h['sys_a'])], off[(s, h['sys_b'])]
            zero = dict(est=0, lo=0, hi=0, n=h['own']['n'])
            same(h, H[(s, h['sys_b'], {'sim': 'sim_wavlm'}.get(q, q))] if h['sys_a'] == ax.MVC else zero, a, b, q)
            n += 1
        for h in res['sets'][s]['src']:
            want = L[(s, h['stratum'])] if h['sys_b'] == 'knnvc' else pub['nl']['strata'][h['stratum']]
            if h['sys_a'] == ax.MVC:
                same(h, want, off[(s, h['sys_a'])], off[(s, h['sys_b'])], 'sim_src')
                n += 1
    assert n == 2 * 14 + 4 + 2
    P = {(c['id'], c['set']): c for c in json.loads(PAIRED.read_text())['comparisons']}
    for d in res['dev']:
        c = P[(d['id'], d['set'])]
        assert (c['a'], c['b']) == (d['a'], d['b'])
        a, b = (off[('dev_' + r.replace('/', '__'), r.split('/')[1])] for r in (d['a'], d['b']))
        for k, h in d['quantities'].items():
            same(h, c['quantities'][k], a, b, 'sim_src' if k.startswith('sim_src') else k)
