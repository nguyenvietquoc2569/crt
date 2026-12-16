"""Tests of X-mvc-6 (DEVIATIONS_mvc_v1.md, "X-mvc-6"), the training ablations on Dev:
  - mvc/jobs/xmvc6_run.py: the runs and the arms, the folder without perturbed copies and its Whisper features, and, with
    the real train.py on a tiny corpus, that the wrapper changes nothing but the end of the training, that the arms see
    R1's batches, and that a run on other batches stops;
  - job_xmvc6_train.slurm with a fake train.py, and job_xmvc6.slurm on test_t1_jobs.World's synthetic ceai tree: the
    checks, lab_rows.py and xmvc6_run.py run for real, the network and the scorers are fakes;
  - submit_xmvc6.sh with a fake queue; dnsmos_xmvc6.py on a fake copy from ceai;
  - analyze_xmvc6.py on synthetic rows, recomputed here without its functions, and, where the October rows are on this
    Mac, on those: the effect of SNG on the full Dev set must be the one in dev_paired.json."""
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MVC_DIR = HERE.parent
REPO = MVC_DIR.parent
for p in (HERE, MVC_DIR, MVC_DIR / 'analysis', MVC_DIR / 'jobs'):
    sys.path.insert(0, str(p))
import analyze_xmvc1 as ax1  # noqa: E402
import analyze_xmvc6 as ax  # noqa: E402
import dnsmos_t1 as dt  # noqa: E402
import dnsmos_xmvc6 as dx  # noqa: E402
import stats  # noqa: E402
import test_t1_jobs as t1t  # noqa: E402
import test_xmvc4 as tx4  # noqa: E402
import test_xmvc5 as tx5  # noqa: E402
import xmvc6_run as x6  # noqa: E402

xc, x5 = x6.xc, x6.x5
SENTINEL, sha, wj, rj = t1t.SENTINEL, t1t.sha, t1t.wj, t1t.rj
V1 = tx5.V1
TRAIN_JOB, JOB = 'job_xmvc6_train.slurm', 'job_xmvc6.slurm'
DECISION = '\n## X-mvc-6 (16 Dec 2026, exploratory, Dev only)\n\n- Decided.\n'
RES = REPO / 'paper' / 'mimi_vc' / 'results'
R1_REAL = tx4.R1_REAL
ARMS = ('clean', 'nospk', 'small')


def problems(fn, *args, **kw):
    P = x6.tc.Problems()
    fn(*args, P, **kw)
    return P


def folder(tmp, name):
    (tmp / name).mkdir()
    return tmp / name


# ── the runs and the arms ────────────────────────────────────

def test_runs_change_only_what_their_name_says():
    assert len(x6.RUNS) == len(set(x6.RUNS)) == 15 and tuple(x6.ARMS) == ARMS and x6.STOP == 100_000
    D = '/datastore/ceai/crt/mimi_vc/data_storage/mvc'
    net = {'full': (f'{D}/runs/r1', 'ema_0100000.pt'), 'seed1': (f'{D}/runs/r1s1', 'ema_0100000.pt'),
           'pilot': (f'{D}/runs/p6_V', 'ema_last.pt'), **{a: (f'{D}/xmvc6/runs/{a}', 'ema_0100000.pt') for a in ARMS}}
    more = {'v1': {}, 'ng': {'cfg': 0.0, 'neg_src': 0.0}, 'v1_t1': {'temp': 1.0}}
    assert (V1['cfg'], V1['neg_src'], V1['temp']) == (1.0, 1.0, 0.0)
    for n in x6.RUNS:
        a, s = n.split('_', 1)
        assert x6.run_cfg(V1, n) == dict(V1, run_dir=net[a][0], ckpt=net[a][1], **more[s]), n
    assert x6.NETS['full'][2] == x5.NETS['m100'][2] and x6.NETS['pilot'][2] == x5.NETS['p60'][2]
    with pytest.raises(ValueError, match='temp'):
        x6.run_cfg({k: v for k, v in V1.items() if k != 'temp'}, 'full_v1_t1')


@pytest.mark.skipif(not R1_REAL.exists(), reason="R1's args.json is not on this machine")
def test_arms_change_only_their_setting():
    r1 = json.loads(R1_REAL.read_text())
    M, X = '/datastore/ceai/crt/mimi_vc/data_storage/mvc/mimi', '/x/mimi'
    sub = ('train-clean-100', 'train-clean-360', 'train-other-500')
    want = {'clean': dict(content='cb0', train_dirs=','.join(f'{X}/{s}' for s in sub), val_dirs=f'{X}/dev-clean'),
            'nospk': dict(spk=0), 'small': dict(d=512, layers=8, heads=8)}
    assert r1['train_dirs'] == ','.join(f'{M}/{s}' for s in sub) and (r1['content'], r1['whisper'], r1['spk']) == ('pcb0', 1, 192)
    for a in ARMS:
        got = vars(tx4.parse(xc.command(r1, tx4.parse, **x6.changes(a, r1, X), out='/x/run')))
        assert {k: v for k, v in got.items() if k not in xc.OFF and v != r1[k]} == dict(want[a], out='/x/run'), a
        assert got['steps'] == 200000 and got['seed'] == 0 and {k: got[k] for k in xc.OFF} == xc.OFF


def test_the_code_here_is_the_frozen_one(tmp_path):
    assert problems(x6.code, str(MVC_DIR / 'FREEZE_mvc_v1.sha256'), str(MVC_DIR)) == []
    for f in x6.CODE:
        (tmp_path / f).write_bytes((MVC_DIR / f).read_bytes())
    (tmp_path / 'whisper_feats.py').write_text('# changed\n')
    bad = problems(x6.code, str(MVC_DIR / 'FREEZE_mvc_v1.sha256'), str(tmp_path))
    assert len(bad) == 1 and 'whisper_feats.py: ' in bad[0]


# ── the folder without perturbed copies ──────────────────────

def test_mirror_and_features(tmp_path, capsys):
    """Through the real whisper_feats.py with its stand-in encoder: the features are those of the recordings, frame by
    frame, and R1's folder is left as it was."""
    pytest.importorskip('torch')
    pytest.importorskip('librosa')
    import encode_mimi as em
    import encode_perturbed as ep
    import test_encode_mimi as tem
    import test_whisper_feats as twf
    import whisper_feats as wh
    audio = tem.make_corpus(tmp_path / 'raw', n_utt=5)
    enc = em.MimiEncoder('cpu', model=tem.FakeMimi())
    em.encode_subset(enc, tmp_path / 'raw', 'train-x', tmp_path / 'm', shard_frames=40, log=lambda m: None,
                     reader=audio.__getitem__)
    wf = wh.WhisperFeat('cpu', model=twf.FakeEnc(), fe=twf.FakeFE())
    r1 = dict(train_dirs=str(tmp_path / 'm' / 'train-x'), val_dirs=str(tmp_path / 'm' / 'train-x'))
    bases = x6.shards(r1['train_dirs'])
    for b in bases:
        wh.feats_shard(wf, b, tmp_path / 'raw', 1, 7, reader=audio.__getitem__, perturb_fn=twf.flip, log=lambda m: None)
        np.save(b + '.spk.npy', np.zeros(3)), np.save(b + '.pcodes0.npy', np.zeros(3))
        Path(b + '.audit.jsonl').write_text('{}\n')
    before = {p: sha(p) for p in (tmp_path / 'm').rglob('*') if p.is_file()}
    X = str(tmp_path / 'x')
    need = 2 * sum(os.path.getsize(b + x6.FEATURES) for b in bases)                 # train-x is named twice in r1
    disk = lambda free: lambda path: types.SimpleNamespace(free=free if path == X else 0)     # noqa: E731
    assert problems(x6.mirror, r1, X, usage=disk(1.2 * need)) == []
    full = problems(x6.mirror, r1, X, usage=disk(1.05 * need))                      # a second call changes nothing
    assert len(full) == 1 and f'{X}: ' in full[0] and 'GiB free, the features need' in full[0]
    assert sorted(p.name for p in (tmp_path / 'x' / 'train-x').iterdir()) \
        == sorted(os.path.basename(b) + s for b in bases for s in x6.LINKS)
    assert len(bases) >= 4 and [o for _, o in x6.mirrored(X)] == [os.path.realpath(b + '.json')[:-5] for b in bases]
    assert len(problems(x6.features_check, X)) == len(bases)                       # nothing there yet
    for part in (0, 1, 2):
        x6.features(X, tmp_path / 'raw', part, 3, wf=wf, reader=audio.__getitem__)
    out = capsys.readouterr().out
    assert out.count('written') == len(bases) and 'were there' not in out
    for b, _ in x6.mirrored(X):
        rows, _, cod = em.load_shard(b)
        F = np.load(b + x6.FEATURES)
        assert F.shape == (len(cod), 768) and F.dtype == np.float16 and not os.path.islink(b + x6.FEATURES)
        for r in rows:
            w = wf(audio[ep.wav_path(tmp_path / 'raw', r)])[:r['frames']]
            assert np.array_equal(F[r['offset']:r['offset'] + r['frames']], w.astype(np.float16))
    assert problems(x6.mirror, r1, X, usage=disk(0)) == []                          # they are there: no room is needed
    assert problems(x6.features_check, X, n=20, shift=2) == []
    assert re.search(rf'features: {len(bases)} shards; distance .* at most 0\.\d\d', capsys.readouterr().out)
    assert {p: sha(p) for p in (tmp_path / 'm').rglob('*') if p.is_file()} == before


def test_features_check_finds_wrong_features(tmp_path):
    g = np.random.default_rng(0)
    o, n = tmp_path / 'm' / 'train-x', tmp_path / 'x' / 'train-x'
    o.mkdir(parents=True), n.mkdir(parents=True)
    old = np.cumsum(g.standard_normal((400, 768)), 0) / 10
    (o / 'shard_0000.json').write_text('[]')
    os.symlink(o / 'shard_0000.json', n / 'shard_0000.json')
    np.save(o / 'shard_0000.pwhisper0.npy', old.astype(np.float16))
    run = lambda x: (np.save(n / 'shard_0000.pwhisper0.npy', x.astype(np.float16)),  # noqa: E731
                     problems(x6.features_check, str(tmp_path / 'x'), n=100))[1]
    good = old + 0.05 * g.standard_normal(old.shape)
    assert run(good) == []
    assert 'distance 0 to the perturbed copy' in run(old)[0]                        # the perturbed features themselves
    for k in (1, -1, 5, -5):                                                        # k frames late
        assert f' at {-k:+d} frames' in run(np.roll(good, k, 0))[0], k
    for x in (np.nan, np.inf):
        assert f'distance {x}' in run(np.where(np.arange(400)[:, None] == 200, x, good))[0]
    assert 'the perturbed copy has (400, 768)' in run(good[:-1])[0]


# ── the wrapper around the real train.py ─────────────────────

@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    """A corpus of synthetic shards and R1 on it: the real train.py for 40 steps with v1's sampler, the perturbed streams
    and the speaker vectors, a snapshot every 10 steps."""
    torch = pytest.importorskip('torch')
    import test_data
    import test_train
    import train
    tmp = tmp_path_factory.mktemp('tiny')
    for d, spk in (('train-clean-100', 3), ('dev-clean', 2)):
        root = test_data.make_multi(tmp / 'm' / d, n_spk=spk)
        base = str(root / 'shard_0000')
        rows = json.load(open(base + '.json'))
        if d == 'dev-clean':                                                        # speakers of its own
            for r in rows:
                r['speaker'] = 'd' + r['speaker']
            json.dump(rows, open(base + '.json', 'w'))
        n = len(np.load(base + '.codes.npy'))
        np.save(base + '.pwhisper0.npy', np.random.default_rng(1).standard_normal((n, 768)).astype(np.float16))
        test_train.add_pcodes(root)
    argv = ['--train_dirs', str(tmp / 'm' / 'train-clean-100'), '--val_dirs', str(tmp / 'm' / 'dev-clean'), '--device', 'cpu',
            '--d', '32', '--layers', '2', '--heads', '4', '--content_dim', '8', '--spk', '4', '--whisper', '1', '--sampler',
            'prompt', '--tokens', '600', '--max_target', '30', '--pos', 'segment_random', '--seg_len', '20', '--sched',
            'const_tail', '--ada_single', '--p_drop_spk', '0.1', '--steps', '40', '--warmup', '5', '--log_every', '5',
            '--val_every', '10', '--ckpt_every', '5', '--snap_every', '10', '--sample_every', '20', '--n_samples', '0',
            '--stats_frames', '500', '--exclude_utts', str(tmp / 'none' / 'exclude.txt'), '--exclude_pairs',
            str(tmp / 'none.jsonl')]
    (tmp / 'none').mkdir()
    (tmp / 'none' / 'exclude.txt').write_text('no_such_utterance\n')
    (tmp / 'none' / 'audit_summary.json').write_text(json.dumps(
        {'audited_shards': ['train-clean-100/shard_0000', 'dev-clean/shard_0000']}))
    (tmp / 'none.jsonl').write_text('')
    torch.set_num_threads(2)
    train.main([*argv, '--out', str(tmp / 'r1')])
    r1 = {k: v for k, v in json.loads((tmp / 'r1' / 'args.json').read_text()).items() if k not in xc.OFF}
    (tmp / 'r1' / 'args.json').write_text(json.dumps(r1))           # as R1's, from before train.py had those options
    assert problems(x6.mirror, r1, str(tmp / 'mimi')) == []
    for b, o in x6.mirrored(str(tmp / 'mimi')):
        np.save(b + '.pwhisper0.npy', np.load(o + '.pwhisper0.npy') + np.float16(0.1))
    return tmp, r1, train, torch


def weights(torch, path):
    return torch.load(path, weights_only=False)


def arm_argv(tiny, arm, out, **more):
    tmp, r1, train, _ = tiny
    return xc.command(r1, train.parse, **dict(x6.changes(arm, r1, str(tmp / 'mimi')) if arm else {}, **more), out=str(out))


def test_the_wrapper_only_ends_the_training(tiny, capsys):
    """R1's own settings through run_train: the same weights at the same step, and no step after it."""
    tmp, r1, train, torch = tiny
    save = train.save_atomic
    x6.run_train(arm_argv(tiny, None, tmp / 'again'), str(tmp / 'r1'), stop=20)
    assert train.save_atomic is save and 'the snapshot of step 20 is written' in capsys.readouterr().out
    a, b = (weights(torch, tmp / d / 'ema_0000020.pt') for d in ('again', 'r1'))
    assert a['step'] == b['step'] == 20 and all(torch.equal(a['ema'][k], b['ema'][k]) for k in b['ema'])
    assert {k for k in a['args'] if a['args'][k] != b['args'][k]} == {'out'} and a['args']['steps'] == 40
    rows, resumed = x6.history(str(tmp / 'again'))
    assert sorted(rows) == [5, 10, 15, 20] and resumed == 0
    assert sorted(p.name for p in (tmp / 'again').glob('*.pt')) == ['ema_0000020.pt', 'last.pt']      # not that of step 10
    assert (tmp / 'r1' / 'ema_0000010.pt').exists()


def test_arms_see_r1s_batches(tiny, capsys, monkeypatch):
    tmp, r1, train, torch = tiny
    monkeypatch.setitem(x6.ARMS, 'small', dict(d=16, layers=1, heads=2))
    ref, _ = x6.history(str(tmp / 'r1'))
    for arm in ARMS:
        out = tmp / arm
        x6.run_train(arm_argv(tiny, arm, out), str(tmp / 'r1'), stop=20)
        rows, _ = x6.history(str(out))
        assert all(rows[s][k] == ref[s][k] for s in (5, 10, 15, 20) for k in x6.SAME)
        assert any(rows[s]['loss'] != ref[s]['loss'] for s in rows)                 # it is another network or content
        capsys.readouterr()
        assert problems(x6.trained, arm, str(out), r1, str(tmp / 'r1'), str(tmp / 'mimi'), stop=20) == []
        text = capsys.readouterr().out.splitlines()
        assert f"trained: {arm}, 20 steps, resumed 0 times, R1's batch and learning rate at 4 of 4 logged steps" in text[0]
        assert text[-1] == f'snapshot sha256 {sha(out / "ema_0000020.pt")}'
    keys = {a: set(weights(torch, tmp / a / 'ema_0000020.pt')['ema']) for a in (*ARMS, 'r1')}
    assert keys['clean'] == keys['r1'] and keys['nospk'] < keys['r1'] and keys['small'] < keys['r1']
    assert all(k.startswith('spk') for k in keys['r1'] - keys['nospk'])


def test_trained_refuses(tiny, monkeypatch):
    tmp, r1, *_ = tiny
    out = tmp / 'nospk2'
    x6.run_train(arm_argv(tiny, 'nospk', out), str(tmp / 'r1'), stop=20)
    run = lambda arm='nospk', stop=20: problems(x6.trained, arm, str(out), r1, str(tmp / 'r1'),  # noqa: E731
                                                str(tmp / 'mimi'), stop=stop)
    assert run() == []
    assert "['content', 'spk', 'train_dirs', 'val_dirs'] are not as the arm clean has them" in run('clean')[0]
    assert 'not every 5th up to 30' in run(stop=30)[0]
    log, st = out / 'train.log', out / 'stats.npz'
    good, rows = log.read_text(), rj(out / 'train.log')
    k = next(i for i, r in enumerate(rows) if r.get('step') == 15 and 'loss' in r)
    wj(log, [*rows[:k], dict(rows[k], seq=rows[k]['seq'] + 1), *rows[k + 1:]])
    assert '1 logged steps have another batch or learning rate than R1 (first 15)' in run()[0]
    wj(log, [*rows[:k], *(dict(r, seq=1, hours=0) if 'loss' in r else r for r in rows[k:])])
    assert run() == []                                                              # resumed at step 10: reported only
    log.write_text(good)
    st_good = st.read_bytes()
    np.savez(st, mean=np.load(st)['mean'] + 1, std=np.load(st)['std'])
    assert 'does not hold the statistics of R1' in run()[0]
    st.write_bytes(st_good)
    (out / 'ema_0000020.pt').unlink()
    assert 'ema_0000020.pt missing' in run()[0]


def test_other_batches_stop_the_training_and_a_resumed_run_goes_on(tiny, capsys):
    tmp, r1, train, torch = tiny
    with pytest.raises(SystemExit, match=r'ERROR: step 5: \[.*\], R1 \[.*\] \(batch, seq, lr\)'):
        x6.run_train(arm_argv(tiny, 'nospk', tmp / 'seed', seed=3), str(tmp / 'r1'), stop=20)
    assert not list((tmp / 'seed').glob('ema_*'))
    with pytest.raises(SystemExit, match='ERROR: step 5: '):
        x6.run_train(arm_argv(tiny, 'nospk', tmp / 'lr', lr=1e-4), str(tmp / 'r1'), stop=20)
    out, log = tmp / 'resumed', train.train
    x6.run_train(arm_argv(tiny, 'nospk', out, max_hours=1e-9), str(tmp / 'r1'), stop=20)      # ends after its first step
    assert weights(torch, out / 'last.pt')['step'] == 1 and not (out / 'ema_0000020.pt').exists()
    (out / 'ema_last.pt').unlink()
    x6.run_train(arm_argv(tiny, 'nospk', out), str(tmp / 'r1'), stop=20)                      # other batches from here on
    assert 'resumed from step 1' in capsys.readouterr().out and (out / 'ema_0000020.pt').exists()
    assert not (out / 'ema_0000030.pt').exists() and train.train is log
    ck = weights(torch, out / 'last.pt')                                                      # killed between the two files
    (out / 'ema_0000020.pt').unlink()
    assert ck['step'] == 20
    x6.run_train(arm_argv(tiny, 'nospk', out), str(tmp / 'r1'), stop=20)
    assert (out / 'ema_0000030.pt').exists() and not (out / 'ema_0000040.pt').exists()        # it ends at the next one


# ── the training job end to end ──────────────────────────────

SIM_TRAIN = 'import argparse, json, os, sys\nfrom pathlib import Path\nimport numpy as np\n\n\n' + tx4.PARSE + '''


def save_atomic(obj, path):
    Path(path).write_text(obj)


def train(a, mio=None, log=print):
    e = lambda k: float(os.environ.get(k, 0))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(a), indent=1))
    np.savez(out / 'stats.npz', mean=np.arange(4), std=np.ones(4))
    if a.content == 'cb0':
        for d in (a.train_dirs + ',' + a.val_dirs).split(','):
            assert all(Path(d, f'shard_0000{s}').exists() for s in ('.json', '.lat.npy', '.codes.npy', '.pwhisper0.npy'))
            assert not Path(d, 'shard_0000.pcodes0.npy').exists()
    last = out / 'last.pt'
    step = first = int(last.read_text()) if last.exists() else 0
    with open(out / 'train.log', 'a') as f:
        while step < a.steps:
            step += a.log_every
            m = json.dumps(dict(step=step, loss=2 / (1 + step / 1e4) + 0.01 * a.layers, lr=a.lr * min(1, (step + 1) / a.warmup),
                                batch=40 + step // 100 % 7 + int(first > 0 or e('SIM_ORDER')), seq=600, hours=(step - first) / 5e3))
            f.write(m + '\\n')
            f.flush()
            log(m)
            if step == e('SIM_STOP'):
                sys.exit(1)
            if step % a.ckpt_every == 0:
                save_atomic(str(step), last)
            if step % a.snap_every == 0:
                save_atomic(f'weights of {a.d} {a.spk} {a.content} at {step}', out / f'ema_{step:07d}.pt')


def main(argv=None):
    a = parse(argv)
    train(a)


if __name__ == '__main__':
    main()
'''
SIM_WHISPER = '''import os
import numpy as np


class WhisperFeat:
    def __init__(self, device):
        assert device == 'cuda'


def feats_shard(wf, base, raw, K, seed, pool=None, reader=None, perturb_fn=None, log=print):
    out = base + '.pwhisper0.npy'
    if os.path.exists(out):
        return False
    if os.environ.get('SIM_STOP_FEATURES') and 'dev-clean' in base:
        raise RuntimeError('boom')
    assert K == 1 and raw == '/raw' and perturb_fn('audio', 24000, None) == 'audio'
    old = np.load(os.path.realpath(base + '.json')[:-5] + '.pwhisper0.npy')
    np.save(out, old + np.float16(0.01))
    return True
'''
LAUNCH = '''import os, runpy, shutil, sys, types
if os.environ.get('SIM_FREE'):
    shutil.disk_usage = lambda path: types.SimpleNamespace(free=int(os.environ['SIM_FREE']))
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(sys.argv[0])
runpy.run_path(sys.argv[0], run_name='__main__')
'''                                                                                 # a python whose disk has SIM_FREE bytes
SUBSETS = ('train-clean-100', 'train-clean-360', 'train-other-500', 'dev-clean')


class TrainWorld:
    """$WORK_DIR/mvc with the simulators as train.py and whisper_feats.py, its frozen list and the log; R1's shards and
    R1's run, made by the simulator."""

    def __init__(self, tmp, log=DECISION):
        self.tmp, self.n_job = tmp, 600
        self.C, self.M = tmp / 'w' / 'mvc', tmp / 'w' / 'data_storage' / 'mvc'
        self.X, self.R1 = self.M / 'xmvc6', self.M / 'runs' / 'r1'
        self.disk = tmp / 'node' / 'mvc_xmvc6_clean'                                  # job_xmvc6_train.slurm's MIMI
        self.disk.parent.mkdir(parents=True)
        (self.C / 'jobs').mkdir(parents=True)
        for f in ('xmvc6_run.py', 'xmvc5_run.py', 'xmvc4_check.py', 'xmvc2_check.py', 't1_check.py'):
            (self.C / 'jobs' / f).symlink_to(t1t.JOBS / f)
        for f in x6.CODE:
            (self.C / f).write_text({'train.py': SIM_TRAIN, 'whisper_feats.py': SIM_WHISPER,
                                     'mimi_io.py': 'MimiIO = str\n'}.get(f, f'# {f} stub\n'))
        g = np.random.default_rng(0)
        for d in SUBSETS:
            o = self.M / 'mimi' / d
            o.mkdir(parents=True)
            for s in ('.json', '.lat.npy', '.codes.npy', '.spk.npy', '.pcodes0.npy', '.audit.jsonl'):
                (o / f'shard_0000{s}').write_text(f'{d}{s}')
            np.save(o / 'shard_0000.pwhisper0.npy', np.cumsum(g.standard_normal((50, 8)), 0).astype(np.float16))
        dirs = [str(self.M / 'mimi' / d) for d in SUBSETS]
        argv = [x for x in tx4.R1_ARGV if x not in ('--train_dirs', '/d/a,/d/b', '--val_dirs', '/d/dev')]
        subprocess.run([sys.executable, str(self.C / 'train.py'), *argv, '--train_dirs', ','.join(dirs[:3]), '--val_dirs',
                        dirs[3], '--out', str(self.R1)], check=True, stdout=subprocess.DEVNULL)
        ref = self.R1 / 'args.json'
        ref.write_text(json.dumps({k: v for k, v in json.loads(ref.read_text()).items() if k not in xc.OFF}, indent=1))
        (self.C / 'FREEZE_mvc_v1.sha256').write_text(
            '# Section 1\n' + ''.join(f'{sha(self.C / f)}  mvc/{f}\n' for f in x6.CODE) + f'{sha(ref)}  {ref}\n')
        (self.C / 'DEVIATIONS_mvc_v1.md').write_text('# log\n' + log)
        self.calls_file = tmp / 'calls.txt'
        (tmp / 'launch.py').write_text(LAUNCH)
        (tmp / 'env.sh').write_text(f'''WORK_DIR={tmp}/w
MVC={self.M}
RAW=/raw
python() {{
  [ "$1" = -u ] && shift
  echo "$2 ${{OMP_NUM_THREADS:-}}" >> {self.calls_file}
  {sys.executable} {tmp}/launch.py "$@"
}}
''')

    def run(self, arm, **env):
        text = (t1t.JOBS / TRAIN_JOB).read_text()
        assert text.count(t1t.ENV_LINE) == 1 and text.count('/tmp/') == text.count('\nMIMI=/tmp/mvc_xmvc6_clean\n') == 1
        script = self.tmp / 'run_train.sh'
        script.write_text(text.replace(t1t.ENV_LINE, f'source {self.tmp}/env.sh')
                          .replace('MIMI=/tmp/mvc_xmvc6_clean', f'MIMI={self.disk}'))
        self.n_job += 1
        e = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'ARM', 'OMP_NUM_THREADS')}
        e.update(env, SLURM_JOB_ID=str(self.n_job), PYTHONDONTWRITEBYTECODE='1', **({'ARM': arm} if arm else {}))
        p = subprocess.run(['bash', str(script)], capture_output=True, text=True, env=e)
        return p.returncode, p.stdout + p.stderr

    def steps(self):
        lines = self.calls_file.read_text().splitlines() if self.calls_file.exists() else []
        self.calls_file.unlink(missing_ok=True)
        return [x.strip() for x in lines]

    def tree(self):
        return {str(p): sha(p) for p in (self.tmp / 'w').rglob('*') if p.is_file() and self.X not in p.parents}


def test_training_job_end_to_end(tmp_path):
    w = TrainWorld(tmp_path)
    before, r1 = w.tree(), json.loads((w.R1 / 'args.json').read_text())
    want = {'clean': dict(content='cb0', train_dirs=','.join(f'{w.disk}/{d}' for d in SUBSETS[:3]),
                          val_dirs=f'{w.disk}/dev-clean'), 'nospk': dict(spk=0), 'small': dict(d=512, layers=8, heads=8)}
    made = {'clean': '768 192 cb0', 'nospk': '768 0 pcb0', 'small': '512 192 pcb0'}
    for arm in ARMS:
        rc, out = w.run(arm)
        assert rc == 0, out[-3000:]
        feats = ['mirror', *['features 2'] * 4, 'features_check'] if arm == 'clean' else []
        assert w.steps() == ['code', *feats, 'args', 'train', 'trained']
        run = w.X / 'runs' / arm
        assert json.loads((run / 'args.json').read_text()) == {**xc.OFF, **r1, **want[arm], 'out': str(run)}
        snap = run / 'ema_0100000.pt'
        assert snap.read_text() == f'weights of {made[arm]} at 100000'
        assert sorted(p.name for p in run.iterdir()) == ['args.json', snap.name, 'last.pt', 'stats.npz', 'train.log']
        assert not list(w.disk.parent.iterdir())                                    # the features are gone with the job
        assert (run / 'last.pt').read_text() == '100000' and len(rj(run / 'train.log')) == 1000
        assert "resumed 0 times, R1's batch and learning rate at 1000 of 1000 logged steps" in out
        assert re.fullmatch(rf'job {w.n_job} \d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d snapshot sha256 {sha(snap)}\n',
                            (w.X / f'{arm}.done').read_text())
    assert sorted(p.name for p in w.X.iterdir()) == ['clean.done', 'nospk.done', 'runs', 'small.done']
    assert w.tree() == before                                                       # nothing written outside $X
    rc, out = w.run('clean')
    assert rc == 1 and 'clean.done exists: the arm is trained; nothing run' in out and not w.steps()


def test_training_job_refusals(tmp_path):
    w = TrainWorld(folder(tmp_path, 'a'), log='\nX-mvc-6 is mentioned, not decided\n')
    rc, out = w.run('nospk')
    assert rc == 1 and 'has no section X-mvc-6: log the decision first' in out and not w.steps() and not w.X.exists()
    w = TrainWorld(folder(tmp_path, 'b'))
    for arm in ('', 'full'):
        rc, out = w.run(arm)
        assert rc == 1 and f"ARM='{arm}' is not clean, nospk or small" in out and not w.steps()
    rc, out = w.run('nospk', SIM_ORDER='1')                                         # other batches than R1's
    assert rc == 1 and 'ERROR: step 100: [42, 600, ' in out and w.steps() == ['code', 'args', 'train']
    assert 'find the cause, or resubmit' in out and not (w.X / 'nospk.done').exists()
    rc, out = w.run('clean', SIM_FREE='1000')                                       # no room on the node's disk
    assert rc == 1 and f'ERROR: {w.disk}: 0.0 GiB free, the features need 0.0' in out and w.steps() == ['code', 'mirror']
    assert not w.disk.exists()
    rc, out = w.run('clean', SIM_STOP_FEATURES='1')
    assert rc == 1 and 'the features are not complete: nothing trained' in out and not w.disk.exists()
    assert w.steps() == ['code', 'mirror', *['features 2'] * 4] and not (w.X / 'runs' / 'clean').exists()
    w.disk.symlink_to(w.M / 'mimi')                                                  # not a folder: left alone
    rc, out = w.run('clean')
    assert rc == 1 and f'{w.disk} is not a folder of this account: nothing trained' in out and w.steps() == ['code']
    assert w.disk.is_symlink() and len(list((w.M / 'mimi').iterdir())) == 4
    w.disk.unlink()
    (w.C / 'data.py').write_text('# changed\n')
    rc, out = w.run('small')
    assert rc == 1 and 'data.py: ' in out and 'nothing trained' in out and w.steps()[-1] == 'code'


def test_training_job_goes_on_from_the_folder_of_a_killed_job(tmp_path):
    w = TrainWorld(tmp_path)
    assert problems(x6.mirror, json.loads((w.R1 / 'args.json').read_text()), str(w.disk)) == []
    f = 'dev-clean/shard_0000.pwhisper0.npy'
    np.save(w.disk / f, np.load(w.M / 'mimi' / f) + np.float16(0.01))
    rc, out = w.run('clean')
    assert rc == 0 and out.count('were there') == 1 and out.count('of the recordings written') == 3, out[-2000:]
    assert not w.disk.exists()
    (w.X / 'clean.done').unlink()                                                    # stopped before the checks ended
    w.steps()
    rc, out = w.run('clean')
    assert rc == 0 and w.steps() == ['code', 'trained'] and (w.X / 'clean.done').exists() and not w.disk.exists()


def test_training_job_resumes(tmp_path):
    w = TrainWorld(tmp_path)
    rc, out = w.run('small', SIM_STOP='50500')                                      # 500 steps after the last checkpoint
    assert rc == 1 and 'resubmit to continue from' in out and not (w.X / 'small.done').exists()
    rc, out = w.run('small')
    assert rc == 0 and "resumed 1 times, R1's batch and learning rate at 500 of 1000 logged steps" in out, out[-2000:]
    w.steps()
    (w.X / 'small.done').unlink()                                                   # stopped before the checks ended
    rc, out = w.run('small')
    assert rc == 0 and w.steps() == ['code', 'trained'] and (w.X / 'small.done').exists()
    (w.X / 'small.done').unlink()
    log = w.X / 'runs' / 'small' / 'train.log'
    log.write_text(''.join(log.read_text().splitlines(True)[:-1]))                   # the checks find a fault
    rc, out = w.run('small')
    assert rc == 1 and 'has 999 logged steps' in out and 'small.done not written' in out and not (w.X / 'small.done').exists()


def test_jobs_follow_the_ceai_rules():
    sb = {}
    for j in (TRAIN_JOB, JOB, 'job_r1.slurm'):
        text = (t1t.JOBS / j).read_text()
        for x in ('--account=uit', '--partition=normal', '--gres=gpu:2g.35gb:1', '--nodes=1'):
            assert text.count(f'#SBATCH {x}\n') == 1, (j, x)
        assert int(re.search(r'#SBATCH --time=(\d\d):00:00\n', text)[1]) <= 72
        sb[j] = [x for x in text.splitlines() if x.startswith('#SBATCH') and not re.search('--(job-name|output|error|time)', x)]
        if j != 'job_r1.slurm':
            assert re.search(r'#SBATCH --job-name=mvc_xmvc6(_train)?\n', text)      # slot_wait.sh counts mvc_* as CRT's
            assert 'vctk2k.jsonl' not in text and 'ltc2k.jsonl' not in text         # no pair list of a test set
    assert sb[TRAIN_JOB] == sb['job_r1.slurm']                                      # R1's resources


# ── the evaluation job end to end ────────────────────────────

SIM6 = '''import os, sys
sys.path[:0] = {path!r}
import test_xmvc5 as t5
import xmvc6_run as x6
x5 = x6.x5
a = sys.argv[2:]
tool = os.path.basename(sys.argv[1])
if tool == 'run_mvc.py':
    sys.exit(t5.sim_run_mvc(a))
if tool == 'xmvc5_run.py':
    sys.exit(x5.main(a))
D = {M!r}
x6.N_PAIRS = 107
x6.NETS = {{n: (r.replace('/datastore/ceai/crt/mimi_vc/data_storage/mvc', D), c, None if s is None else
               x5.tc.sha256_file(r.replace('/datastore/ceai/crt/mimi_vc/data_storage/mvc', D) + '/' + c))
           for n, (r, c, s) in x6.NETS.items()}}
sys.exit(x6.main(a))
'''


class World(t1t.World):
    """test_t1_jobs.World with Dev (107 pairs here), the three arms trained, X-mvc-4 done, the October run of the control
    and the X-mvc-6 decision in the log."""

    def __init__(self, tmp, log=DECISION):
        super().__init__(tmp)
        for f in ('xmvc1_check.py', 'xmvc2_check.py', 'xmvc4_check.py', 'xmvc5_run.py', 'xmvc6_run.py'):
            (self.C / 'jobs' / f).symlink_to(t1t.JOBS / f)
        self.X = self.M / 'xmvc6'
        self.dev, self.s100 = tx5.dev_lists(tmp)
        (self.J / 'pairs' / 'dev.jsonl').write_text((tmp / 'dev.jsonl').read_text())
        (self.C / 'pairs').mkdir()
        (self.C / 'pairs' / 'dev_s100.txt').write_text((tmp / 's100.txt').read_text())
        for n, (r, c, _) in x6.NETS.items():
            f = Path(r.replace('/datastore/ceai/crt/mimi_vc/data_storage/mvc', str(self.M))) / c
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(n.encode())
            if n in ARMS:
                (f.parent / 'args.json').write_text('{}')
                (f.parent / 'train.log').write_text('{}\n')
                (self.X / f'{n}.done').write_text(f'job 1 2026-12-19 00:00:00 snapshot sha256 {sha(f)}\n')
        (self.M / 'xmvc4').mkdir()
        for s in ('train', 'vctk2k', 'ltc2k'):
            (self.M / 'xmvc4' / f'{s}.done').write_text('job 1\n')
        env = (tmp / 'env.sh').read_text()
        route = '*/t1_check.py|*/lab_rows.py)'
        assert env.count(route) == 1
        (tmp / 'sim6.py').write_text(SIM6.format(path=[str(HERE), str(MVC_DIR / 'jobs')], M=str(self.M)))
        (tmp / 'env.sh').write_text(env.replace(route, f'*/run_mvc.py|*/xmvc5_run.py|*/xmvc6_run.py) {sys.executable} '
                                                       f'{tmp}/sim6.py "${{a[@]}}" ;;\n    */t1_check.py|*/xmvc1_check.py|'
                                                       '*/lab_rows.py)'))
        with open(self.C / 'DEVIATIONS_mvc_v1.md', 'a') as f:
            f.write(log)
        ad = tx5.Base()
        ad.load('cuda', **self.cfgs['mvc_v1'])
        wj(tmp / 'p.jsonl', [r for r in self.dev if r['pair_id'] in self.s100])
        tx5.harness(ad, 'r2_1_c1_w1', '', tmp / 'p.jsonl', self.M / 'eval' / 'r2_1' / 'r2_1_c1_w1' / 'conv')

    def selection(self):
        super().selection()
        for k, v in self.cfgs.items():
            v.update(temp=0.0 if v['mode'] == 'convert' else 1.0, relax_k=2)
            (self.cfg_dir / f'{k}.json').write_text(json.dumps(v) + '\n')
        self.write_record()

    def runx(self, **env):
        return self.run(JOB, PYTHONDONTWRITEBYTECODE='1', **env)

    def tree(self):
        return {str(p): sha(p) for p in self.W.rglob('*') if p.is_file() and self.X not in p.parents}


LISTED = [*(f'cfg/{n}.json' for n in x6.RUNS), 'snapshots.sha256', 'pairs_dev.jsonl', *(f'{a}.done' for a in ARMS),
          *(f'runs/{a}/{f}' for a in ARMS for f in ('args.json', 'train.log')),
          *(f'{d}/dev_30{k}.jsonl' for d in ('rows', 'metrics', 'ecapa') for k in ('', '_src')), 'guard/dev_30.jsonl']


def test_job_end_to_end(tmp_path):
    w = World(tmp_path)
    before = w.tree()
    rc, out = w.runx()
    assert rc == 0, out[-3000:]
    assert SENTINEL not in out and 'failed steps: none' in out                      # counts only
    calls = w.calls()
    conv = [c for c in calls if '/run_mvc.py ' in c]
    assert [re.search(r'--name (\S+)', c)[1] for c in conv] == ['mvc_v1', *x6.RUNS]
    assert f'--pairs {w.X}/pairs_control.jsonl ' in conv[0] and f'--out_dir {w.X}/repro/job{w.n_job}_r0 ' in conv[0]
    assert all(f'--pairs {w.X}/pairs_dev.jsonl --set dev --budget 30 ' in c and c.endswith(f'--out_dir {w.X}/conv --device cuda')
               for c in conv[1:])
    for c, n in zip(conv[1:], x6.RUNS):
        cfg = json.loads(re.search(r'--cfg (\{.*\}) --out_dir', c)[1])
        net, _, more = n.partition('_')
        r, ck, _ = x6.NETS[net]
        assert cfg['run_dir'] == r.replace('/datastore/ceai/crt/mimi_vc/data_storage/mvc', str(w.M)) and cfg['ckpt'] == ck
        assert {k for k in cfg if cfg[k] != w.cfgs['mvc_v1'][k]} - {'run_dir', 'ckpt'} \
            == {'v1': set(), 'ng': {'cfg', 'neg_src'}, 'v1_t1': {'temp'}}[more]
    tools = [os.path.basename(c.split()[0]) + (' ' + c.split()[1] if re.search('check.py|_run.py', c.split()[0]) else '')
             for c in calls if c.split()[0] != '-c']
    at = tools.index
    assert at('t1_check.py selection') < at('xmvc6_run.py setup') < at('run_mvc.py') < at('xmvc5_run.py same') \
        < at('xmvc6_run.py runs') < at('xmvc6_run.py conv') < at('t1_check.py drift_ecapa') < at('t1_check.py drift_m') \
        < at('lab_rows.py') < at('t1_check.py metrics') < at('t1_check.py ecapa') < at('acoustic_guard.py') \
        < at('t1_check.py guard') < at('xmvc1_check.py files')
    J, WLM = w.J, f'{w.J}/models/wavlm-base-plus-sv'
    met = [c for c in calls if '/metrics.py ' in c][1:]                             # the first is the drift check
    assert met == [f'{J}/metrics.py --in_jsonl {w.X}/rows/dev_30.jsonl --out_jsonl {w.X}/metrics/dev_30.jsonl --metrics '
                   f'wer,sim,utmos --whisper_models large-v3 --wavlm_model {WLM} --device cuda',
                   f'{J}/metrics.py --in_jsonl {w.X}/rows/dev_30_src.jsonl --out_jsonl {w.X}/metrics/dev_30_src.jsonl '
                   f'--metrics sim --wavlm_model {WLM} --device cuda']
    ids = [r['pair_id'] for r in w.dev]
    assert [r['pair_id'] for r in rj(w.X / 'pairs_dev.jsonl')] == ids
    assert [r['pair_id'] for r in rj(w.X / 'pairs_control.jsonl')] == [p for p in ids if p in w.s100][:16]
    for f in ('rows/dev_30', 'metrics/dev_30', 'ecapa/dev_30', 'guard/dev_30'):
        assert {(r['pair_id'], r['system']) for r in rj(w.X / f'{f}.jsonl')} == {(p, n) for p in ids for n in x6.RUNS}
    assert (w.X / 'snapshots.sha256').read_text().count('\n') == 6
    assert (w.X / 'xmvc6.sha256').read_text() == ''.join(f'{sha(w.X / f)}  {f}\n' for f in LISTED)
    assert re.fullmatch(rf'job {w.n_job} \S+ \S+ selection sha256 {sha(w.record)}\n', (w.X / 'done').read_text())
    assert w.tree() == before and not list(w.X.rglob('*.summary.json'))             # nothing written outside $X
    rc, out = w.runx()
    assert rc == 1 and 'X-mvc-6 is done; nothing run' in out and not w.calls('run_mvc.py')


def test_job_goes_on_after_a_stop_and_scores_nothing_before(tmp_path):
    w = World(tmp_path)
    rc, out = w.runx(SIM_STOP='nospk_ng')
    assert rc == 1 and 'failed steps: conv_nospk_ng: nothing scored' in out and not (w.X / 'rows').exists()
    assert not [c for c in w.calls() if '/lab_rows.py' in c or '/metrics.py' in c] and not (w.X / 'done').exists()
    for d in ('ecapa', 'guard'):                                                    # the second job stops while it scores
        (w.X / d / 'dev_30.jsonl').mkdir(parents=True)
    rc, out = w.runx()
    assert rc == 1 and 'failed steps: ecapa ecapa_check guard guard_check:' in out and not (w.X / 'done').exists()
    for d in ('ecapa', 'guard'):
        (w.X / d / 'dev_30.jsonl').rmdir()
    rc, out = w.runx()
    assert rc == 0 and (w.X / 'done').exists(), out[-3000:]


def test_job_refusals(tmp_path):
    w = World(folder(tmp_path, 'a'), log='\nX-mvc-6 is mentioned, not decided\n')
    rc, out = w.runx()
    assert rc == 1 and 'has no section X-mvc-6: log the decision first' in out and not w.calls()
    w = World(folder(tmp_path, 'b'))
    for f in (w.X / 'small.done', w.M / 'xmvc4' / 'ltc2k.done'):
        text = f.read_text()
        f.unlink()
        rc, out = w.runx()
        assert rc == 1 and f'{f} missing: nothing run' in out and not w.calls()
        f.write_text(text)
    rc, out = w.runx(SIM_OTHER='another library version')
    assert rc == 1 and 'does not give the Dev audio of R2.1 any more: nothing converted' in out and not (w.X / 'conv').exists()
    f = w.X / 'runs' / 'clean' / 'ema_0100000.pt'
    f.write_bytes(b'other weights')
    rc, out = w.runx()
    assert rc == 1 and 'not' in out and 'as its training job recorded' in out and 'nothing converted' in out
    assert not (w.X / 'conv').exists()
    (w.C / 'run_mvc.py').write_text('# changed\n')
    rc, out = w.runx()
    assert rc == 1 and 'mvc/*.py differ from the code of the record' in out and 'nothing run' in out


# ── submit_xmvc6.sh ──────────────────────────────────────────

class Queue(t1t.Queue):
    """The fakes of test_t1_jobs.Queue for submit_xmvc6.sh: a training job leaves <arm>.done, the evaluation done, when
    it has left the queue, unless named in lost. pgrep finds the earlier submitters `busy` times."""

    def __init__(self, tmp, log=DECISION, busy=0, lost=(), polls=0):
        super().__init__(tmp, polls=polls)
        self.X = self.R / 'data_storage' / 'mvc' / 'xmvc6'
        (self.R / 'mvc' / 'DEVIATIONS_mvc_v1.md').write_text('# log\n' + log)
        f = self.R / 'benchmark/journal/submit_ceai.sh'
        text = f.read_text()
        assert text.count('  *PART=*)') == 1
        f.write_text(text.replace('  *PART=*)', f'  *{TRAIN_JOB}*) d={self.X}/${{2##*ARM=}}.done ;;\n  *{JOB}*) d={self.X}/done '
                                                ';;\n  *PART=*)'))
        (tmp / 'no_done').write_text(''.join(f'{self.X}/{x}\n' for x in lost))
        n = tmp / 'polls'
        (self.R / 'bin' / 'pgrep').write_text(f'#!/bin/bash\necho "$@" >> {n}\n[ $(wc -l < {n}) -le {busy} ]\n')
        (self.R / 'bin' / 'pgrep').chmod(0o755)
        self.polls = n

    def run(self, *args, **env):
        script = self.tmp / 'submit_xmvc6.sh'
        script.write_text((t1t.JOBS / 'submit_xmvc6.sh').read_text().replace('/datastore/ceai/crt/mimi_vc', str(self.R)))
        e = dict({k: v for k, v in os.environ.items() if k != 'NOWAIT'}, PAUSE='0', **env,
                 PATH=f'{self.R}/bin:{os.environ["PATH"]}')
        p = subprocess.run(['bash', str(script), *args], capture_output=True, text=True, env=e)
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        self.log.unlink(missing_ok=True)
        return p.returncode, p.stdout + p.stderr, [x for x in lines if not x.startswith('squeue')]


def job_lines(*steps):
    return [x for s in steps for x in ('slot_wait', f'submit {JOB}  in journal' if s == 'eval' else
                                       f'submit {TRAIN_JOB} --export=ALL,ARM={s} in journal')]


def test_submit(tmp_path):
    q = Queue(folder(tmp_path, 'a'), busy=3, polls=2)                                  # the first job is in the queue for a while
    rc, out, log = q.run()
    assert rc == 0 and log == job_lines(*ARMS, 'eval'), (out, log)
    assert out.count('waiting for submit_xmvc4.sh, submit_xmvc5.sh and submit_xmvc7.sh') == 1 and len(q.polls.read_text().splitlines()) == 4
    assert 'jobs/submit_xmvc[457]\\.sh' in q.polls.read_text()
    assert 'X-mvc-6 is done: copy the files' in out and 'ERROR' not in out
    rc, out, log = q.run()
    assert rc == 1 and 'clean.done exists: this step is done; nothing submitted' in out and log == []
    rc, out, log = q.run('eval')
    assert rc == 1 and 'this step is done; nothing submitted' in out and log == []
    q = Queue(folder(tmp_path, 'b'), lost=('nospk.done',))                                              # one training stops
    rc, out, log = q.run(NOWAIT='1')
    assert rc == 1 and log == job_lines(*ARMS) and not q.polls.exists()
    assert 'nospk.done missing: job 102 stopped; the next step goes on' in out
    assert 'nospk.done missing: nospk is not trained; eval not submitted' in out
    (q.tmp / 'no_done').write_text(f'{q.X}/done\n')
    rc, out, log = q.run('nospk', 'eval')                                           # then the evaluation stops
    assert rc == 1 and log == job_lines('nospk', 'eval') and 'done missing: job 105 stopped; resubmit with' in out
    (q.tmp / 'no_done').write_text('')
    rc, out, log = q.run('eval')
    assert rc == 0 and log == job_lines('eval')
    rc, out, log = q.run('full')
    assert rc == 1 and 'full is not a step' in out and log == []
    rc, out, log = Queue(folder(tmp_path, 'c'), log='X-mvc-6\n').run()
    assert rc == 1 and 'log the decision first; nothing submitted' in out and log == []


# ── synthetic results on the Mac ─────────────────────────────

value = tx5.value


def results(tmp, rows_of=None):
    """The X-mvc-6 tree on the Mac for the 107 synthetic pairs, with the job's list, R1's log and the controls.
    rows_of(run): real metric rows (target, source) and DNSMOS rows for this run on the 1,000 pairs of Dev."""
    dev = rj(RES / 'r1_meta' / 'pairs' / 'dev.jsonl') if rows_of else tx5.dev_lists(tmp)[0]
    wj(tmp / 'dev.jsonl', dev)
    xr, r1 = tmp / 'xr', tmp / 'r1'
    wj(xr / 'pairs_dev.jsonl', dev)
    T, S, E, ES, G = [], [], [], [], []
    (xr / 'cfg').mkdir()
    for n in x6.RUNS:
        (xr / 'cfg' / f'{n}.json').write_text(json.dumps(x6.run_cfg(V1, n)) + '\n')
        real, dn = rows_of(n) if rows_of else None, []
        for p in dev:
            k = p['pair_id']
            wav_ = f'/datastore/ceai/crt/mimi_vc/data_storage/mvc/xmvc6/conv/dev/30/{n}/{k}.wav'
            T.append(dict(real[0][k], system=n) if real else
                     dict(pair_id=k, system=n, wav=wav_, sim_wavlm=value(n, k, 'sim'), utmos=value(n, k, 'utmos') + 3,
                          wer_large_v3={'S': int(value(n, k, 'S') * 4), 'D': 1, 'I': 0, 'N': 10 + len(k) % 7, 'hyp': 'h'}))
            S.append(dict(real[1][k], system=f'{n}@src') if real else
                     dict(pair_id=k, system=f'{n}@src', sim_wavlm=value(n, k, 'src')))
            E.append(dict(pair_id=k, system=n, sim_ecapa=value(n, k, 'e')))
            ES.append(dict(pair_id=k, system=f'{n}@src', sim_ecapa=value(n, k, 'es')))
            G.append(dict(pair_id=k, system=n, hnr=value(n, k, 'h') * 10, rms_db_diff=value(n, k, 'r') * -10))
            dn.append(dict(real[2][k], system=n) if real else
                      dict(pair_id=k, system=n, OVRL=value(n, k, 'o') + 2, P808=value(n, k, 'p') + 3))
        wj(xr / 'dnsmos' / f'dev_30_{n}.jsonl', dn)
    for f, r in (('metrics/dev_30', T), ('metrics/dev_30_src', S), ('ecapa/dev_30', E), ('ecapa/dev_30_src', ES),
                 ('guard/dev_30', G), ('rows/dev_30', [1]), ('rows/dev_30_src', [1])):
        wj(xr / f'{f}.jsonl', r)
    a1 = {**xc.OFF, 'content': 'pcb0', 'spk': 192, 'd': 768, 'layers': 16, 'heads': 12, 'train_dirs': '/m/a,/m/b',
          'val_dirs': '/m/dev', 'out': '/r1', 'seed': 0}
    log = [dict(step=s, loss=1 / s, batch=40, seq=600, lr=1e-4, hours=s / 5000) for s in range(100, 100001, 100)]
    wj(r1 / 'train.log', log)
    (r1 / 'args.json').write_text(json.dumps({k: v for k, v in a1.items() if k not in xc.OFF}))
    for i, a in enumerate(ARMS):
        d = xr / 'runs' / a
        wj(d / 'train.log', [dict(r, loss=r['loss'] + i, batch=40 + (a == 'small' and r['step'] > 60000),
                                  hours=r['hours'] - 12 * (a == 'small' and r['step'] > 60000)) for r in log])
        (d / 'args.json').write_text(json.dumps({**a1, **x6.changes(a, a1, '/x'), 'out': f'/x/{a}'}))
        (xr / f'{a}.done').write_text('job 1 snapshot sha256 0\n')
    (xr / 'snapshots.sha256').write_text('x\n')
    relist(xr)
    (xr / 'done').write_text(f'job 1 2026-12-21 03:00:00 selection sha256 {ax1.RECORD_SHA256}\n')
    if not rows_of:
        wj(tmp / 'controls.jsonl', [dict(pair_id=p['pair_id'], system=s, sim_wavlm=value(s, p['pair_id'], 'n'))
                                    for p in dev for s in ('target_copy@src', 'source_copy@src')])
    return xr, dev


def relist(xr):
    (xr / 'xmvc6.sha256').write_text(''.join(f'{sha(xr / f)}  {f}\n' for f in LISTED))


def args(tmp, xr, out='out.md', controls=None):
    return ['--xr', str(xr), '--r1', str(tmp / 'r1'), '--controls', str(controls or tmp / 'controls.jsonl'), '--pairs',
            str(tmp / 'dev.jsonl'), '--out', str(tmp / out)]


@pytest.fixture(scope='module')
def analysed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('x6')
    xr, dev = results(tmp)
    assert ax.main(args(tmp, xr)) == 0
    return tmp, xr, dev, json.loads((tmp / 'out.json').read_text()), (tmp / 'out.md').read_text()


def expect(n, dev, q):
    """The level of run n, computed here: the mean over the pairs of the quantity, or the capped corpus WER."""
    if q == 'wer':
        e = [(1 + int(value(n, p['pair_id'], 'S') * 4), 10 + len(p['pair_id']) % 7) for p in dev if p['wer_primary']]
        return 100 * sum(min(a, b) for a, b in e) / sum(b for _, b in e)
    g = [p['pair_id'] for p in dev if not q.endswith(('_same', '_cross')) or
         (p['genders'] in ('F2F', 'M2M')) == q.endswith('_same') and (p['P'] or not q.startswith('nl'))]
    if q.startswith('nl'):
        return np.mean([value(n, k, 'src') - value('target_copy@src', k, 'n') for k in g])
    f = {'sim': ('sim', 1, 0), 'utmos': ('utmos', 1, 3), 'ecapa_sim': ('e', 1, 0), 'dnsmos_ovrl': ('o', 1, 2),
         'dnsmos_p808': ('p', 1, 3), 'hnr': ('h', 10, 0), 'level_db': ('r', -10, 0), 'src_same': ('src', 1, 0),
         'src_cross': ('src', 1, 0), 'ecapa_src_same': ('es', 1, 0), 'ecapa_src_cross': ('es', 1, 0)}[q]
    return np.mean([value(n, k, f[0]) * f[1] + f[2] for k in g])


def test_levels_and_differences_recomputed(analysed):
    _, _, dev, R, _ = analysed
    for n in x6.RUNS:
        for q in ax.Q:
            assert R['levels'][n][q]['est'] == pytest.approx(expect(n, dev, q), abs=1e-9), (n, q)
    assert set(R['differences']) == set(ax.DIFFS) and len(ax.DIFFS) == 21
    for i, (a, b) in ax.DIFFS.items():
        for q in ax.Q:
            d = R['differences'][i][q]
            assert d['est'] == pytest.approx(expect(a, dev, q) - expect(b, dev, q), abs=1e-9), (i, q)
            assert d['lo'] <= d['est'] <= d['hi']
    same = sum(p['genders'] in ('F2F', 'M2M') for p in dev)
    nl = [sum(bool(p['P']) and (p['genders'] in ('F2F', 'M2M')) == g for p in dev) for g in (True, False)]
    assert R['pairs'] == dict({q: 107 for q in ax.Q}, wer=sum(p['wer_primary'] for p in dev), src_same=same,
                              src_cross=107 - same, ecapa_src_same=same, ecapa_src_cross=107 - same, nl_same=nl[0], nl_cross=nl[1])


def test_each_difference_is_what_its_name_says():
    want = {**{f'{n}.{s}': (f'{n}_{s}', f'full_{s}') for n in (*ARMS, 'seed1', 'pilot') for s in ('v1', 'ng')},
            **{f'pilot_small.{s}': (f'pilot_{s}', f'small_{s}') for s in ('v1', 'ng')},
            **{f'guid.{n}': (f'{n}_v1', f'{n}_ng') for n in ('full', *ARMS, 'seed1', 'pilot')},
            **{f'temp.{n}': (f'{n}_v1', f'{n}_v1_t1') for n in ('full', 'small', 'pilot')}}
    assert ax.DIFFS == want and {x for d in want.values() for x in d} == set(x6.RUNS)
    assert {i: g[:2] for i, g in ax.GAPS.items()} == {
        **{f'guid.{n}': (f'guid.{n}', 'guid.full') for n in (*ARMS, 'seed1', 'pilot')},
        'temp.size': ('temp.small', 'temp.full'), 'temp.recipe': ('temp.pilot', 'temp.small')}


def test_gaps_are_differences_of_differences_with_a_paired_interval(analysed):
    _, _, dev, R, _ = analysed
    spk = {p['pair_id']: (p['source_speaker'], p['target_speaker']) for p in dev}
    for i, (f, s, _) in ax.GAPS.items():
        for q in ax.GAP_Q:
            assert R['gaps'][i][q]['est'] == pytest.approx(R['differences'][f][q]['est'] - R['differences'][s][q]['est'], abs=1e-9)
    f, s, _ = ax.GAPS['temp.size']
    v = {p: {'v': sum(sg * value(n, p, 'utmos') for sg, n in zip((1, -1, -1, 1), (*ax.DIFFS[f], *ax.DIFFS[s])))} for p in spk}
    d, g = stats.level(v, list(spk), spk, 'v', mode=stats.LINKED), R['gaps']['temp.size']['utmos']
    assert (g['lo'], g['hi']) == (pytest.approx(d['lo'], abs=1e-9), pytest.approx(d['hi'], abs=1e-9))


def test_training_and_text(analysed):
    tmp, xr, _, R, md = analysed
    A = R['arms']
    assert A['nospk']['changed'] == {'spk': 0} and A['small']['changed'] == {'d': 512, 'layers': 8, 'heads': 8}
    assert A['clean']['changed'] == {'content': 'cb0', 'train_dirs': '/x/a,/x/b', 'val_dirs': '/x/dev'}
    assert [(A[a]['steps'], A[a]['logged'], A[a]['resumed'], A[a]['same_batches']) for a in ARMS] \
        == [(100000, 1000, 0, 1000), (100000, 1000, 0, 1000), (100000, 1000, 1, 600)]
    assert A['nospk']['loss'] == pytest.approx(1 + 1e-5) and A['nospk']['loss_full'] == pytest.approx(1e-5)
    assert all(f'| {n} |' in md for n in x6.RUNS) and all(f'`{i}`' in md for i in (*ax.DIFFS, *ax.GAPS))
    assert 'exploratory' in md and 'one training run per network' in md and not re.search(r'p = |Holm|reject|significan', md)
    ng, v1 = (f'{c["est"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}]'
              for c in (R['differences'][f'clean.{s}']['src_cross'] for s in ('ng', 'v1')))
    assert 'predicted that the cross-gender SIM_src of `clean` is 0.02 to 0.05 higher' in md
    assert f"Measured: {ng} without guidance, {v1} with mvc_v1's settings." in md and ng != v1
    assert all(R['inputs'][str((xr / f).resolve())] == sha(xr / f) for f in ('xmvc6.sha256', 'done', 'metrics/dev_30.jsonl',
                                                                            'runs/small/train.log', 'dnsmos/dev_30_full_v1.jsonl'))


def test_the_plan_made_this_prediction():
    text = re.sub(r'\s+', ' ', (MVC_DIR / 'PLAN.md').read_text())
    assert 'A1, clean-CB0 content: the leakage headline (prediction: cross-gender SIM_src +0.02 to +0.05); - A2, no CAM++ (prompt ' \
           'only)' in text and 'Each is 100k steps, compared with R1\'s 100k EMA checkpoint.' in text
    assert (ax.PREDICTED['lo'], ax.PREDICTED['hi'], ax.PREDICTED['id'], ax.PREDICTED['quantity']) == (0.02, 0.05, 'clean', 'src_cross')


def test_analysis_refusals(tmp_path, analysed):
    tmp, *_ = analysed
    with pytest.raises(SystemExit, match='out.md exists'):
        ax.main(args(tmp, tmp / 'xr'))
    xr, _ = results(tmp_path)
    f = xr / 'ecapa' / 'dev_30_src.jsonl'
    good = f.read_text()
    run = lambda: ax.main(args(tmp_path, xr))  # noqa: E731
    f.write_text(good + '\n')                                                       # not the file the job listed
    with pytest.raises(SystemExit, match='dev_30_src.jsonl has sha256'):
        run()
    rows = [json.loads(x) for x in good.splitlines()]
    for bad, msg in ((rows[1:], 'has 106 pairs'), ([dict(rows[0], error='x'), *rows[1:]], 'or an error'), ([*rows, rows[0]], 'double'),
                     *(([dict(rows[0], system=s), *rows[1:]], 'unknown') for s in ('full_v1', 'mvc_v1@src', 'full_v1@tgt'))):
        wj(f, bad)
        relist(xr)
        with pytest.raises(SystemExit, match=msg):
            run()
    f.write_text(good)
    relist(xr)
    wj(tmp_path / 'dev.jsonl', rj(tmp_path / 'dev.jsonl')[::-1])
    with pytest.raises(SystemExit, match='the pairs of X-mvc-6 are not those of'):
        run()
    (xr / 'done').write_text('job 1 selection sha256 0\n')
    with pytest.raises(SystemExit, match='was not written under the selection record'):
        run()
    assert not (tmp_path / 'out.md').exists() and not (tmp_path / 'out.json').exists()


SNG = {'full_v1': 'r2_full_cfg0_w1', 'full_ng': 'r2_full_cfg0_w0'}
REAL = [*(RES / 'dev_eval' / 'r2_3' / r / 'metrics/dev_30.jsonl' for r in SNG.values()), RES / 'r2/controls_metrics_src.jsonl',
        REPO / 'paper/mimi_vc/manuscript/03_results/dev_paired.json']


@pytest.mark.skipif(not all(p.exists() for p in REAL), reason='the October rows are not on this machine')
def test_october_rows_give_the_published_effect_of_sng(tmp_path, monkeypatch):
    """full_v1 and full_ng take the rows of R2.3's two runs with and without SNG, every other run those of the second."""
    def rows_of(n):
        run = SNG.get(n, SNG['full_ng'])
        m = [{r['pair_id']: r for r in rj(RES / 'dev_eval/r2_3' / run / 'metrics' / f'dev_30{k}.jsonl')} for k in ('', '_src')]
        return (*m, {r['pair_id']: r for r in rj(RES / 'dev_dnsmos' / 'dnsmos' / f'dev_30_r2_3__{run}.jsonl')})
    monkeypatch.setattr(ax, 'DIFFS', {'guid.full': ax.DIFFS['guid.full'], 'nospk.ng': ax.DIFFS['nospk.ng'],
                                      'clean.ng': ax.DIFFS['clean.ng'], 'clean.v1': ax.DIFFS['clean.v1']})
    monkeypatch.setattr(ax, 'GAPS', {})
    xr, dev = results(tmp_path, rows_of)
    assert len(dev) == 1000 and ax.main(args(tmp_path, xr, controls=REAL[2])) == 0
    R = json.loads((tmp_path / 'out.json').read_text())
    P = next(c for c in json.loads(REAL[3].read_text())['comparisons']
             if (c['id'], c['a'], c['b']) == ('sng_cfg0', 'r2_3/r2_full_cfg0_w1', 'r2_3/r2_full_cfg0_w0') and
             c['quantities']['utmos']['n'] == 1000)['quantities']
    D = R['differences']['guid.full']
    for q in ('wer', 'sim', 'utmos', 'dnsmos_ovrl', 'dnsmos_p808', 'nl_same', 'nl_cross'):
        for k in ('est', 'lo', 'hi', 'n'):
            assert D[q][k] == pytest.approx(P[q][k], abs=1e-12), (q, k)
    assert round(D['utmos']['est'], 3) == 0.096 and R['pairs']['src_same'] == R['pairs']['src_cross'] == 500
    assert all(R['differences']['nospk.ng'][q]['est'] == 0 for q in ('wer', 'sim', 'utmos', 'nl_cross', 'src_cross'))


# ── dnsmos_xmvc6.py ──────────────────────────────────────────

def test_dnsmos(tmp_path, monkeypatch):
    xr, dev = results(tmp_path)
    calls = []
    monkeypatch.setattr(dt, 'run_batch', lambda s, n, rows, a: calls.append((s, n, rows, a.mr)) or f'{s} {n}')
    monkeypatch.setattr(dt, 'MODEL_SHA256', {})
    argv = ['--xr', str(xr), '--models', str(tmp_path)]
    with pytest.raises(SystemExit, match='107 rows of full_v1, not one on each of 1000 pairs'):
        dx.main(argv)
    monkeypatch.setattr(x6, 'N_PAIRS', 107)
    assert dx.main(argv) == 0
    assert [(s, n, len(r), m) for s, n, r, m in calls] == [('dev', n, 107, str(xr)) for n in x6.RUNS]
    for _, n, rows, _ in calls:
        assert {r['pair_id'] for r in rows} == {p['pair_id'] for p in dev}
        assert all(set(r) == {'pair_id', 'system', 'wav'} and r['system'] == n and f'/xmvc6/conv/dev/30/{n}/' in r['wav'] for r in rows)
    f = xr / 'metrics' / 'dev_30.jsonl'
    rows = rj(f)
    f.write_text(f.read_text() + '\n')
    with pytest.raises(SystemExit, match='copy it again'):
        dx.main(argv)
    for bad, msg in ((rows[1:], '106 rows of'), ([dict(rows[0], error='x'), *rows[1:]], 'with an error'),
                     ([rows[1], *rows[1:]], '107 rows of full_v1, not one on each of 107 pairs')):
        wj(f, bad)
        relist(xr)
        with pytest.raises(SystemExit, match=msg):
            dx.main(argv)
    (xr / 'done').unlink()
    with pytest.raises(SystemExit, match='X-mvc-6 is not done'):
        dx.main(argv)
    assert len(calls) == 15
