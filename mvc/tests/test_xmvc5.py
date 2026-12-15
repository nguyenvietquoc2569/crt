"""Tests of X-mvc-5 (DEVIATIONS_mvc_v1.md, "X-mvc-5"), the Dev-only experiment on start noise and relax:
  - mvc/jobs/xmvc5_run.py: the table of runs, the two adapters on a fake base class and, with a tiny real network, through
    run_mvc.py, the latent statistics on samples with known expectation and variance, setup, the audio comparison and the
    manifest check;
  - job_xmvc5.slurm end to end on test_t1_jobs.World's synthetic ceai tree: the checks, lab_rows.py and xmvc5_run.py run
    for real, the network and the scorers are fakes. It writes only under $X, converts nothing when the audio of R2.1
    does not come out again, scores nothing after a failed step, and goes on after a stop;
  - submit_xmvc5.sh with a fake queue; dnsmos_xmvc5.py on a fake copy from ceai;
  - analyze_xmvc5.py on synthetic rows, recomputed here without its functions, and, where the October rows are on this
    Mac, on those: the temperature effect of the pilot network must be the one in dev_paired.json."""
import array
import hashlib
import json
import os
import re
import subprocess
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MVC_DIR = HERE.parent
REPO = MVC_DIR.parent
for p in (HERE, MVC_DIR / 'analysis', MVC_DIR / 'jobs'):
    sys.path.insert(0, str(p))
import analyze_xmvc1 as ax1  # noqa: E402
import analyze_xmvc5 as ax  # noqa: E402
import dnsmos_t1 as dt  # noqa: E402
import dnsmos_xmvc5 as dx  # noqa: E402
import stats  # noqa: E402
import test_dnsmos_t1 as tdt  # noqa: E402
import test_t1_jobs as t1t  # noqa: E402
import xmvc5_run as x5  # noqa: E402

SENTINEL, sha, wj, rj = t1t.SENTINEL, t1t.sha, t1t.wj, t1t.rj
V1 = json.loads((MVC_DIR / 'MVC_SELECTION_RECORD_v1_cfg' / 'mvc_v1.json').read_text())
JOB = 'job_xmvc5.slurm'
DECISION = '\n## X-mvc-5 (16 Dec 2026, exploratory, Dev only)\n\n- Decided.\n'
RES = REPO / 'paper' / 'mimi_vc' / 'results'


def problems(fn, *args, **kw):
    P = x5.tc.Problems()
    fn(*args, P, **kw)
    return P


# ── the table of runs ────────────────────────────────────────

def test_runs_change_only_what_their_name_says():
    assert len(x5.RUNS) == 33 and len(x5.SCORED) == len(set(x5.SCORED)) == 40
    assert x5.run_cfg(V1, 'm200_v1_t0') == V1
    base = {'p60': ('p6_V', 'ema_last.pt'), **{f'm{k}': ('r1', f'ema_{k:04d}000.pt') for k in (20, 60, 100, 150, 200)}}
    more = {'t0': {}, 't1': {'temp': 1.0}, 't0_norelax': {'relax': 0.0}, 't02': {'temp': 0.2}, 't04': {'temp': 0.4},
            't06': {'temp': 0.6}, 't08': {'temp': 0.8}, 'n1': {'steps': 1}, 'n2': {'steps': 2}, 'n4': {'steps': 4},
            'n8': {'steps': 8}, 'n32': {'steps': 32}, 'nospk': {}, 'mean2': {'temp': 1.0}, 'mean4': {'temp': 1.0},
            'mean8': {'temp': 1.0}}
    for n in x5.SCORED:
        net, settings, variant = n.split('_', 2)
        want = dict(V1, run_dir=f'{x5.RUNS_DIR}/{base[net][0]}', ckpt=base[net][1],
                    **({'cfg': 0.7, 'neg_src': 0.0, 'relax': 0.0} if settings == 'pl' else {}))
        want.update(more[variant])
        assert x5.run_cfg(V1, n) == want, n
    with pytest.raises(ValueError, match='temp'):
        x5.run_cfg({k: v for k, v in V1.items() if k != 'temp'}, 'm200_v1_t1')


def test_earlier_runs_had_these_settings():
    """The cfgs of the five October runs, from the evals files of their jobs (the adapter's defaults fill the rest)."""
    sys.path.insert(0, str(MVC_DIR))
    import vc_adapter
    files = {'r2_1': 'r2_1_k200_evals.txt', 'e4': 'e4_evals.txt', 'e5': 'e5_evals.txt', 'p6sweep': 'p6_sweep_evals.txt',
             'p8': 'p8_evals.txt'}
    for n, old in x5.STORED.items():
        tag, name = old.split('/')
        items = (MVC_DIR / 'jobs' / files[tag]).read_text().strip().split(';')
        cfg = json.loads(dict(x.strip().split('=', 1) for x in items if x.strip())[name])
        want, got = dict(vc_adapter.DEFAULTS, **cfg), x5.run_cfg(V1, n)
        assert {k for k in got if got[k] != want[k]} <= {'stats_path'}, (n, old)


# ── the adapters ─────────────────────────────────────────────

class IO:
    """Encode gives a 4-dimensional latent of the signal; relax shrinks, so that its place in the order shows."""
    def encode(self, s):
        return np.repeat(np.asarray(s, np.float32)[:, None], 4, 1), None

    def relax(self, x, alpha, k):
        return np.asarray(x * (1 - alpha) ** k + 1, np.float32)


class Base:
    """vc_adapter.MimiVC's interface: the target depends on the cfg, the pair and, at temperature > 0, on the seed."""
    def __init__(self):
        self.cfg = {}

    def load(self, device, **cfg):
        self.cfg.update(cfg)
        self.mean, self.std, self.step, self.io = np.zeros(4), np.ones(4), 1, IO()

    def spk_vector(self, r, v1=True):
        return np.ones(3, np.float32)

    def convert_latent(self, s, ref):
        c, seed = self.cfg, int(np.random.randint(2 ** 31))
        z = np.random.default_rng(seed).standard_normal((len(s), 4))
        net = json.dumps([c[k] for k in ('run_dir', 'ckpt', 'cfg', 'neg_src', 'steps')]) + os.environ.get('SIM_OTHER', '')
        rest = np.random.default_rng(int(hashlib.sha256(net.encode()).hexdigest()[:8], 16))
        x = rest.standard_normal((len(s), 4)) + np.asarray(s)[:, None] + c['temp'] * z + 0.1 * self.spk_vector(ref)[0]
        x = np.asarray(x, np.float32)
        return self.io.relax(x, c['relax'], c['relax_k']) if c['relax'] > 0 else x

    def describe(self):
        return dict(settings=dict(self.cfg))


def loaded(cls, **cfg):
    ad = cls()
    ad.load('cpu', **dict(V1, **cfg))
    return ad


def test_no_spk_gives_zero_vectors_everywhere():
    ad = loaded(x5.no_spk(Base))
    v = ad.spk_vector(np.ones(5))
    assert v.dtype == np.float32 and v.shape == (3,) and not v.any()
    assert ad.describe()['settings'] == dict(V1, spk_vector='zero')
    np.random.seed(1)
    a = ad.convert_latent(np.ones(6), None)
    np.random.seed(1)
    b = loaded(Base, relax=0.15).convert_latent(np.ones(6), None)
    assert np.allclose(b - a, 0.1 * 0.85 ** 2, atol=1e-6)

    class NoModel(Base):
        def spk_vector(self, r, v1=True):
            return None
    assert loaded(x5.no_spk(NoModel)).spk_vector(np.ones(5)) is None


@pytest.mark.parametrize('relax', [0.0, 0.15])
def test_samples_average_before_relax_and_start_with_the_plain_run(relax):
    s, ref = np.arange(6, dtype=np.float32), np.ones(3, np.float32)
    ad = loaded(x5.samples(Base), temp=1.0, relax=relax)
    np.random.seed(7)
    plain = loaded(Base, temp=1.0, relax=relax).convert_latent(s, ref)
    np.random.seed(7)
    assert np.array_equal(ad.convert_latent(s, ref), plain) and ad.cfg['relax'] == relax
    np.random.seed(7)
    raw = loaded(Base, temp=1.0, relax=0.0)
    xs = np.stack([raw.convert_latent(s, ref) for _ in range(8)])
    state = np.random.get_state()[1].tolist()
    for k in (2, 4, 8):
        ad.k = k
        want = xs[:k].mean(0)
        assert np.allclose(ad.convert_latent(s, ref), IO().relax(want, relax, 2) if relax else want, atol=1e-6)
        assert ad.describe()['settings'] == dict(V1, temp=1.0, relax=relax, samples=8, average_of_first=k)
    assert np.random.get_state()[1].tolist() == state and len(ad.bank) == 1        # no new sample was drawn
    (x, src), = ad.bank.values()
    assert np.array_equal(x, xs) and np.array_equal(src, IO().encode(s)[0])
    ad.convert_latent(s, ref + 1)
    assert len(ad.bank) == 2                                                        # another reference, another pair


def test_samples_restore_relax_after_an_error():
    class Broken(Base):
        def convert_latent(self, s, ref):
            raise RuntimeError('boom')
    ad = loaded(x5.samples(Broken), relax=0.15)
    with pytest.raises(RuntimeError):
        ad.convert_latent(np.ones(3), np.ones(3))
    assert ad.cfg['relax'] == 0.15 and not ad.bank


def test_latent_stats_are_unbiased_when_the_two_temperatures_share_their_seeds():
    """Expected outputs 0.5 apart, standard deviations 1 and 0.3, half of the noise at temperature 0 the same as at
    temperature 1: a plain distance of the averages would be off by the shared part."""
    g = np.random.default_rng(3)
    mean, std = np.array([1.0, -2.0, 0.0, 3.0] * 16), np.array([2.0, 0.5, 1.0, 4.0] * 16)
    smooth = lambda z: float(len(z))  # noqa: E731
    for gap in (0.5, 0.0):
        d = []
        for _ in range(60):
            centre, e = g.standard_normal((50, 64)), g.standard_normal((8, 50, 64))
            own = g.standard_normal((8, 50, 64))
            x = centre + e
            y = centre + gap + 0.3 * (e + own) / np.sqrt(2)
            d.append(x5.latent_stats(x * std + mean, y * std + mean, centre * std + mean, mean, std, smooth))
        m = {k: np.mean([r[k] for r in d]) for k in d[0]}
        assert abs(m['var_t1'] - 1) < 0.01 and abs(m['var_t0'] - 0.09) < 0.002
        assert abs(m['dist2'] - gap ** 2) < 0.003, (gap, m['dist2'])
        assert abs(m['time_src'] - 0.98) < 0.02 and abs(m['time_t1'] - 1.96) < 0.03    # variance over 50 frames: x 49/50
        assert abs(m['time_mean'] - 0.98 * 1.125) < 0.02 and abs(m['time_t0'] - 0.98 * 1.09) < 0.02
        assert m['frames'] == m['smooth_src'] == m['smooth_mean'] == 50
    with pytest.raises(ValueError):
        x5.latent_stats(np.zeros((3, 5, 4)), np.zeros((3, 5, 4)), np.zeros((5, 4)), 0, 1, smooth)


# ── the adapters through the real harness ────────────────────

class Mimi:
    """Stands in for mimi_io.MimiIO: latents and codes that depend on the audio only, and a decoder that shows a change of
    the latent in the audio."""
    def __init__(self, device, decoder_ckpt=None):
        pass

    def encode(self, w):
        g = np.random.default_rng(int(np.abs(np.asarray(w, np.float64)).sum() * 1e4))
        T = -(-len(w) // 1920)
        return g.standard_normal((T, 512)).astype(np.float32), g.integers(0, 2048, (T, 32))

    def relax(self, x, alpha, k):
        return np.asarray(x * (1 - alpha) ** k, np.float32)

    def decode_latent(self, x):
        return np.repeat(0.5 * np.tanh(np.asarray(x)[:, :8].mean(1)), 1920).astype(np.float32)


def test_adapters_through_the_real_harness(tmp_path, monkeypatch):
    """run_mvc.py, run_baselines.convert_pair, vc_adapter.MimiVC and a tiny network of R1's kind are the real ones; Mimi,
    CAM++ and Whisper are stand-ins. The average of one sample must be the plain run, bit for bit."""
    torch = pytest.importorskip('torch')
    for m, o in (('mimi_io', dict(MimiIO=Mimi)), ('spk_embed', dict(CamPlus=lambda device: lambda w, sr: np.full(
            192, 1 + float(np.abs(w).mean()), np.float32) * np.arange(192))),
                 ('whisper_feats', dict(WhisperFeat=lambda device: lambda w: np.ones((-(-len(w) // 1920), 768), np.float32)))):
        monkeypatch.setitem(sys.modules, m, types.SimpleNamespace(**o))
    sys.path.insert(0, str(MVC_DIR))
    import run_mvc
    import train
    import vc_adapter
    run, J = tmp_path / 'r1', str(REPO / 'benchmark')
    run.mkdir()
    a = train.parse(['--train_dirs', 'x', '--val_dirs', 'x', '--out', str(run), '--d', '32', '--layers', '1', '--heads',
                     '2', '--content_dim', '8', '--device', 'cpu', '--sampler', 'prompt', '--pos', 'segment_random',
                     '--spk', '192', '--whisper', '1'])
    torch.manual_seed(0)
    net = train.build(a)
    with torch.no_grad():                                   # the output layer is zero-initialised: give it weights
        for w in net.parameters():
            w.add_(0.05 * torch.randn_like(w))
    torch.save(dict(ema={k: v.float() for k, v in net.state_dict().items()}, step=200000, args=vars(a)), run / V1['ckpt'])
    np.savez(run / 'stats.npz', mean=np.full(512, 0.5, np.float32), std=np.full(512, 2.0, np.float32))

    class CPU(vc_adapter.MimiVC):
        def load(self, device, **cfg):
            assert device == 'cuda'
            super().load('cpu', **cfg)
    monkeypatch.setattr(vc_adapter, 'MimiVC', CPU)
    seen, real = [], train.convert_latents
    monkeypatch.setattr(train, 'convert_latents', lambda *a, **k: (seen.append(k), real(*a, **k))[1])
    g = np.random.default_rng(0)
    pairs = []
    for i in range(3):
        p = t1t.pair('dev', i, f's{i}', f't{i % 2}')
        for path, n in ((tmp_path / f'src{i}.wav', 30000 + 3000 * i), (tmp_path / f'ref{i % 2}.wav', 72000)):
            if not path.exists():
                wav(path, g.standard_normal(n) * 2000)
        p.update(source_path=str(tmp_path / f'src{i}.wav'))
        p['R']['30'].update(paths=[str(tmp_path / f'ref{i % 2}.wav')], keep_s=[3.0])
        pairs.append(p)
    wj(tmp_path / 'pairs.jsonl', pairs)
    (tmp_path / 'cfg').mkdir()
    for n in x5.SCORED:
        cfg = dict(x5.run_cfg(V1, n), run_dir=str(run), ckpt=V1['ckpt'], steps=2)
        (tmp_path / 'cfg' / f'{n}.json').write_text(json.dumps(cfg))
    P, C, S = str(tmp_path / 'pairs.jsonl'), str(tmp_path / 'conv'), str(tmp_path / 'stats')
    calls = {}
    for n in ('m200_v1_t0', 'm200_v1_t1'):
        assert run_mvc.main(['--journal', J, '--pairs', P, '--set', 'dev', '--budget', '30', '--name', n, '--cfg',
                             (tmp_path / 'cfg' / f'{n}.json').read_text(), '--out_dir', C, '--device', 'cuda']) == 0
        calls[n], seen[:] = list(seen), []
    common = ['--journal', J, '--pairs', P, '--cfg_dir', str(tmp_path / 'cfg'), '--out_dir', C]
    assert x5.main(['nospk', *common]) == 0
    calls['nospk'], seen[:] = list(seen), []
    assert x5.main(['samples', '--base', 'm200_v1', '--stats_dir', S, *common]) == 0
    calls['samples'] = list(seen)
    man = lambda n: x5.manifest(C, n)  # noqa: E731
    for new, ref in (('m200_v1_mean1', 'm200_v1_t1'), ('m200_v1_first_t0', 'm200_v1_t0'), ('m200_v1_mean8', 'm200_v1_t1'),
                     ('m200_v1_mean2', 'm200_v1_mean4'), ('m200_v1_nospk', 'm200_v1_t0')):
        assert problems(x5.same, man(new), man(ref), 3, None, str(tmp_path / 'same.jsonl')) == []
    assert [r['identical'] for r in rj(tmp_path / 'same.jsonl')] == [3, 3, 0, 0, 0]
    assert all(k['spk'].any() and k['neg_spk'].any() for n in ('m200_v1_t0', 'samples') for k in calls[n])
    assert len(calls['nospk']) == 3 and not any(k['spk'].any() or k['neg_spk'].any() for k in calls['nospk'])
    assert [k['seed'] for k in calls['nospk']] == [k['seed'] for k in calls['m200_v1_t0']]
    seeds = [[k['seed'] for k in calls['samples'] if k['temp'] == t] for t in (1.0, 0.0)]
    assert seeds[0] == seeds[1] and len(set(seeds[0])) == 24
    assert seeds[0][::8] == [k['seed'] for k in calls['m200_v1_t1']]
    z, s = np.load(Path(S) / 'm200_v1.npz'), json.loads((Path(S) / 'm200_v1.json').read_text())
    assert s['step'] == 200000 and [p['pair_id'] for p in s['pairs']] == [p['pair_id'] for p in pairs]
    for i, p in enumerate(pairs):
        n = len(x5.x2c.read_wav(p['source_path'])[1])
        for k in (2, 4, 8):
            want = Mimi('').decode_latent(Mimi('').relax(z[f't1_{i}'][:k].mean(0), V1['relax'], V1['relax_k']))[:n]
            got = np.array(x5.x2c.read_wav(rj(man(f'm200_v1_mean{k}'))[i]['wav'])[1]) / 32768
            assert len(got) == n and np.abs(got - want).max() < 1e-4
        assert z[f't0_{i}'].shape == z[f't1_{i}'].shape == (8, *z[f'src_{i}'].shape)
        assert s['pairs'][i]['var_t1'] > 10 * s['pairs'][i]['var_t0'] > 0           # the prompt's noise depends on the seed
    for n, want in (('m200_v1_mean4', dict(samples=8, average_of_first=4)), ('m200_v1_nospk', dict(spk_vector='zero'))):
        d = rj(Path(man(n)).with_name('runs.jsonl'))[0]['conv_cfg']['describe']['settings']
        assert {k: d[k] for k in want} == want


# ── setup, audio comparison, manifest check ──────────────────

def dev_pair(i):
    """Pair i of a synthetic Dev list: 20 speakers, both genders; every second pair has a parallel recording."""
    s, t = i % 20, (i % 20 + 1 + i // 20) % 20
    p = t1t.pair('dev', i, f's{s:02d}', f's{t:02d}', par=f'/d/par_{i:03d}.wav' if i % 2 else None)
    g = 'FM'[s % 2] + '2' + 'FM'[t % 2]
    return dict(p, genders=g, wer_primary=bool(i % 2))


def dev_lists(tmp):
    rows = [dev_pair(i) for i in range(107)]
    wj(tmp / 'dev.jsonl', rows)
    ids = [r['pair_id'] for k, r in enumerate(rows) if k % 15]                     # 107 rows, 8 of them left out
    ids = ids + [rows[0]['pair_id']]
    assert len(ids) == 100
    (tmp / 's100.txt').write_text('\n'.join(reversed(ids)) + '\n')                 # the order of dev.jsonl counts
    return rows, set(ids)


def test_setup(tmp_path):
    rows, ids = dev_lists(tmp_path)
    (tmp_path / 'v1.json').write_text(json.dumps(V1) + '\n')
    shas = {f'{x5.RUNS_DIR}/{r}/{c}': k or 'a' * 64 for r, c, k in x5.NETS.values()}
    args = [str(tmp_path / 'v1.json'), str(tmp_path / 'dev.jsonl'), str(tmp_path / 's100.txt'), str(tmp_path / 'x')]
    run = lambda sha=shas.__getitem__: problems(x5.setup, *args, sha=sha)  # noqa: E731
    assert run() == []
    assert [r for r in rj(tmp_path / 'x' / 'pairs_s100.jsonl')] == [r for r in rows if r['pair_id'] in ids]
    assert sorted(p.stem for p in (tmp_path / 'x' / 'cfg').iterdir()) == sorted(x5.SCORED)
    assert json.loads((tmp_path / 'x' / 'cfg' / 'p60_pl_t1.json').read_text()) == x5.run_cfg(V1, 'p60_pl_t1')
    assert (tmp_path / 'x' / 'snapshots.sha256').read_text().count('\n') == 6
    before = {p: p.read_bytes() for p in (tmp_path / 'x').rglob('*') if p.is_file()}
    assert run() == [] and before == {p: p.read_bytes() for p in (tmp_path / 'x').rglob('*') if p.is_file()}
    bad = run(lambda p: 'b' * 64)
    assert len(bad) == 6 and sum('as in October' in x for x in bad) == 5 and 'snapshots.sha256 exists and differs' in bad[-1]
    (tmp_path / 'v1.json').write_text(json.dumps(dict(V1, cfg=0.5)) + '\n')
    assert any('exists and differs' in x for x in run())
    (tmp_path / 's100.txt').write_text('\n'.join(sorted(ids)[:99]) + '\n')
    assert any('names 99 pairs' in x for x in run())


def wav(path, x):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(24000)
        f.writeframes(array.array('h', [int(v) for v in x]).tobytes())


def test_same(tmp_path, capsys):
    x = (np.random.default_rng(0).standard_normal(400) * 3000).astype(int)
    out = {'a': [x, x, x], 'b': [x, x + 1, x]}
    for d, xs in out.items():
        for i, v in enumerate(xs):
            wav(tmp_path / d / f'{i}.wav', v)
        wj(tmp_path / d / 'manifest.jsonl', [dict(pair_id=i, system=d, wav=str(tmp_path / d / f'{i}.wav')) for i in range(3)])
    a, b, log = (str(tmp_path / d) for d in ('a/manifest.jsonl', 'b/manifest.jsonl', 'same.jsonl'))
    assert problems(x5.same, a, b, 3, 40, log) == []
    assert problems(x5.same, a, b, 3, None, log) == []
    r = rj(log)
    assert len(r) == 2 and r[0] == r[1] == dict(new=a, ref=b, pairs=3, identical=2, min_snr_db=r[0]['min_snr_db'])
    assert 68 < r[0]['min_snr_db'] < 71                                            # one step of PCM_16 at an SD of 3000
    assert any('by more than 80 dB' in p for p in problems(x5.same, a, b, 3, 80, ''))
    assert any('not one on each of 4 pairs' in p for p in problems(x5.same, a, b, 4, 40, ''))
    wj(b, rj(b)[:2])
    assert any('cannot be compared' in p and 'no row' in p for p in problems(x5.same, a, b, 3, None, log))
    wav(tmp_path / 'b' / '0.wav', x[:-1])
    assert any('2 pairs cannot be compared' in p for p in problems(x5.same, a, b, 3, None, ''))


def test_conv(tmp_path):
    wj(tmp_path / 'pairs.jsonl', [{'pair_id': 'x'}, {'pair_id': 'y'}])
    (tmp_path / 'w.wav').write_bytes(b'RIFF')
    row = lambda n, p, **k: dict(pair_id=p, system=n, wav=str(tmp_path / 'w.wav'), conv_cfg_sha='c', **k)  # noqa: E731
    for n in x5.SCORED:
        wj(x5.manifest(str(tmp_path), n), [row(n, 'x'), row(n, 'y')])
    check = lambda: problems(x5.conv, str(tmp_path), str(tmp_path / 'pairs.jsonl'))  # noqa: E731
    assert check() == []
    f = x5.manifest(str(tmp_path), x5.SCORED[3])
    for rows in ([row(x5.SCORED[3], 'x')], [row(x5.SCORED[3], 'x'), row(x5.SCORED[3], 'y', error='boom')],
                 [row(x5.SCORED[3], 'x'), row('other', 'y')], [row(x5.SCORED[3], 'x'), dict(row(x5.SCORED[3], 'y'), wav='/no')],
                 [row(x5.SCORED[3], 'x'), dict(row(x5.SCORED[3], 'y'), conv_cfg_sha='d')]):
        wj(f, rows)
        assert len(check()) == 1
    Path(f).unlink()
    assert len(check()) == 1


# ── the job end to end ───────────────────────────────────────

SIM5 = '''import os, sys
sys.path[:0] = {path!r}
import types
import test_xmvc5 as t
import xmvc5_run as x5
sys.modules['model'] = types.SimpleNamespace(smoothness=lambda z: float(z.std()))
a = sys.argv[2:]
if os.path.basename(sys.argv[1]) == 'run_mvc.py':
    sys.exit(t.sim_run_mvc(a))
x5.RUNS_DIR, x5.adapter_base, x5.convert = {runs!r}, lambda journal: t.Base, t.harness
x5.NETS = {{n: (r, c, None if s is None else x5.tc.sha256_file(f'{runs}/{{r}}/{{c}}')) for n, (r, c, s) in x5.NETS.items()}}
sys.exit(x5.main(a))
'''


def harness(adapter, name, journal, pairs, out_dir, n=None):
    """run_mvc.run with run_baselines.convert_pair: seeds per pair, one WAV and one row per pair, complete rows kept."""
    d = Path(out_dir) / 'dev' / '30' / name
    d.mkdir(parents=True, exist_ok=True)
    have = {r['pair_id']: r for r in rj(d / 'manifest.jsonl')} if (d / 'manifest.jsonl').exists() else {}
    rows, stop = [], os.environ.get('SIM_STOP') == name
    for i, p in enumerate(rj(pairs)[:n]):
        r = have.get(p['pair_id'])
        if not r or 'error' in r:
            h = int(hashlib.sha256(p['pair_id'].encode()).hexdigest()[:8], 16)
            s = np.random.default_rng(h).standard_normal(50).astype(np.float32)
            ref = np.full(4, int(p['target_speaker'][1:]), np.float32)
            np.random.seed(h)
            r = dict(pair_id=p['pair_id'], set='dev', budget=30, system=name, wav=str(d / f'{p["pair_id"]}.wav'),
                     source_wav=p['source_path'], sim_ref_wavs=p['E']['paths'], ref_text='text', parallel_wav=p['P'],
                     source_speaker=p['source_speaker'], target_speaker=p['target_speaker'],
                     conv_cfg_sha=hashlib.sha256(json.dumps(adapter.describe(), sort_keys=True).encode()).hexdigest()[:16])
            if stop and i == 5:
                r.update(error='RuntimeError: boom', shortfall=False)
            else:
                wav(r['wav'], adapter.convert_latent(s, ref).mean(1) * 3000)
        rows.append(r)
    wj(d / 'manifest.jsonl', rows)
    return sum('error' in r for r in rows)


def sim_run_mvc(a):
    get = lambda k, d=None: a[a.index(k) + 1] if k in a else d  # noqa: E731
    ad = Base()
    ad.load('cuda', **json.loads(get('--cfg')))
    return 1 if harness(ad, get('--name'), '', get('--pairs'), get('--out_dir'), int(get('--max_pairs', 0)) or None) else 0


class World(t1t.World):
    """test_t1_jobs.World with Dev, the snapshots, the five October runs and the X-mvc-5 decision in the log."""

    def __init__(self, tmp, log=DECISION):
        super().__init__(tmp)
        for f in ('xmvc1_check.py', 'xmvc2_check.py', 'xmvc5_run.py'):
            (self.C / 'jobs' / f).symlink_to(t1t.JOBS / f)
        self.X, self.runs = self.M / 'xmvc5', self.M / 'runs'
        rows, ids = dev_lists(tmp)
        (self.J / 'pairs' / 'dev.jsonl').write_text((tmp / 'dev.jsonl').read_text())
        (self.C / 'pairs').mkdir()
        (self.C / 'pairs' / 'dev_s100.txt').write_text((tmp / 's100.txt').read_text())
        for r, c, _ in x5.NETS.values():
            (self.runs / r).mkdir(exist_ok=True)
            if not (self.runs / r / c).exists():
                (self.runs / r / c).write_bytes(f'{r} {c}'.encode())
        env = (tmp / 'env.sh').read_text()
        route = '*/t1_check.py|*/lab_rows.py)'
        assert env.count(route) == 1
        (tmp / 'sim5.py').write_text(SIM5.format(path=[str(HERE), str(MVC_DIR / 'jobs')], runs=str(self.runs)))
        (tmp / 'env.sh').write_text(env.replace(route, f'*/run_mvc.py|*/xmvc5_run.py) {sys.executable} {tmp}/sim5.py '
                                                       f'"${{a[@]}}" ;;\n    */t1_check.py|*/xmvc1_check.py|*/lab_rows.py)'))
        with open(self.C / 'DEVIATIONS_mvc_v1.md', 'a') as f:
            f.write(log)
        v1 = self.cfgs['mvc_v1']
        s100 = [r for r in rows if r['pair_id'] in ids]
        wj(tmp / 'p.jsonl', s100)
        for n, old in x5.STORED.items():
            ad, name = Base(), old.split('/')[1]
            net, settings, more = x5.RUNS[n]
            ad.load('cuda', **dict(v1, **x5.SETTINGS[settings], **more, run_dir=f'{self.runs}/{x5.NETS[net][0]}',
                                   ckpt=x5.NETS[net][1]))
            harness(ad, name, '', tmp / 'p.jsonl', self.M / 'eval' / old / 'conv')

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


LISTED = [*(f'cfg/{n}.json' for n in x5.SCORED), 'snapshots.sha256', 'pairs_s100.jsonl', 'same.jsonl',
          *(f'samples/{m}.{x}' for m in x5.MEANS for x in ('json', 'same.jsonl', 'done')),
          *(f'{d}/dev_30{k}.jsonl' for d in ('rows', 'metrics', 'ecapa') for k in ('', '_src')), 'guard/dev_30.jsonl']


def test_job_end_to_end(tmp_path):
    w = World(tmp_path)
    before = w.tree()
    rc, out = w.runx()
    assert rc == 0, out[-3000:]
    assert SENTINEL not in out and 'failed steps: none' in out                      # counts only
    calls = w.calls()
    conv = [c for c in calls if '/run_mvc.py ' in c]
    assert [re.search(r'--name (\S+)', c)[1] for c in conv] == ['m200_v1_t0', *x5.RUNS]
    assert conv[0].endswith(f'--out_dir {w.X}/repro/job{w.n_job}_r0 --device cuda --max_pairs 16')
    assert all(c.endswith(f'--out_dir {w.X}/conv --device cuda') and f'--pairs {w.X}/pairs_s100.jsonl --set dev --budget 30 '
               in c for c in conv[1:])
    tools = [os.path.basename(c.split()[0]) + (' ' + c.split()[1] if re.search('check.py|xmvc5_run.py', c.split()[0]) else '')
             for c in calls if c.split()[0] != '-c']
    at = tools.index
    assert at('t1_check.py selection') < at('xmvc5_run.py setup') < at('run_mvc.py') < at('xmvc5_run.py same') \
        < at('xmvc5_run.py plain') < at('xmvc5_run.py nospk') < at('xmvc5_run.py samples') < at('xmvc5_run.py conv') \
        < at('t1_check.py drift_ecapa') < at('t1_check.py drift_m') < at('lab_rows.py') < at('t1_check.py metrics') \
        < at('t1_check.py ecapa') < at('acoustic_guard.py') < at('t1_check.py guard') < at('xmvc1_check.py files')
    J, WLM = w.J, f'{w.J}/models/wavlm-base-plus-sv'
    met = [c for c in calls if '/metrics.py ' in c][1:]                             # the first is the drift check
    assert met == [f'{J}/metrics.py --in_jsonl {w.X}/rows/dev_30.jsonl --out_jsonl {w.X}/metrics/dev_30.jsonl --metrics '
                   f'wer,sim,utmos --whisper_models large-v3 --wavlm_model {WLM} --device cuda',
                   f'{J}/metrics.py --in_jsonl {w.X}/rows/dev_30_src.jsonl --out_jsonl {w.X}/metrics/dev_30_src.jsonl '
                   f'--metrics sim --wavlm_model {WLM} --device cuda']
    assert [c for c in calls if '/lab_rows.py ' in c][0].startswith(f'{J}/lab_rows.py --pairs {J}/pairs/dev.jsonl --manifest ')
    ids = [r['pair_id'] for r in rj(w.X / 'pairs_s100.jsonl')]
    for f in ('rows/dev_30', 'metrics/dev_30', 'ecapa/dev_30', 'guard/dev_30'):
        rows = rj(w.X / f'{f}.jsonl')
        assert len(rows) == 4000 and {(r['pair_id'], r['system']) for r in rows} == {(p, n) for p in ids for n in x5.SCORED}
    assert all(r['sim_src_wavs'] for r in rj(w.X / 'rows/dev_30.jsonl'))
    assert [(r['new'].split('/')[-2], r['ref'].split('/')[-2], r['identical'], r['pairs']) for r in rj(w.X / 'same.jsonl')] \
        == [(n, old.split('/')[1], 100, 100) for n, old in x5.STORED.items()]
    for m in x5.MEANS:
        assert [(r['new'].split('/')[-2], r['ref'].split('/')[-2], r['identical']) for r in rj(w.X / f'samples/{m}.same.jsonl')] \
            == [(f'{m}_mean1', f'{m}_t1', 100), (f'{m}_first_t0', f'{m}_t0', 100)]
        s = json.loads((w.X / 'samples' / f'{m}.json').read_text())
        assert [p['pair_id'] for p in s['pairs']] == ids and s['samples'] == 8
        assert all(p['var_t0'] == 0 and 0.5 < p['var_t1'] < 1.5 and abs(p['dist2']) < 0.2 for p in s['pairs'])
        z = np.load(w.X / 'samples' / f'job{w.n_job}_r0' / 'stats' / f'{m}.npz')
        assert len(z.files) == 300 and z['t1_0'].shape == (8, 50, 4) and z['src_99'].shape == (50, 4)
    assert (w.X / 'xmvc5.sha256').read_text() == ''.join(f'{sha(w.X / f)}  {f}\n' for f in LISTED)
    assert re.fullmatch(rf'job {w.n_job} \S+ \S+ selection sha256 {sha(w.record)}\n', (w.X / 'done').read_text())
    assert w.tree() == before and not list(w.X.rglob('*.summary.json'))             # nothing written outside $X
    rc, out = w.runx()
    assert rc == 1 and 'X-mvc-5 is done; nothing run' in out and not w.calls('run_mvc.py')


def test_job_goes_on_after_a_stop_and_scores_nothing_before(tmp_path):
    w = World(tmp_path)
    rc, out = w.runx(SIM_STOP='m60_v1_t1')
    assert rc == 1 and 'failed steps: conv_m60_v1_t1: nothing scored' in out and not (w.X / 'rows').exists()
    assert not [c for c in w.calls() if '/lab_rows.py' in c or '/metrics.py' in c] and not (w.X / 'done').exists()
    assert all((w.X / 'samples' / f'{m}.done').exists() for m in x5.MEANS)
    first = w.n_job
    (w.X / 'guard' / 'dev_30.jsonl').mkdir(parents=True)                            # the second job stops while it scores
    rc, out = w.runx()
    assert rc == 1 and 'failed steps: guard guard_check:' in out and not (w.X / 'done').exists()
    assert not (w.X / 'xmvc5.sha256').exists()
    (w.X / 'guard' / 'dev_30.jsonl').rmdir()
    rc, out = w.runx()
    assert rc == 0, out[-3000:]
    assert not [c for c in w.calls() if 'xmvc5_run.py samples' in c]                # the finished samples are kept
    assert all(f'job{first}_r0' in (w.X / 'samples' / f'{m}.done').read_text() for m in x5.MEANS)
    assert [(r['new'].split('/')[-2], r['identical']) for r in rj(w.X / 'same.jsonl')] == [(n, 100) for n in x5.STORED]


def test_job_refusals(tmp_path):
    w = World(tmp_path, log='\nX-mvc-5 is mentioned, not decided\n')
    rc, out = w.runx()
    assert rc == 1 and 'has no section X-mvc-5: log the decision first' in out and not w.calls() and not w.X.exists()
    w = World(tmp_path / 'b') if (tmp_path / 'b').mkdir() is None else None
    rc, out = w.runx(SIM_OTHER='another library version')
    assert rc == 1 and 'does not give the Dev audio of R2.1 any more: nothing converted' in out and not (w.X / 'conv').exists()
    (w.runs / 'r1' / 'ema_0100000.pt').write_bytes(b'other weights')
    rc, out = w.runx()
    assert rc == 1 and 'snapshots.sha256 exists and differs' in out and not (w.X / 'conv').exists()
    (w.C / 'run_mvc.py').write_text('# changed\n')
    rc, out = w.runx()
    assert rc == 1 and 'mvc/*.py differ from the code of the record' in out and 'nothing run' in out


def test_job_follows_the_ceai_rules():
    text = (t1t.JOBS / JOB).read_text()
    for x in ('--job-name=mvc_xmvc5', '--account=uit', '--partition=normal', '--gres=gpu:2g.35gb:1', '--nodes=1'):
        assert text.count(f'#SBATCH {x}\n') == 1
    h = int(re.search(r'#SBATCH --time=(\d\d):00:00\n', text)[1])
    assert h <= 72
    assert 'vctk2k.jsonl' not in text and 'ltc2k.jsonl' not in text                 # no pair list of a test set


# ── submit_xmvc5.sh ──────────────────────────────────────────

class Queue(t1t.Queue):
    def __init__(self, tmp, log=DECISION, busy=0):
        super().__init__(tmp)
        self.X = self.R / 'data_storage' / 'mvc' / 'xmvc5'
        (self.R / 'mvc' / 'DEVIATIONS_mvc_v1.md').write_text('# log\n' + log)
        n = tmp / 'polls'
        (self.R / 'bin' / 'pgrep').write_text(f'#!/bin/bash\necho "$@" >> {n}\n[ $(wc -l < {n}) -le {busy} ]\n')
        (self.R / 'bin' / 'pgrep').chmod(0o755)
        self.polls = n

    def run(self, **env):
        script = self.tmp / 'submit_xmvc5.sh'
        script.write_text((t1t.JOBS / 'submit_xmvc5.sh').read_text().replace('/datastore/ceai/crt/mimi_vc', str(self.R)))
        e = dict({k: v for k, v in os.environ.items() if k != 'NOWAIT'}, PAUSE='0', **env,
                 PATH=f'{self.R}/bin:{os.environ["PATH"]}')
        p = subprocess.run(['bash', str(script)], capture_output=True, text=True, env=e)
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        self.log.unlink(missing_ok=True)
        return p.returncode, p.stdout + p.stderr, lines


def test_submit(tmp_path):
    want = ['slot_wait', 'submit job_xmvc5.slurm  in journal']                    # no option between the two
    q = Queue(tmp_path / 'a' if (tmp_path / 'a').mkdir() is None else None, busy=3)
    rc, out, log = q.run()
    assert rc == 0 and log == want, (out, log)
    assert out.count('waiting for submit_xmvc4.sh') == 1 and len(q.polls.read_text().splitlines()) == 4
    assert 'jobs/submit_xmvc4\\.sh' in q.polls.read_text()
    q = Queue(tmp_path / 'b' if (tmp_path / 'b').mkdir() is None else None, busy=9)
    rc, out, log = q.run(NOWAIT='1')
    assert rc == 0 and log == want and not q.polls.exists()
    q.X.mkdir(parents=True)
    (q.X / 'done').write_text('job 1\n')
    rc, out, log = q.run()
    assert rc == 1 and 'X-mvc-5 is done; nothing submitted' in out and log == []
    q = Queue(tmp_path / 'c' if (tmp_path / 'c').mkdir() is None else None, log='X-mvc-5\n')
    rc, out, log = q.run()
    assert rc == 1 and 'log the decision first; nothing submitted' in out and log == []


# ── synthetic results on the Mac ─────────────────────────────

def value(n, p, kind):
    """A score of run n on pair p: a level per run, the pair's own part and noise."""
    g = np.random.default_rng(int(hashlib.sha256(f'{n}|{p}|{kind}'.encode()).hexdigest()[:8], 16))
    h = np.random.default_rng(int(hashlib.sha256(f'{p}|{kind}'.encode()).hexdigest()[:8], 16))
    lv = np.random.default_rng(int(hashlib.sha256(f'{n}|{kind}'.encode()).hexdigest()[:8], 16))
    return float(lv.uniform(0.2, 0.8) + 0.1 * h.standard_normal() + 0.05 * g.standard_normal())


def results(tmp, rows_of=None):
    """The X-mvc-5 tree on the Mac for the 100 synthetic pairs, with the job's list, and the files it is compared with.
    rows_of(run): real metric rows (target, source) and DNSMOS rows for this run, or None."""
    dev, ids = dev_lists(tmp)
    if rows_of:
        dev = rj(RES / 'r1_meta' / 'pairs' / 'dev.jsonl')
        ids = {x.strip() for x in open(MVC_DIR / 'pairs' / 'dev_s100.txt') if x.strip()}
        wj(tmp / 'dev.jsonl', dev)
    s100 = [p for p in dev if p['pair_id'] in ids]
    xr = tmp / 'xr'
    wj(xr / 'pairs_s100.jsonl', s100)
    T, S, E, G = [], [], [], []
    for n in x5.SCORED:
        (xr / 'cfg').mkdir(exist_ok=True)
        (xr / 'cfg' / f'{n}.json').write_text(json.dumps(x5.run_cfg(V1, n)) + '\n')
        real = rows_of(n) if rows_of else None
        dn = []
        for p in s100:
            k = p['pair_id']
            wer = {'S': int(value(n, k, 'S') * 4), 'D': 1, 'I': 0, 'N': 10 + len(k) % 7, 'hyp': 'h'}
            wav_ = f'/datastore/ceai/crt/mimi_vc/data_storage/mvc/xmvc5/conv/dev/30/{n}/{k}.wav'
            T.append(dict(real[0][k], system=n) if real else
                     dict(pair_id=k, system=n, wav=wav_, sim_wavlm=value(n, k, 'sim'), utmos=value(n, k, 'utmos') + 3,
                          wer_large_v3=wer))
            S.append(dict(real[1][k], system=f'{n}@src') if real else
                     dict(pair_id=k, system=f'{n}@src', sim_wavlm=value(n, k, 'src')))
            E.append(dict(pair_id=k, system=n, sim_ecapa=value(n, k, 'e')))
            G.append(dict(pair_id=k, system=n, hnr=value(n, k, 'h') * 10, rms_db_diff=value(n, k, 'r') * -10))
            dn.append(dict(real[2][k], system=n) if real else
                      dict(pair_id=k, system=n, OVRL=value(n, k, 'o') + 2, P808=value(n, k, 'p') + 3))
        wj(xr / 'dnsmos' / f'dev_30_{n}.jsonl', dn)
    for f, r in (('metrics/dev_30', T), ('metrics/dev_30_src', S), ('ecapa/dev_30', E), ('guard/dev_30', G),
                 ('rows/dev_30', [1]), ('rows/dev_30_src', [1]), ('ecapa/dev_30_src', [1])):
        wj(xr / f'{f}.jsonl', r)
    for m in x5.MEANS:
        stat = [dict(pair_id=p['pair_id'], frames=50, **{k: value(m, p['pair_id'], k) for k in ax.LATENT}) for p in s100]
        (xr / 'samples').mkdir(exist_ok=True)
        (xr / 'samples' / f'{m}.json').write_text(json.dumps(dict(base=m, samples=8, step=1, pairs=stat)))
        wj(xr / 'samples' / f'{m}.same.jsonl', [dict(new=f'/x/{m}_{a}/manifest.jsonl', ref=f'/x/{m}_{b}/manifest.jsonl',
                                                     pairs=100, identical=100, min_snr_db=None)
                                                for a, b in (('mean1', 't1'), ('first_t0', 't0'))])
        (xr / 'samples' / f'{m}.done').write_text('job 1\n')
    (xr / 'snapshots.sha256').write_text('x\n')
    wj(xr / 'same.jsonl', [dict(new=f'/x/{n}/manifest.jsonl', ref=f'/y/{o.split("/")[1]}/manifest.jsonl', pairs=100,
                                identical=99, min_snr_db=61.5) for n, o in x5.STORED.items()])
    relist(xr)
    (xr / 'done').write_text(f'job 1 2026-12-18 03:00:00 selection sha256 {ax1.RECORD_SHA256}\n')
    old = tmp / 'dev_eval'
    for n, o in x5.STORED.items():
        name = o.split('/')[1]
        wj(old / o / 'metrics' / 'dev_30.jsonl', [dict(r, system=name, utmos=r['utmos'] + 0.002) for r in T if r['system'] == n])
        wj(old / o / 'metrics' / 'dev_30_src.jsonl', [dict(r, system=name + '@src') for r in S if r['system'] == f'{n}@src'])
    if not rows_of:
        wj(tmp / 'controls.jsonl', [dict(pair_id=p['pair_id'], system=s, sim_wavlm=value(s, p['pair_id'], 'n'))
                                    for p in dev for s in ('target_copy@src', 'source_copy@src')])
    return xr, s100


def relist(xr):
    (xr / 'xmvc5.sha256').write_text(''.join(f'{sha(xr / f)}  {f}\n' for f in LISTED))


def args(tmp, xr, out='out.md', controls=None):
    return ['--xr', str(xr), '--dev_eval', str(tmp / 'dev_eval'), '--controls', str(controls or tmp / 'controls.jsonl'),
            '--pairs', str(tmp / 'dev.jsonl'), '--out', str(tmp / out)]


@pytest.fixture(scope='module')
def analysed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('x5')
    xr, s100 = results(tmp)
    assert ax.main(args(tmp, xr)) == 0
    return tmp, xr, s100, json.loads((tmp / 'out.json').read_text()), (tmp / 'out.md').read_text()


def expect(n, s100, q):
    """The level of run n, computed here: the mean over the pairs of the quantity, or the capped corpus WER."""
    ids = [p['pair_id'] for p in s100]
    if q == 'wer':
        e = [(1 + int(value(n, p['pair_id'], 'S') * 4), 10 + len(p['pair_id']) % 7) for p in s100 if p['wer_primary']]
        return 100 * sum(min(a, b) for a, b in e) / sum(b for _, b in e)
    if q.startswith('nl'):
        g = [p['pair_id'] for p in s100 if p['P'] and (p['genders'] in ('F2F', 'M2M')) == (q == 'nl_same')]
        return np.mean([value(n, k, 'src') - value('target_copy@src', k, 'n') for k in g])
    f = {'sim': ('sim', 1, 0), 'utmos': ('utmos', 1, 3), 'ecapa_sim': ('e', 1, 0), 'dnsmos_ovrl': ('o', 1, 2),
         'dnsmos_p808': ('p', 1, 3), 'hnr': ('h', 10, 0), 'level_db': ('r', -10, 0)}[q]
    return np.mean([value(n, k, f[0]) * f[1] + f[2] for k in ids])


def test_levels_and_differences_recomputed(analysed):
    _, _, s100, R, _ = analysed
    for n in x5.SCORED:
        for q in ax.Q:
            assert R['levels'][n][q]['est'] == pytest.approx(expect(n, s100, q), abs=1e-9), (n, q)
    assert len(R['differences']) == 33 and set(R['differences']) == set(ax.DIFFS)
    for i, (a, b) in ax.DIFFS.items():
        for q in ax.Q:
            d = R['differences'][i][q]
            assert d['est'] == pytest.approx(expect(a, s100, q) - expect(b, s100, q), abs=1e-9), (i, q)
            assert d['lo'] <= d['est'] <= d['hi']
    assert R['pairs'] == dict({q: 100 for q in ax.Q}, wer=sum(p['wer_primary'] for p in s100), nl_same=R['pairs']['nl_same'],
                              nl_cross=R['pairs']['nl_cross'])
    assert R['pairs']['nl_same'] + R['pairs']['nl_cross'] == sum(bool(p['P']) for p in s100)


def test_each_difference_is_what_its_name_says():
    for i, (a, b) in ax.DIFFS.items():
        e, base = i.split('.')
        want = {'temp': (f'{base}_t0', f'{base}_t1'), 'relax': (f'{base}_t0', f'{base}_t0_norelax'),
                'mean8_t0': (f'{base}_mean8', f'{base}_t0')}.get(e) or \
            ((f'{base}_{e}', f'{base}_t1') if e.startswith('mean') else (f'{base}_{e}', f'{base}_t0'))
        assert (a, b) == want
        assert a in x5.SCORED and b in x5.SCORED
    # the network and the settings of the first and of the second effect that the name of a gap stands for
    main = 'm200_v1'
    want = {'network_v1': ('p60_v1', main), 'network60_v1': ('p60_v1', 'm60_v1'),
            **{f'steps{k}': (f'm{k}_v1', main) for k in (20, 60, 100, 150)}}
    more = {'network_pl': ('p60_pl', 'm200_pl'), 'network60_pl': ('p60_pl', 'm60_pl'), 'settings_p60': ('p60_pl', 'p60_v1'),
            'settings_m200': ('m200_pl', main), 'both': ('p60_pl', main)}
    named = {f'{e}.{n}': (f'{e}.{f}', f'{e}.{s}')
             for e, w in (('temp', {**want, **more}), ('relax', want)) for n, (f, s) in w.items()}
    assert {i: g[:2] for i, g in ax.GAPS.items()} == named and len(named) == 17
    for i, (f, s, text) in ax.GAPS.items():
        assert {f, s} <= set(ax.DIFFS) and text.startswith({'temp': 'temperature: ', 'relax': 'relax: '}[i.split('.')[0]])
        assert 'steps' not in i or f'{i.split("steps")[1]}k minus 200k steps' in text


def test_gaps_are_differences_of_differences_with_a_paired_interval(analysed):
    _, _, s100, R, _ = analysed
    spk = {p['pair_id']: (p['source_speaker'], p['target_speaker']) for p in s100}
    for i, (f, s, _) in ax.GAPS.items():
        for q in ax.NATURALNESS:
            assert R['gaps'][i][q]['est'] == pytest.approx(R['differences'][f][q]['est'] - R['differences'][s][q]['est'],
                                                           abs=1e-9)
    f, s, _ = ax.GAPS['temp.both']
    v = {p: {'v': sum(sg * value(n, p, 'utmos') for sg, n in zip((1, -1, -1, 1), (*ax.DIFFS[f], *ax.DIFFS[s])))} for p in spk}
    d = stats.level(v, list(spk), spk, 'v', mode=stats.LINKED)
    g = R['gaps']['temp.both']['utmos']
    assert (g['lo'], g['hi']) == (pytest.approx(d['lo'], abs=1e-9), pytest.approx(d['hi'], abs=1e-9))


def test_latent_repeats_and_test_sets(analysed):
    _, _, s100, R, md = analysed
    for m in x5.MEANS:
        for k in ax.LATENT:
            assert R['latent'][m][k]['est'] == pytest.approx(np.mean([value(m, p['pair_id'], k) for p in s100]), abs=1e-9)
        assert R['latent_sd'][m]['sd_t1'] == pytest.approx(R['latent'][m]['var_t1']['est'] ** 0.5)
        assert R['latent_sd'][m]['distance'] == pytest.approx(R['latent'][m]['dist2']['est'] ** 0.5)
    for n, o in x5.STORED.items():
        r = R['repeats'][n]
        assert r['earlier'] == o and r['identical_audio'] == 99 and r['min_snr_db'] == 61.5 and r['pairs_other_wer'] == 0
        assert r['max_diff_utmos'] == pytest.approx(0.002, abs=1e-9) and r['max_diff_sim'] == r['max_diff_sim_src'] == 0
    assert [(r['new'].split('/')[-2], r['ref'].split('/')[-2]) for r in R['sample_audio']] \
        == [x for m in x5.MEANS for x in ((f'{m}_mean1', f'{m}_t1'), (f'{m}_first_t0', f'{m}_t0'))]
    assert all(f'{r["new"].split("/")[-2]} {r["identical"]} of {r["pairs"]} identical' in md for r in R['sample_audio'])
    X = json.loads((REPO / 'mvc' / 'EXPLORATORY_XMVC2_v1.json').read_text())
    d = {x['id']: x for s in X['sets'].values() for x in s['differences']}
    for s in ('vctk2k', 'ltc2k'):
        for e, v in (('temp', 'mvc_v1_temp1'), ('relax', 'mvc_v1_norelax')):
            for q in ('utmos', 'dnsmos_ovrl'):
                x, t = d[f'X2-{s}-{v}-{q}'], R['test_sets'][e][s][q]
                assert (t['est'], t['lo'], t['hi']) == (-x['est'], -x['hi'], -x['lo'])
    assert '+0.148 [+0.081, +0.211]' in md and '+0.328 [+0.291, +0.365]' in md      # the values the paper prints


def test_text_names_every_run_and_no_decision(analysed):
    tmp, xr, _, R, md = analysed
    assert all(f'| {n} |' in md for n in x5.SCORED) and all(f'`{i}`' in md for i in (*ax.DIFFS, *ax.GAPS))
    assert 'exploratory' in md and not re.search(r'p = |Holm|reject|significan', md)
    assert all(R['inputs'][str((xr / f).resolve())] == sha(xr / f) for f in ('xmvc5.sha256', 'done', 'metrics/dev_30.jsonl',
                                                                            'dnsmos/dev_30_m200_v1_t0.jsonl'))


def test_analysis_refusals(tmp_path, analysed):
    tmp, _, _, _, _ = analysed
    with pytest.raises(SystemExit, match='out.md exists'):
        ax.main(args(tmp, tmp / 'xr'))
    xr, _ = results(tmp_path)
    f = xr / 'metrics' / 'dev_30.jsonl'
    good = f.read_text()
    run = lambda: ax.main(args(tmp_path, xr))  # noqa: E731
    f.write_text(good + '\n')                                                       # not the file the job listed
    with pytest.raises(SystemExit, match='dev_30.jsonl has sha256'):
        run()
    rows = [json.loads(x) for x in good.splitlines()]
    for bad, msg in ((rows[1:], 'has 99 pairs'), ([dict(rows[0], error='x'), *rows[1:]], 'or an error'),
                     ([*rows, rows[0]], 'double'), ([dict(rows[0], system='mvc_v1'), *rows[1:]], 'unknown')):
        wj(f, bad)
        relist(xr)
        with pytest.raises(SystemExit, match=msg):
            run()
    f.write_text(good)
    relist(xr)
    d = xr / 'dnsmos' / 'dev_30_m20_v1_t1.jsonl'
    text = d.read_text()
    d.unlink()
    with pytest.raises(SystemExit, match='m20_v1_t1.jsonl missing'):
        run()
    d.write_text(text)
    (xr / 'done').write_text('job 1 selection sha256 0\n')
    with pytest.raises(SystemExit, match='was not written under the selection record'):
        run()
    assert not (tmp_path / 'out.md').exists() and not (tmp_path / 'out.json').exists()


REAL = [RES / 'dev_eval' / 'p8/T0_w0.7/metrics/dev_30.jsonl', RES / 'dev_dnsmos/dnsmos/dev_30_p8__T0_w0.7.jsonl',
        RES / 'r2/controls_metrics_src.jsonl', REPO / 'paper/mimi_vc/manuscript/03_results/dev_paired.json']


@pytest.mark.skipif(not all(p.exists() for p in REAL), reason='the October rows are not on this machine')
def test_october_rows_give_the_published_temperature_effect(tmp_path):
    """p60_pl_t0 and p60_pl_t1 take the rows of p8/T0_w0.7 and p6sweep/V_base, every other run those of the second."""
    def rows_of(n):
        run = 'p8/T0_w0.7' if n == 'p60_pl_t0' else 'p6sweep/V_base'
        m = [{r['pair_id']: r for r in rj(RES / 'dev_eval' / run / 'metrics' / f'dev_30{k}.jsonl')} for k in ('', '_src')]
        return (*m, {r['pair_id']: r for r in rj(RES / 'dev_dnsmos' / 'dnsmos' / f'dev_30_{run.replace("/", "__")}.jsonl')})
    xr, _ = results(tmp_path, rows_of)
    assert ax.main(args(tmp_path, xr, controls=RES / 'r2' / 'controls_metrics_src.jsonl')) == 0
    R = json.loads((tmp_path / 'out.json').read_text())
    P = next(c for c in json.loads(REAL[3].read_text())['comparisons'] if c['id'] == 'temp')['quantities']
    D = R['differences']['temp.p60_pl']
    for q in ('wer', 'sim', 'utmos', 'dnsmos_ovrl', 'dnsmos_p808', 'nl_same', 'nl_cross'):
        for k in ('est', 'lo', 'hi', 'n'):
            assert D[q][k] == pytest.approx(P[q][k], abs=1e-12), (q, k)
    assert round(D['utmos']['est'], 3) == 1.035
    for i, (a, b) in ax.DIFFS.items():
        for q in ('utmos', 'sim', 'wer'):
            assert R['differences'][i][q]['est'] == pytest.approx(D[q]['est'] * ((a == 'p60_pl_t0') - (b == 'p60_pl_t0')))
    g = R['gaps']['temp.both']['utmos']
    assert (g['est'], g['lo'], g['hi']) == tuple(pytest.approx(D['utmos'][k], abs=1e-12) for k in ('est', 'lo', 'hi'))


# ── dnsmos_xmvc5.py ──────────────────────────────────────────

def test_dnsmos(tmp_path, monkeypatch):
    xr, s100 = results(tmp_path)
    calls = []
    monkeypatch.setattr(dt, 'run_batch', lambda s, n, rows, a: calls.append((s, n, rows, a.mr)) or f'{s} {n}')
    monkeypatch.setattr(dt, 'MODEL_SHA256', {})
    argv = ['--xr', str(xr), '--models', str(tmp_path)]
    assert dx.main(argv) == 0
    assert [(s, n, len(r), m) for s, n, r, m in calls] == [('dev', n, 100, str(xr)) for n in x5.SCORED]
    ids = {p['pair_id'] for p in s100}
    for _, n, rows, _ in calls:
        assert {r['pair_id'] for r in rows} == ids and all(set(r) == {'pair_id', 'system', 'wav'} and r['system'] == n and
                                                           f'/xmvc5/conv/dev/30/{n}/' in r['wav'] for r in rows)
    f = xr / 'metrics' / 'dev_30.jsonl'
    rows = rj(f)
    f.write_text(f.read_text() + '\n')
    with pytest.raises(SystemExit, match='copy it again'):
        dx.main(argv)
    for bad, msg in ((rows[1:], '99 rows of'), ([dict(rows[0], error='x'), *rows[1:]], 'with an error')):
        wj(f, bad)
        relist(xr)
        with pytest.raises(SystemExit, match=msg):
            dx.main(argv)
    (xr / 'done').unlink()
    with pytest.raises(SystemExit, match='X-mvc-5 is not done'):
        dx.main(argv)
    assert len(calls) == 40
    assert tdt.MARK and isinstance(types.SimpleNamespace(), object)
