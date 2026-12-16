"""Tests of X-mvc-7 (DEVIATIONS_mvc_v1.md, "X-mvc-7"), the speech of every system as Mimi tokens:
  - mvc/jobs/xmvc7_tokens.py with the real mimi_io.py on test_probe_decoder.py's toy Mimi: what is encoded, decoded and
    written, and, through the real run_mvc.py and vc_adapter.py with a tiny network, that the wrapper with 32 codebooks
    is T1's token route bit for bit and with 8 gives the decoder the first 8 of the same codes;
  - job_xmvc7.slurm end to end on test_t1_jobs.World's synthetic ceai tree: the checks, lab_rows.py and xmvc7_tokens.py
    run for real, the network, Mimi and the scorers are fakes;
  - submit_xmvc7.sh with a fake queue; dnsmos_xmvc7.py on a fake copy from ceai;
  - analyze_xmvc7.py on synthetic rows, recomputed here without its functions, and, where the T1 rows are on this Mac, on
    those: relabelled as X-mvc-7's they must give the differences that TEST_RESULTS_mvc_v1.json reports."""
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
import analyze_xmvc7 as ax  # noqa: E402
import dnsmos_t1 as dt  # noqa: E402
import dnsmos_xmvc7 as d7  # noqa: E402
import stats  # noqa: E402
import test_analyze_mvc as tam  # noqa: E402
import test_t1_jobs as t1t  # noqa: E402
import test_xmvc1 as tx1  # noqa: E402
import xmvc2_check as xc  # noqa: E402
import xmvc7_tokens as x7  # noqa: E402

SENTINEL, sha, wj, rj = t1t.SENTINEL, t1t.sha, t1t.wj, t1t.rj
V1 = json.loads((MVC_DIR / 'MVC_SELECTION_RECORD_v1_cfg' / 'mvc_v1.json').read_text())
Q32 = json.loads((MVC_DIR / 'MVC_SELECTION_RECORD_v1_cfg' / 'mvc_v1_q32.json').read_text())
JOB = 'job_xmvc7.slurm'
DECISION = '\n## X-mvc-7 (16 Dec 2026, exploratory)\n\n- Decided.\n'
BASELINES = ('knnvc', 'freevc', 'seedvc', 'facodec')
BASES = (*BASELINES, 'mvc_v1', 'source_copy')
NEW = ('knnvc_e32', 'freevc_e32', 'seedvc_e32', 'facodec_e32', 'mvc_v1_e32', 'source_copy_e32', 'knnvc_e8', 'freevc_e8',
       'seedvc_e8', 'facodec_e8', 'mvc_v1_e8', 'source_copy_e8', 'mvc_v1_q8')
SETS = ('vctk2k', 'ltc2k')


def folder(tmp, name):
    (tmp / name).mkdir()
    return tmp / name


# ── encode, decode, convert ──────────────────────────────────

def test_systems(capsys):
    assert x7.NEW == NEW and x7.main(['systems']) == 0
    assert capsys.readouterr().out.split() == list(NEW)
    assert {k: v for k, v in Q32.items() if V1[k] != v} == {'decode': 'codes'}


@pytest.fixture
def toy(monkeypatch):
    """The real mimi_io.MimiIO on a toy Mimi with a quiet decoder; toy.seen holds the codes given to the decoder."""
    torch = pytest.importorskip('torch')
    import mimi_io
    import test_probe_decoder as tpd
    m = tpd.FullMimi().eval()
    m.wd.data.mul_(0.05)
    seen, decode = [], m.decode
    m.decode = lambda codes: (seen.append(codes.clone()), decode(codes))[1]

    class Toy(mimi_io.MimiIO):
        loads = 0

        def __init__(self, device, decoder_ckpt=None):
            assert device in ('cuda', 'cpu')
            Toy.loads += 1
            super().__init__('cpu', model=m)
    monkeypatch.setattr(mimi_io, 'MimiIO', Toy)
    return types.SimpleNamespace(m=m, seen=seen, cls=Toy, io=mimi_io, torch=torch, decode=decode)


def outputs(tmp, base='knnvc', set_='vctk2k'):
    """A manifest of five outputs of one system, at the sample rates of the baselines and with odd lengths."""
    import soundfile as sf
    g, rows = np.random.default_rng(0), []
    for i, (sr, n) in enumerate(((16000, 20001), (22050, 30011), (24000, 9 * 1920), (24000, 9 * 1920 + 1), (24000, 700))):
        path = tmp / 'in' / base / f'p{i}.wav'
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, 0.2 * g.standard_normal(n).clip(-3, 3), sr, subtype='PCM_16')
        rows.append(dict(pair_id=f'p{i}', set=set_, budget=30, system=base, wav=str(path), out_s=1.0, conv_cfg_sha='ab',
                         source_speaker='s', sim_ref_wavs=['/e.wav']))
    wj(tmp / f'{base}.jsonl', rows)
    return rows


def encode_args(tmp, base='knnvc', set_='vctk2k'):
    return ['encode', '--journal', str(REPO / 'benchmark'), '--rows', str(tmp / f'{base}.jsonl'), '--base', base,
            '--set', set_, '--out_dir', str(tmp / 'conv')]


def test_encode_decodes_the_first_codebooks_of_each_output(toy, tmp_path, capsys):
    import encode_mimi as em
    import soundfile as sf
    torch, m, rows = toy.torch, toy.m, outputs(tmp_path)
    wj(tmp_path / 'knnvc.jsonl', [*rows, dict(rows[0], system='faiss', wav='/none.wav')])      # job M's rows hold others too
    assert x7.main(encode_args(tmp_path)) == 0
    assert [tuple(c.shape[:2]) for c in toy.seen] == [(1, 32), (1, 8)] * 5
    man = {k: rj(tmp_path / 'conv' / 'vctk2k' / '30' / f'knnvc_e{k}' / 'manifest.jsonl') for k in (32, 8)}
    for i, r in enumerate(rows):
        w = em.read_wav(r['wav'])
        with torch.no_grad():                                     # Mimi's own encoder, quantiser and decoder, without mimi_io
            lat = m.encoder_transformer(m.encoder(torch.as_tensor(w)[None, None]).transpose(1, 2))[0].transpose(1, 2)
            codes = m.quantizer.encode(lat).transpose(0, 1)
            want = {k: toy.decode(codes[:, :k]).audio_values[0, 0, :len(w)].numpy() for k in (32, 8)}
        assert len(w) % 1920 or len(w) == 9 * 1920
        for k in (32, 8):
            q = man[k][i]
            x, sr = sf.read(q['wav'])
            assert sr == 24000 and len(x) == len(w) and sf.info(q['wav']).subtype == 'PCM_16'
            assert np.abs(want[k]).max() < 1 and np.abs(x - want[k]).max() < 1e-4
            assert q == dict(r, system=f'knnvc_e{k}', codebooks=k, encoded_from=r['wav'], out_s=round(len(w) / 24000, 3),
                             wav=str(tmp_path / 'conv' / 'vctk2k' / '30' / f'knnvc_e{k}' / f'p{i}.wav'))
        assert np.abs(want[32] - want[8]).max() > 1e-3
    assert 'vctk2k knnvc: 5 outputs encoded, decoded from 32 and 8 codebooks' in capsys.readouterr().out
    n = len(toy.seen)
    assert x7.main(encode_args(tmp_path)) == 0 and len(toy.seen) == n and 'encoded before' in capsys.readouterr().out
    for k in (32, 8):                                             # one of the two manifests missing: both are written again
        f = tmp_path / 'conv' / 'vctk2k' / '30' / f'knnvc_e{k}' / 'manifest.jsonl'
        f.unlink()
        assert x7.main(encode_args(tmp_path)) == 0 and rj(f) == man[k]
    assert len(toy.seen) == 3 * n


def test_encode_refuses_other_manifests_and_leaves_none_after_an_error(toy, tmp_path):
    rows = outputs(tmp_path)
    for bad in ([dict(rows[0], error='boom'), *rows[1:]], [dict(rows[0], budget=3), *rows[1:]], [dict(rows[0], set='ltc2k'), *rows[1:]],
                [dict(r, system='freevc') for r in rows], []):
        wj(tmp_path / 'knnvc.jsonl', bad)
        with pytest.raises(SystemExit, match='does not hold knnvc on vctk2k at 30 s without errors'):
            x7.main(encode_args(tmp_path))
    assert not toy.seen and not (tmp_path / 'conv').exists()
    wj(tmp_path / 'knnvc.jsonl', rows)
    os.remove(rows[3]['wav'])
    with pytest.raises(Exception, match='p3.wav'):
        x7.main(encode_args(tmp_path))
    assert len(toy.seen) == 6 and not list((tmp_path / 'conv').rglob('manifest*'))


def test_convert_is_t1s_token_route_with_fewer_codebooks(toy, tmp_path, monkeypatch, capsys):
    """run_mvc.py, run_baselines.convert_pair, vc_adapter.MimiVC, mimi_io.MimiIO and a tiny network of R1's kind are the
    real ones; Mimi is the toy, CAM++ and Whisper are stand-ins."""
    import soundfile as sf
    torch = toy.torch
    for m, o in (('spk_embed', dict(CamPlus=lambda device: lambda w, sr: np.full(192, 1 + float(np.abs(w).mean()), np.float32))),
                 ('whisper_feats', dict(WhisperFeat=lambda device: lambda w: np.ones((-(-len(w) // 1920), 768), np.float32)))):
        monkeypatch.setitem(sys.modules, m, types.SimpleNamespace(**o))
    import run_mvc
    import train
    import vc_adapter
    run = folder(tmp_path, 'r1')
    a = train.parse(['--train_dirs', 'x', '--val_dirs', 'x', '--out', str(run), '--d', '32', '--layers', '1', '--heads',
                     '2', '--content_dim', '8', '--device', 'cpu', '--sampler', 'prompt', '--pos', 'segment_random',
                     '--spk', '192', '--whisper', '1'])
    torch.manual_seed(0)
    net = train.build(a)
    with torch.no_grad():                                         # the output layer is zero-initialised: give it weights
        for w in net.parameters():
            w.add_(0.05 * torch.randn_like(w))
    torch.save(dict(ema={k: v.float() for k, v in net.state_dict().items()}, step=200000, args=vars(a)), run / V1['ckpt'])
    np.savez(run / 'stats.npz', mean=np.full(512, 0.1, np.float32), std=np.full(512, 0.5, np.float32))

    class CPU(vc_adapter.MimiVC):
        def load(self, device, **cfg):
            assert device == 'cuda'
            super().load('cpu', **cfg)
    monkeypatch.setattr(vc_adapter, 'MimiVC', CPU)
    g, pairs = np.random.default_rng(0), []
    for i in range(3):
        p = t1t.pair('vctk2k', i, f's{i}', 't')
        for path, n in ((tmp_path / f'src{i}.wav', 30000 + 3000 * i), (tmp_path / 'ref.wav', 72000)):
            if not path.exists():
                sf.write(path, 0.1 * g.standard_normal(n).clip(-3, 3), 24000, subtype='PCM_16')
        p.update(source_path=str(tmp_path / f'src{i}.wav'))
        p['R']['30'].update(paths=[str(tmp_path / 'ref.wav')], keep_s=[3.0])
        pairs.append(p)
    wj(tmp_path / 'pairs.jsonl', pairs)

    def argv(name, out):
        return ['--journal', str(REPO / 'benchmark'), '--pairs', str(tmp_path / 'pairs.jsonl'), '--set', 'vctk2k', '--budget',
                '30', '--name', name, '--cfg', json.dumps(dict(Q32, run_dir=str(run), steps=2)), '--out_dir',
                str(tmp_path / out), '--device', 'cuda']
    of = {}
    for what, call in (('t1', lambda: run_mvc.main(argv('mvc_v1_q32', 't1'))),
                       ('32', lambda: x7.main(['convert', '--codebooks', '32', '--', *argv('mvc_v1_q32', '32')])),
                       ('8', lambda: x7.main(['convert', '--codebooks', '8', '--', *argv('mvc_v1_q8', '8')]))):
        toy.seen.clear()
        assert call() == 0
        of[what] = list(toy.seen)
        assert 'decode_codes' not in vars(toy.cls) or toy.cls.decode_codes is toy.io.MimiIO.__mro__[1].decode_codes
    f = {k: x7.manifest(tmp_path / k, 'vctk2k', n) for k, n in (('t1', 'mvc_v1_q32'), ('32', 'mvc_v1_q32'), ('8', 'mvc_v1_q8'))}
    P = x7.tc.Problems()
    xc.repro(f['32'], f['t1'], 3, 40, P)                          # the job's control: same settings, same audio
    assert not P and 'identical audio on 3' in capsys.readouterr().out
    assert [c.shape[1] for c in of['t1']] == [32] * 3 and [c.shape[1] for c in of['8']] == [8] * 3
    for i, (a32, b, c) in enumerate(zip(of['t1'], of['32'], of['8'])):
        assert torch.equal(a32, b) and torch.equal(a32[:, :8], c)
        row = rj(f['8'])[i]
        x = sf.read(row['wav'])[0]
        with torch.no_grad():
            want = toy.decode(a32[:, :8]).audio_values[0, 0, :len(x)].numpy()
        assert row['system'] == 'mvc_v1_q8' and 0.01 < np.abs(want).max() < 1 and np.abs(x - want).max() < 1e-4
        assert np.abs(x - sf.read(rj(f['t1'])[i]['wav'])[0]).max() > 1e-3


def test_convert_puts_the_decoder_back_after_an_error(toy, monkeypatch):
    monkeypatch.setitem(sys.modules, 'run_mvc', types.SimpleNamespace(main=lambda argv: 1 / 0))
    before = toy.cls.decode_codes
    with pytest.raises(ZeroDivisionError):
        x7.convert(8, [])
    assert toy.cls.decode_codes is before
    monkeypatch.setitem(sys.modules, 'run_mvc', types.SimpleNamespace(main=lambda argv: 1))
    assert x7.main(['convert', '--codebooks', '8', '--', '--x']) == 1                   # failed conversions fail the step
    with pytest.raises(SystemExit):
        x7.main(['convert', '--codebooks', '16', '--', '--x'])


def test_conv_wants_one_good_row_per_pair_and_system(tmp_path, capsys):
    wj(tmp_path / 'pairs.jsonl', [{'pair_id': f'p{i}'} for i in range(3)])
    man, argv = {}, ['conv', '--conv_dir', str(tmp_path), '--set', 'ltc2k', '--pairs', str(tmp_path / 'pairs.jsonl')]
    for n in NEW:
        man[n] = Path(x7.manifest(tmp_path, 'ltc2k', n))
        man[n].parent.mkdir(parents=True)
        for i in range(3):
            (man[n].parent / f'p{i}.wav').write_bytes(b'x')
        wj(man[n], [dict(pair_id=f'p{i}', system=n, wav=str(man[n].parent / f'p{i}.wav')) for i in range(3)])
    assert x7.main(argv) == 0 and 'conv ltc2k: 13 systems on 3 pairs' in capsys.readouterr().out
    f = man['seedvc_e8']
    rows = rj(f)
    for bad in (rows[1:], [*rows, rows[0]], [dict(rows[0], error='x'), *rows[1:]], [dict(rows[0], system='seedvc_e32'), *rows[1:]],
                [dict(rows[0], wav='/none.wav'), *rows[1:]], [*rows, dict(rows[0], error='x')], [dict(rows[0], pair_id='p9'), *rows[1:]]):
        wj(f, bad)
        assert x7.main(argv) == 1
        out = capsys.readouterr().out
        assert out.count('ERROR: ') == 1 and str(f) in out and 'expected one on each of 3 pairs' in out
    f.unlink()
    assert x7.main(argv) == 1 and '0 good rows of 0' in capsys.readouterr().out


# ── the job end to end ───────────────────────────────────────

SIM7 = '''import json, os, sys, types
sys.path[:0] = {path!r}
import numpy as np
import soundfile as sf
import xmvc7_tokens as x7


class Mimi:
    """Codes that depend on the audio; audio that shows the codes given to the decoder and how many codebooks they have."""
    def __init__(self, device, decoder_ckpt=None):
        assert device == 'cuda'

    def encode(self, w):
        g = np.random.default_rng(int(np.abs(np.asarray(w, np.float64)).sum() * 1e4))
        return None, g.integers(0, 2048, (-(-len(w) // 1920), 32))

    def decode_codes(self, c):
        c = np.asarray(c)
        return np.repeat(c.mean(1) / 8192 + c.shape[1] / 100, 1920).astype(np.float32)


def run_mvc(a):
    """One WAV and one row per pair; complete rows are kept; SIM_OTHER stands for another library version."""
    get = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    name, s, cfg = get('--name'), get('--set'), json.loads(get('--cfg'))
    d = os.path.join(get('--out_dir'), s, get('--budget'), name)
    os.makedirs(d, exist_ok=True)
    man = os.path.join(d, 'manifest.jsonl')
    have = {{r['pair_id']: r for r in map(json.loads, open(man))}} if os.path.exists(man) else {{}}
    io, rows = sys.modules['mimi_io'].MimiIO(get('--device')), []
    for i, p in enumerate([json.loads(x) for x in open(get('--pairs'))][:int(get('--max_pairs', 0)) or None]):
        r = have.get(p['pair_id'])
        if not r or 'error' in r:
            g = np.random.default_rng(sum(map(ord, p['pair_id'] + os.environ.get('SIM_OTHER', ''))))
            r = dict(pair_id=p['pair_id'], set=s, budget=30, system=name, wav=os.path.join(d, p['pair_id'] + '.wav'),
                     source_wav=p['source_path'], sim_ref_wavs=p['E']['paths'], ref_text='text', parallel_wav=p['P'],
                     source_speaker=p['source_speaker'], target_speaker=p['target_speaker'], out_s=0.24, conv_cfg_sha='c0de')
            if os.environ.get('SIM_STOP') == name and i == 2:
                r.update(error='RuntimeError: boom', shortfall=False)
            else:
                w = io.decode_codes(g.integers(0, 2048, (3, 32))) if cfg['decode'] == 'codes' else 0.1 * g.standard_normal(5760)
                sf.write(r['wav'], w, 24000, subtype='PCM_16')
        rows.append(r)
    open(man, 'w').write(''.join(json.dumps(r) + chr(10) for r in rows))
    return sum('error' in r for r in rows)


if __name__ == '__main__':
    sys.modules['mimi_io'] = types.SimpleNamespace(MimiIO=Mimi)
    sys.modules['run_mvc'] = types.SimpleNamespace(main=run_mvc)
    sys.exit(x7.main(sys.argv[2:]) if sys.argv[1].endswith('xmvc7_tokens.py') else run_mvc(sys.argv[2:]))
'''
WRITE_WAV = '''import os
import soundfile as sf
def write_wav(path, wav, sr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, wav, sr, subtype='PCM_16')
'''


class World(t1t.World):
    """test_t1_jobs.World with T1 done, the 30 s outputs of T1 and of the baselines on disk, and the X-mvc-7 decision in
    the log. The job's 16 control pairs are 4 here, the size of the VCTK-2k list."""

    def __init__(self, tmp, log=DECISION):
        super().__init__(tmp)
        import soundfile as sf
        for f in ('xmvc1_check.py', 'xmvc2_check.py', 'xmvc7_tokens.py'):
            (self.C / 'jobs' / f).symlink_to(t1t.JOBS / f)
        (self.J / 'run_conversions.py').write_text(WRITE_WAV)
        self.X = self.M / 'xmvc7'
        self.sim = tmp / 'sim7.py'
        self.sim.write_text(SIM7.format(path=[str(MVC_DIR), str(MVC_DIR / 'jobs')]))
        env = (tmp / 'env.sh').read_text()
        route = '*/t1_check.py|*/lab_rows.py)'
        assert env.count(route) == 1
        (tmp / 'env.sh').write_text(env.replace(route, f'*/xmvc7_tokens.py) {sys.executable} {self.sim} "${{a[@]}}" ;;\n    '
                                                       '*/t1_check.py|*/xmvc[12]_check.py|*/lab_rows.py)'))
        for f in ('m/t1/m.done', 'm/t2/m.done'):
            (self.T / f).parent.mkdir(parents=True, exist_ok=True)
            (self.T / f).write_text(f'job 6841 2026-10-28 16:36:06 selection sha256 {sha(self.record)}\n')
        with open(self.C / 'DEVIATIONS_mvc_v1.md', 'a') as f:
            f.write(log)
        g = np.random.default_rng(1)
        for s in SETS:
            for n in ('mvc_v1', 'mvc_v1_q32'):
                subprocess.run([sys.executable, str(self.sim), 'run_mvc.py', '--pairs', str(self.pairs[s]), '--set', s, '--budget',
                                '30', '--name', n, '--cfg', json.dumps(self.cfgs[n]), '--out_dir', str(self.T / 'conv'),
                                '--device', 'cuda'], check=True)
            for n in BASELINES:
                d = self.J / 'v1' / 't4' / 'bl' / s / '30' / n
                d.mkdir(parents=True)
                rows = [dict(self.jrow(p, n), wav=str(d / f'{p["pair_id"]}.wav'), out_s=0.3) for p in rj(self.pairs[s])]
                for r in rows:
                    sf.write(r['wav'], 0.1 * g.standard_normal(5000), 16000, subtype='PCM_16')
                wj(d / 'manifest.jsonl', rows)
            f, rec = self.base(s, 'source_copy'), folder(tmp, f'recordings_{s}')
            rows = [dict(self.jrow(p, 'source_copy'), wav=str(rec / os.path.basename(p['source_path']))) for p in rj(self.pairs[s])]
            for r in rows:
                sf.write(r['wav'], 0.1 * g.standard_normal(15000), 48000, subtype='PCM_16')
            wj(f, [r for r in rj(f) if r['system'] != 'source_copy'] + rows)

    def runx(self, **env):
        text = (t1t.JOBS / JOB).read_text()
        assert text.count('--max_pairs 16\n') == 1 and text.count('--n 16 ') == 1 and text.count(t1t.ENV_LINE) == 1
        script = self.tmp / 'run_x.sh'
        script.write_text(text.replace('--max_pairs 16\n', '--max_pairs 4\n').replace('--n 16 ', '--n 4 ')
                          .replace(t1t.ENV_LINE, f'source {self.tmp}/env.sh'))
        self.n_job += 1
        e = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'SLURM_RESTART_COUNT')}
        e.update(env, SLURM_JOB_ID=str(self.n_job), PYTHONDONTWRITEBYTECODE='1')
        p = subprocess.run(['bash', str(script)], capture_output=True, text=True, env=e)
        return p.returncode, p.stdout + p.stderr

    def base(self, s, n):
        if n == 'source_copy':
            return self.J / 'v1' / 'm' / {'vctk2k': 't1', 'ltc2k': 't2'}[s] / 'rows' / f'{s}_30.jsonl'
        return (self.T / 'conv' if n == 'mvc_v1' else self.J / 'v1' / 't4' / 'bl') / s / '30' / n / 'manifest.jsonl'

    def tree(self):
        return {str(p): sha(p) for p in self.W.rglob('*') if p.is_file() and self.X not in p.parents}


LISTED = [f'{d}/{s}_30{k}.jsonl' for d in ('metrics', 'ecapa') for s in SETS for k in ('', '_src')]


def names(calls):
    return [os.path.basename(c.split()[0]) + (' ' + c.split()[1] if re.search('check.py|_tokens.py', c.split()[0]) else '')
            for c in calls if c.split()[0] != '-c']


def test_job_end_to_end(tmp_path):
    w = World(tmp_path)
    before = w.tree()
    rc, out = w.runx()
    assert rc == 0, out[-3000:]
    assert SENTINEL not in out and 'failed steps: none' in out                      # counts only
    calls = w.calls()
    J, X, WLM = w.J, w.X, f'{w.J}/models/wavlm-base-plus-sv'
    token = [c.split('xmvc7_tokens.py ')[1] for c in calls if '/xmvc7_tokens.py ' in c]
    cfg = (w.cfg_dir / 'mvc_v1_q32.json').read_text().strip()
    want = ['systems']
    for s in SETS:
        a = f'-- --journal {J} --pairs {J}/pairs/{s}.jsonl --set {s} --budget 30 --name'
        want += [f'convert --codebooks 32 {a} mvc_v1_q32 --cfg {cfg} --out_dir {X}/repro/job{w.n_job}_r0 --max_pairs 4 --device cuda',
                 f'convert --codebooks 8 {a} mvc_v1_q8 --cfg {cfg} --out_dir {X}/conv --device cuda']
        want += [f'encode --journal {J} --rows {w.base(s, n)} --base {n} --set {s} --out_dir {X}/conv' for n in BASES]
        want += [f'conv --conv_dir {X}/conv --set {s} --pairs {J}/pairs/{s}.jsonl']
    assert token == want
    tools = names(calls)
    at = tools.index
    assert at('t1_check.py selection') < at('t1_check.py frozen') < at('xmvc7_tokens.py convert') < at('xmvc2_check.py repro') \
        < at('xmvc7_tokens.py encode') < at('xmvc7_tokens.py conv') < at('t1_check.py drift_ecapa') < at('t1_check.py drift_m') \
        < at('lab_rows.py') < at('t1_check.py metrics') < at('t1_check.py ecapa') < at('xmvc1_check.py files')
    assert max(i for i, t in enumerate(tools) if t == 'xmvc7_tokens.py conv') < at('score_ecapa.py')      # all converted first
    met = [c for c in calls if '/metrics.py ' in c][1:]                             # the first is the drift check
    assert met == [c for s in SETS for c in (
        f'{J}/metrics.py --in_jsonl {X}/rows/{s}_30.jsonl --out_jsonl {X}/metrics/{s}_30.jsonl --metrics wer,sim,utmos '
        f'--whisper_models large-v3 --wavlm_model {WLM} --device cuda',
        f'{J}/metrics.py --in_jsonl {X}/rows/{s}_30_src.jsonl --out_jsonl {X}/metrics/{s}_30_src.jsonl --metrics sim '
        f'--wavlm_model {WLM} --device cuda')]
    ec = [c for c in calls if '/score_ecapa.py ' in c]                              # smoke, drift, then the rows; its own savedir
    head = f'{J}/score_ecapa.py --model_dir {w.DS}/models/spkrec-ecapa-voxceleb --savedir {X}/x2/ecapa_model --device cuda '
    assert all(c.startswith(('-u ' + head, head)) for c in ec) and ec[0].endswith('--smoke') and f' --out {X}/drift/' in ec[1]
    assert [c.split(head)[1] for c in ec[2:]] == [f'--systems {",".join(NEW)} --rows {X}/rows/{s}_30{k}.jsonl --out {X}/ecapa/{s}_30{k}.jsonl'
                                                  for s in SETS for k in ('', '_src')]
    lab = [c for c in calls if '/lab_rows.py ' in c]
    assert [f' --source_e {J}/pairs/vctk2k_source_E.json ' in c for c in lab] == [True, False]
    assert all(f'--pairs {J}/pairs/{s}.jsonl ' in c for s, c in zip(SETS, lab))
    for s in SETS:
        ids = [p['pair_id'] for p in rj(w.pairs[s])]
        for f in ('rows', 'metrics', 'ecapa'):
            rows = rj(X / f / f'{s}_30.jsonl')
            assert len(rows) == 13 * len(ids) and {(r['pair_id'], r['system']) for r in rows} == {(p, n) for p in ids for n in NEW}
        for r in rj(X / 'metrics' / f'{s}_30.jsonl'):
            if r['system'] != 'mvc_v1_q8':
                b, k = r['system'].rsplit('_e', 1)
                have = {q['pair_id']: q['wav'] for q in rj(w.base(s, b)) if q['system'] == b}
                assert r['codebooks'] == int(k) and r['encoded_from'] == have[r['pair_id']]
        n_src = len(rj(X / 'rows' / f'{s}_30_src.jsonl'))
        assert n_src == len(rj(X / 'ecapa' / f'{s}_30_src.jsonl')) == 13 * len(ids)
    import soundfile as sf
    for s in SETS:                                                                  # the control and q8 share their codes
        p = rj(w.pairs[s])[1]['pair_id']
        q32 = sf.read(w.T / 'conv' / s / '30' / 'mvc_v1_q32' / f'{p}.wav')[0]
        q8 = sf.read(X / 'conv' / s / '30' / 'mvc_v1_q8' / f'{p}.wav')[0]
        assert 0.3 < q32.mean() < 0.5 and 0.15 < q8.mean() < 0.25
    assert (X / 'xmvc7.sha256').read_text() == ''.join(f'{sha(X / f)}  {f}\n' for f in LISTED)
    assert re.fullmatch(rf'job {w.n_job} \S+ \S+ selection sha256 {sha(w.record)}\n', (X / 'done').read_text())
    assert w.tree() == before                                                       # nothing written outside $X
    rc, out = w.runx()
    assert rc == 1 and 'X-mvc-7 is done; nothing run' in out and 'xmvc7_tokens.py convert' not in names(w.calls())


def test_job_goes_on_after_a_stop_and_scores_nothing_before(tmp_path):
    w = World(tmp_path)
    wav = w.base('ltc2k', 'seedvc').with_name(rj(w.pairs['ltc2k'])[5]['pair_id'] + '.wav')
    data = wav.read_bytes()
    wav.unlink()                                                                    # the encoder stops at this output
    rc, out = w.runx(SIM_STOP='mvc_v1_q8')                                          # and a conversion of VCTK-2k fails
    assert rc == 1 and '3 good rows of 4; expected one on each of 4 pairs' in out and 'nothing scored; resubmit unchanged' in out
    assert not (w.X / 'conv' / 'ltc2k').exists() and not (w.X / 'rows').exists()
    w.calls()
    rc, out = w.runx()
    assert rc == 1 and f'{w.X}/conv/ltc2k/30/seedvc_e32/manifest.jsonl: 0 good rows of 0' in out and 'resubmit unchanged' in out
    assert out.count('encoded before') == 6 and not (w.X / 'rows').exists() and not (w.X / 'done').exists()
    assert not [t for t in names(w.calls()) if t in ('metrics.py', 'score_ecapa.py', 'lab_rows.py')]
    wav.write_bytes(data)
    stuck = [w.X / 'metrics' / 'vctk2k_30.jsonl', w.X / 'ecapa' / 'vctk2k_30.jsonl', w.X / 'metrics' / 'ltc2k_30_src.jsonl',
             w.X / 'ecapa' / 'ltc2k_30_src.jsonl']
    for f in stuck:                                                                 # four steps of the third job fail
        f.mkdir(parents=True)
    rc, out = w.runx()
    assert rc == 1 and ('failed steps: metrics_vctk2k checks_vctk2k ecapa_vctk2k ecapa_check_vctk2k metrics_src_ltc2k '
                        'checks_ltc2k ecapa_src_ltc2k ecapa_check_ltc2k:') in out, out[-1500:]
    assert out.count('encoded before') == 11 and not (w.X / 'xmvc7.sha256').exists() and not (w.X / 'done').exists()
    for f in stuck:
        f.rmdir()
    rc, out = w.runx()
    assert rc == 0 and (w.X / 'done').exists(), out[-3000:]


def test_job_refusals(tmp_path):
    w = World(folder(tmp_path, 'a'), log='\nX-mvc-7 is mentioned, not decided\n')
    rc, out = w.runx()
    assert rc == 1 and 'has no section X-mvc-7: log the decision first' in out and not w.calls() and not w.X.exists()
    w = World(folder(tmp_path, 'b'))
    f = w.T / 'm' / 't2' / 'm.done'
    f.write_text(f'job 6841 2026-10-28 16:36:06 selection sha256 {"0" * 64}\n')
    rc, out = w.runx()
    assert rc == 1 and f'{f} missing or written under another record: nothing run' in out and not w.X.exists()
    f.write_text(f'job 6841 2026-10-28 16:36:06 selection sha256 {sha(w.record)}\n')
    g = w.J / 'v1' / 'm' / 't4' / 'm.done'
    text = g.read_text()
    g.unlink()
    rc, out = w.runx()
    assert rc == 1 and f'{g} missing or not written under the journal selection' in out and not w.X.exists()
    g.write_text(text)
    rc, out = w.runx(SIM_OTHER='another library version')
    assert rc == 1 and "does not give T1's audio any more: nothing converted" in out and not (w.X / 'conv').exists()
    (w.C / 'run_mvc.py').write_text('# changed\n')
    rc, out = w.runx()
    assert rc == 1 and 'mvc/*.py differ from the code of the record' in out and 'nothing run' in out


def test_job_follows_the_ceai_rules():
    text = (t1t.JOBS / JOB).read_text()
    for x in ('--job-name=mvc_xmvc7', '--account=uit', '--partition=normal', '--gres=gpu:2g.35gb:1', '--nodes=1'):
        assert text.count(f'#SBATCH {x}\n') == 1
    assert int(re.search(r'#SBATCH --time=(\d\d):00:00\n', text)[1]) <= 72
    assert re.search(r'^  for NAME in (.*); do$', text, re.M)[1].split() == list(x7.BASES) == list(BASES)


# ── submit_xmvc7.sh ──────────────────────────────────────────

class Queue(t1t.Queue):
    """The fakes of test_t1_jobs.Queue for submit_xmvc7.sh; pgrep finds the earlier submitters `busy` times."""

    def __init__(self, tmp, log=DECISION, busy=0):
        super().__init__(tmp)
        self.X = self.R / 'data_storage' / 'mvc' / 'xmvc7'
        (self.R / 'mvc' / 'DEVIATIONS_mvc_v1.md').write_text('# log\n' + log)
        n = tmp / 'polls'
        (self.R / 'bin' / 'pgrep').write_text(f'#!/bin/bash\necho "$@" >> {n}\n[ $(wc -l < {n}) -le {busy} ]\n')
        (self.R / 'bin' / 'pgrep').chmod(0o755)
        self.polls = n

    def run(self, **env):
        script = self.tmp / 'submit_xmvc7.sh'
        script.write_text((t1t.JOBS / 'submit_xmvc7.sh').read_text().replace('/datastore/ceai/crt/mimi_vc', str(self.R)))
        e = dict({k: v for k, v in os.environ.items() if k != 'NOWAIT'}, PAUSE='0', **env,
                 PATH=f'{self.R}/bin:{os.environ["PATH"]}')
        p = subprocess.run(['bash', str(script)], capture_output=True, text=True, env=e)
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        self.log.unlink(missing_ok=True)
        return p.returncode, p.stdout + p.stderr, lines


def test_submit(tmp_path):
    want = ['slot_wait', 'submit job_xmvc7.slurm  in journal']                      # no option between the two
    q = Queue(folder(tmp_path, 'a'), busy=3)
    rc, out, log = q.run()
    assert rc == 0 and log == want, (out, log)
    assert out.count('waiting for submit_xmvc4.sh and submit_xmvc5.sh') == 1 and len(q.polls.read_text().splitlines()) == 4
    pattern = q.polls.read_text().split()[-1]
    assert pattern == 'jobs/submit_xmvc[45]\\.sh'
    runs = 'bash /datastore/ceai/crt/mimi_vc/mvc/jobs/submit_xmvc{}.sh'
    assert [bool(re.search(pattern, runs.format(i))) for i in (4, 5, 6, 7)] == [True, True, False, False]
    q = Queue(folder(tmp_path, 'b'), busy=9)
    rc, out, log = q.run(NOWAIT='1')
    assert rc == 0 and log == want and not q.polls.exists()
    q.X.mkdir(parents=True)
    (q.X / 'done').write_text('job 1\n')
    rc, out, log = q.run()
    assert rc == 1 and 'X-mvc-7 is done; nothing submitted' in out and log == []
    rc, out, log = Queue(folder(tmp_path, 'c'), log='X-mvc-7\n').run()
    assert rc == 1 and 'log the decision first; nothing submitted' in out and log == []


# ── synthetic results on the Mac ─────────────────────────────

D = '/datastore/ceai/crt/mimi_vc'
OLD = ('mvc_v1', 'mvc_v1_q32', *BASELINES, 'source_copy')
ALL = (*OLD, *NEW)


def wav_of(s, n, pid):
    """The ceai path; the journal's rows still hold the old prefix (dnsmos_t1.MOVED)."""
    if n == 'source_copy':
        return f'/datastore/nvquoc/crt/recordings/{pid}.flac'
    if n in BASELINES:
        return f'/datastore/nvquoc/crt/mimi_vc/benchmark/journal/v1/t4/bl/{s}/30/{n}/{pid}.wav'
    return f'{D}/data_storage/mvc/{"xmvc7" if n in NEW else "test"}/conv/{s}/30/{n}/{pid}.wav'


def make_rows(s, pairs):
    """{system: {kind: rows}} of every system at 30 s, each system with its own level of every measure."""
    out = {}
    for i, n in enumerate(ALL):
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tx1.LEVEL_PARAMS, n, dict(rate=0.02 + 0.004 * i, sim=0.80 + 0.01 * i, utmos=2.5 + 0.1 * i, src=0.6 + 0.005 * i,
                                                 e=0.4 + 0.01 * i, e_src=0.2 + 0.005 * i, ovrl=2.5 + 0.05 * i, seed=100 + i))
            out[n] = tx1.system_rows(pairs, n)
        for r in out[n]['m']:
            r['wav'] = wav_of(s, n, r['pair_id'])
            if n in NEW and n != 'mvc_v1_q8':
                b, k = n.rsplit('_e', 1)
                r.update(encoded_from=dt.remote_path(wav_of(s, b, r['pair_id'])), codebooks=int(k))
    return out


def relist(xr):
    """xmvc7.sha256 as the job writes it."""
    (xr / 'xmvc7.sha256').write_text(''.join(f'{sha(xr / f)}  {f}\n' for f in LISTED))


def results(tmp):
    """The --xr, --mr and --v1 trees and a TEST_RESULTS_mvc_v1.json that names the files of T1 and the journal."""
    xr, mr, v1 = tmp / 'xr', tmp / 'mr', tmp / 'v1'
    pairs = {'vctk2k': tam.vctk_pairs(), 'ltc2k': tam.ltc_pairs()}
    data = {s: make_rows(s, ps) for s, ps in pairs.items()}
    for s, ps in pairs.items():
        wj(v1 / 'pairs' / f'{s}.jsonl', ps)
        copy = [dict(r, system=r['system'].replace('mvc_v1', 'mvc_copy_latent')) for r in data[s]['mvc_v1']['m']]
        part = {'vctk2k': 't1', 'ltc2k': 't2'}[s]
        for metrics, ecapa, names_, more in ((xr / 'metrics', xr / 'ecapa', NEW, []),
                                             (mr / 'm' / part / 'metrics', mr / 'x2' / 'ecapa', OLD[:2], copy),
                                             (v1 / 'm' / 't4' / 'metrics', None, BASELINES, []),
                                             (v1 / 'm' / part / 'metrics', None, ('source_copy',), copy),
                                             (None, v1 / 'x2' / 'ecapa', (*BASELINES, 'source_copy'), [])):
            for d, k in ((metrics, 'm'), (ecapa, 'e')):
                if d:
                    wj(d / f'{s}_30.jsonl', [r for n in names_ for r in data[s][n][k]] + (more if k == 'm' else []))
                    wj(d / f'{s}_30_src.jsonl', [r for n in names_ for r in data[s][n][f'{k}_src']])
        for n in ALL:
            wj((xr if n in NEW else mr) / 'dnsmos' / f'{s}_30_{n}.jsonl', data[s][n]['d'])
    (v1 / 'pairs' / 'vctk2k_source_E.json').write_text(json.dumps({p['source_speaker']: {'paths': ['/e.flac']}
                                                                   for p in pairs['vctk2k']}))
    (xr / 'done').write_text(f'job 9100 2026-12-18 12:00:00 selection sha256 {ax.ax1.RECORD_SHA256}\n')
    relist(xr)
    t1 = tmp / 't1.json'
    t1.write_text(json.dumps({'script_sha256': ax.ax1.ANALYZE_MVC_SHA256, 'inputs': [
        {'path': str(p), 'sha256': sha(p)} for d in (mr, v1) for p in sorted(d.rglob('*.json*'))]}))
    argv = ['--xr', str(xr), '--mr', str(mr), '--v1', str(v1), '--t1', str(t1), '--out', str(tmp / 'X.md')]
    return xr, argv, pairs, data


@pytest.fixture(scope='module')
def analysed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('x7a')
    xr, argv, pairs, data = results(tmp)
    assert ax.main(argv) == 0
    return json.loads((tmp / 'X.json').read_text()), (tmp / 'X.md').read_text(), pairs, data, argv


COLUMN = {'sim': ('m', 'sim_wavlm'), 'utmos': ('m', 'utmos'), 'sim_src': ('m_src', 'sim_wavlm'), 'ecapa_sim': ('e', 'sim_ecapa'),
          'dnsmos_ovrl': ('d', 'OVRL'), 'dnsmos_p808': ('d', 'P808')}


def level(rows, pairs, q):
    if q == 'wer':
        return tx1.capped_wer({r['pair_id']: r for r in rows['m']}, {p['pair_id'] for p in pairs if p['wer_primary']})
    k, c = COLUMN[q]
    return np.mean([r[c] for r in rows[k]])


def test_levels_and_differences_recomputed(analysed):
    res, md, pairs, data, _ = analysed
    assert list(res['sets']) == list(SETS)
    for s in SETS:
        r, n_wer = res['sets'][s], sum(p['wer_primary'] for p in pairs[s])
        assert (n_wer < len(pairs[s])) == (s == 'vctk2k')                           # WER there only on part of the pairs
        want = {n: {q: level(data[s][n], pairs[s], q) for q in ('wer', *COLUMN)} for n in ALL}
        assert set(r['levels']) == set(ALL) and len(r['levels']) == 20
        for n, row in r['levels'].items():
            assert row['n_rows'] == len(pairs[s]) and row['fail'] == 0
            for q, v in want[n].items():
                assert row[q]['est'] == pytest.approx(v, abs=1e-9) and row[q]['lo'] <= row[q]['est'] <= row[q]['hi'], (s, n, q)
        cost = {f'{b}_e{k}': b for b in BASES for k in (32, 8)} | {'mvc_v1_q32': 'mvc_v1', 'mvc_v1_q8': 'mvc_v1'}
        against = {f'{b}_e{k}': f'mvc_v1_q{k}' for b in (*BASELINES, 'mvc_v1') for k in (32, 8)}
        assert set(r['cost']) == set(cost) and set(r['against']) == set(against)
        for key, which in (('cost', [(x, x, y) for x, y in cost.items()]), ('against', [(y, x, y) for y, x in against.items()])):
            for name, x, y in which:
                d = r[key][name]
                assert list(d) == ['wer', 'sim', 'utmos', 'ecapa_sim', 'dnsmos_ovrl', 'dnsmos_p808']
                for q, h in d.items():
                    assert h['est'] == pytest.approx(want[x][q] - want[y][q], abs=1e-9), (s, key, name, q)
                    assert (h['a'], h['b']) == pytest.approx((want[x][q], want[y][q]), abs=1e-9)
                    assert h['lo'] <= h['est'] <= h['hi'] and h['B'] == 10000 and h['n'] == (n_wer if q == 'wer' else len(pairs[s]))
                    assert h['mode'] == {'vctk2k': 'independent', 'ltc2k': 'linked'}[s]
                    assert not {'p', 'reject', 'p_holm'} & set(h)


def test_text_shows_every_number_and_no_decision(analysed):
    res, md, pairs, data, _ = analysed
    show = lambda h, d: f'{h["est"]:.{d}f} [{h["lo"]:.{d}f}, {h["hi"]:.{d}f}]'  # noqa: E731
    for s in SETS:
        part = md.split(f'## {s}, 30 s')[1].split('\n## ')[0]
        r = res['sets'][s]
        lines = {z.split(' | ')[0][2:]: z.strip('| ').split(' | ')[1:] for z in part.splitlines() if z.startswith('| ')}
        for n, row in r['levels'].items():
            assert lines[n] == [show(row[q], 2 if q == 'wer' else 3) for q in ('wer', 'sim', 'utmos', 'sim_src', 'ecapa_sim',
                                                                               'dnsmos_ovrl', 'dnsmos_p808')]
        for x, d in r['cost'].items():
            y = 'mvc_v1' if x.startswith('mvc_v1_q') else x.rsplit('_e', 1)[0]
            assert lines[f'{x} − {y}'] == [show(h, 2 if q == 'wer' else 3) for q, h in d.items()]
        for y, d in r['against'].items():
            assert lines[f'mvc_v1_q{y.rsplit("_e", 1)[1]} − {y}'] == [show(h, 2 if q == 'wer' else 3) for q, h in d.items()]
        assert sum(z.startswith(f'| {n} |') for n in ALL for z in part.splitlines()) == 20
        assert len([z for z in part.splitlines() if ' − ' in z and z.startswith('| ')]) == 24
        assert f'Pairs: {sum(p["wer_primary"] for p in pairs[s])} for WER, {len(pairs[s])} for the other measures.' in part
    assert 'Exploratory' in md and 'Descriptive only' in md
    assert not re.search(r'\bp [<=]|reject|non-inferior|significant', md)
    assert len(res['inputs']['x_mvc_7']) == 2 * (4 + 13) and len(res['inputs']['t1']) == 3 + 2 * (6 + 4 + 7)
    assert all(x['sha256'] in md for g in res['inputs'].values() for x in g)


def test_analysis_refusals(tmp_path, analysed):
    argv = analysed[4]
    with pytest.raises(SystemExit, match='an earlier output is never overwritten'):
        ax.main(argv)

    def run(edit):
        t = folder(tmp_path, str(len(list(tmp_path.iterdir()))))
        xr, a, _, _ = results(t)
        edit(xr, t)
        assert not (t / 'X.md').exists()
        return ax.main(a)

    def change(f, fn, listed=True):
        def edit(xr, _):
            wj(xr / f, fn(rj(xr / f)))
            if listed:
                relist(xr)
        return edit
    first = lambda **kw: lambda rs: [dict(rs[0], **kw), *rs[1:]]  # noqa: E731
    m, e = 'metrics/vctk2k_30.jsonl', 'ecapa/ltc2k_30.jsonl'
    for edit, msg in (
            (change(m, lambda rs: rs[1:]), 'vctk2k m knnvc_e32: .* rows for .* pairs, 0 failed'),
            (change(m, first(error='boom')), 'vctk2k m knnvc_e32: .* 1 failed'),
            (change(m, first(encoded_from='/other.wav')), 'vctk2k knnvc_e32: 1 rows are not 32 codebooks of the waveform'),
            (change(m, first(codebooks=8)), 'vctk2k knnvc_e32: 1 rows are not 32 codebooks of the waveform'),
            (change(m, lambda rs: rs + [dict(rs[0], system='faiss_e32')]), 'faiss_e32'),
            (change('metrics/ltc2k_30_src.jsonl', lambda rs: rs[1:]), 'ltc2k m knnvc_e32@src: no row on 1 of'),
            (change(e, lambda rs: rs[:-1]), 'ltc2k ecapa mvc_v1_q8: '),
            (change('dnsmos/ltc2k_30_mvc_v1_q8.jsonl', lambda rs: rs[1:], False), 'ltc2k dnsmos mvc_v1_q8: '),
            (change(m, lambda rs: rs[::-1], False), 'copy them again from ceai'),
            (lambda xr, t: (xr / 'done').unlink(), 'done missing: X-mvc-7 has not finished'),
            (lambda xr, t: (xr / 'dnsmos' / 'vctk2k_30_knnvc_e8.jsonl').unlink(), 'vctk2k_30_knnvc_e8.jsonl missing'),
            (lambda xr, t: wj(t / 'mr/dnsmos/ltc2k_30_seedvc.jsonl', rj(t / 'mr/dnsmos/ltc2k_30_seedvc.jsonl')[::-1]),
             'are not inputs of')):
        with pytest.raises(SystemExit, match=msg):
            run(edit)


# ── the T1 rows on this Mac ──────────────────────────────────

MR, V1R, T1_RESULTS = tx1.MR, tx1.V1, tx1.T1_RESULTS


@pytest.mark.skipif(not (MR / 'm' / 't2' / 'metrics' / 'ltc2k_30.jsonl').exists() or not T1_RESULTS.exists(),
                    reason='the T1 rows are not on this machine')
def test_real_rows_give_the_published_differences(tmp_path):
    """With every baseline's own rows as its rows after Mimi and mvc_v1's rows as those of mvc_v1_q8, mvc_v1_q8 - <b>_e8
    is T1's mvc_v1 - <b> (families S and NI, ECAPA and DNSMOS), <b>_e8 - <b> is 0, and mvc_v1_q32 - mvc_v1 is family Q."""
    xr, t1 = tmp_path / 'xr', json.loads(T1_RESULTS.read_text())
    of = {n: 'mvc_v1' if n == 'mvc_v1_q8' else n.rsplit('_e', 1)[0] for n in NEW}

    def relabel(path, kind=''):
        rows = {}
        for x in open(path):
            r = json.loads(x)
            if r['system'].split('@')[0] not in of.values():
                continue
            r = {k: v for k, v in r.items() if not k.startswith(('emb_', 'ref_emb_'))}
            rows.setdefault(r['system'].split('@')[0], []).append(r)
        out = []
        for n, b in of.items():
            for r in rows.get(b, []):
                q = dict(r, system=r['system'].replace(b, n, 1))
                if kind == 'm' and n != 'mvc_v1_q8':
                    q.update(encoded_from=dt.remote_path(r['wav']), codebooks=int(n.rsplit('_e', 1)[1]))
                out.append(q)
        return out
    for s in SETS:
        p = ax.ax1.PART[s]
        for k in ('', '_src'):
            wj(xr / 'metrics' / f'{s}_30{k}.jsonl', [r for d in (MR / 'm' / p, V1R / 'm' / 't4', V1R / 'm' / p)
                                                      for r in relabel(d / 'metrics' / f'{s}_30{k}.jsonl', 'm')])
            wj(xr / 'ecapa' / f'{s}_30{k}.jsonl', [r for d in (MR, V1R) for r in relabel(d / 'x2' / 'ecapa' / f'{s}_30{k}.jsonl')])
        for n, b in of.items():
            wj(xr / 'dnsmos' / f'{s}_30_{n}.jsonl', [dict(r, system=n) for r in rj(MR / 'dnsmos' / f'{s}_30_{b}.jsonl')])
    pairs = {s: ax.at.read_pairs(str(V1R / 'pairs' / f'{s}.jsonl')) for s in SETS}
    src_e = {k for k, v in json.loads((V1R / 'pairs' / 'vctk2k_source_E.json').read_text()).items() if v}
    R, _, tin = ax.load(str(xr), str(MR), str(V1R), pairs, src_e)
    ax.ax1.check_t1_inputs(str(T1_RESULTS), tin)
    assert ax.required(R) == []
    num = lambda h: [h[k] for k in ('est', 'lo', 'hi', 'a', 'b', 'n')]  # noqa: E731
    T = {(h['set'], h['quantity'], h['sys_a'], h['sys_b']): h for f in ('S', 'NI', 'Q') for h in t1['families'][f]['hypotheses']}
    T |= {(h['set'], 'ecapa_sim', h['sys_a'], h['sys_b']): h for h in t1['ecapa']['sim']}
    T |= {(h['set'], f'dnsmos_{h["field"].lower()}', h['sys_a'], h['sys_b']): h for h in t1['dnsmos']['comparisons']}
    seen = 0
    for s in SETS:
        for b in BASELINES:
            for q, h in ax.difference(R, s, 'mvc_v1_q8', f'{b}_e8').items():
                assert num(h) == num(T[s, q, 'mvc_v1', b]), (s, b, q)
                seen += 1
        for q, h in ax.difference(R, s, 'mvc_v1_q32', 'mvc_v1').items():
            if (s, q, 'mvc_v1_q32', 'mvc_v1') in T:
                assert num(h) == num(T[s, q, 'mvc_v1_q32', 'mvc_v1'])
                seen += 1
        assert all(h['est'] == h['lo'] == h['hi'] == 0 for h in ax.difference(R, s, 'facodec_e32', 'facodec').values())
    assert seen == 2 * (4 * 6 + 3)


# ── dnsmos_xmvc7.py ──────────────────────────────────────────

def test_dnsmos(tmp_path, monkeypatch):
    xr, _, pairs, _ = results(tmp_path)
    calls = []
    monkeypatch.setattr(dt, 'run_batch', lambda s, n, rows, a: calls.append((s, n, rows, a.mr)) or f'{s} {n}')
    monkeypatch.setattr(dt, 'MODEL_SHA256', {})
    argv, n_of = ['--xr', str(xr), '--models', str(tmp_path)], {s: len(p) for s, p in pairs.items()}
    with pytest.raises(SystemExit, match=f'{n_of["vctk2k"]} rows of knnvc_e32, not one on each of 2000 pairs'):
        d7.main(argv)
    assert d7.N_PAIRS == {'vctk2k': 2000, 'ltc2k': 1800}
    monkeypatch.setattr(d7, 'N_PAIRS', n_of)
    assert d7.main(argv) == 0
    assert [(s, n, len(r), m) for s, n, r, m in calls] == [(s, n, n_of[s], str(xr)) for s in SETS for n in NEW]
    for s, n, rows, _ in calls:
        assert {r['pair_id'] for r in rows} == {p['pair_id'] for p in pairs[s]}
        assert all(set(r) == {'pair_id', 'system', 'wav'} and r['system'] == n and r['wav'] == wav_of(s, n, r['pair_id']) for r in rows)
    f = xr / 'metrics' / 'ltc2k_30.jsonl'
    rows = rj(f)
    f.write_text(f.read_text() + '\n')
    with pytest.raises(SystemExit, match='copy it again'):
        d7.main(argv)
    for bad, msg in ((rows[1:], f'{n_of["ltc2k"] - 1} rows of knnvc_e32'), ([dict(rows[0], error='x'), *rows[1:]], 'with an error'),
                     ([rows[1], *rows[1:]], 'not one on each of'), ([*rows, dict(rows[0], system='mvc_v1')], 'a row of mvc_v1')):
        wj(f, bad)
        relist(xr)
        with pytest.raises(SystemExit, match=msg):
            d7.main(argv)
    (xr / 'done').write_text(f'job 1 selection sha256 {"0" * 64}\n')
    with pytest.raises(SystemExit, match='X-mvc-7 is not done'):
        d7.main(argv)
    assert len(calls) == 26
