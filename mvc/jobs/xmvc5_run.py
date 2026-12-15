#!/usr/bin/env python3
"""
X-mvc-5 (DEVIATIONS_mvc_v1.md, "X-mvc-5"): the runs of the Dev-only experiment on the start noise and on relax, for
job_xmvc5.slurm, dnsmos_xmvc5.py and analyze_xmvc5.py. It reads no test set.

SCORED lists the 40 runs of the experiment; RUNS is the table of the 33 that differ in the cfg only. A run is named
<network>_<settings>_<variant>:
  network   p60, the pilot network (p6_V after its 60k steps); m20, m60, m100, m150, m200, mvc_v1's network (R1) after
            20k to 200k steps;
  settings  v1, those of mvc_v1.json; pl, those under which the pilot's temperature was compared (CFG 0.7, no SNG, no
            relax), with every other key of mvc_v1.json;
  variant   t0, t02, t04, t06, t08, t1, the temperature of the start noise; t0_norelax; n1 to n32, the number of Euler
            steps at temperature 0; nospk, the speaker vectors set to zero at temperature 0; mean2, mean4, mean8, the
            average of the first 2, 4 or 8 of eight samples at temperature 1 that differ in the seed only.
m200_v1_t0 is mvc_v1 itself. The plain runs use the frozen run_mvc.py; nospk and the averages need the two adapters
below, which change one method of the frozen vc_adapter.MimiVC each.

  setup    <out>/cfg/<run>.json for every run, from the record's mvc_v1.json; <out>/pairs_s100.jsonl, the rows of Dev-S100
           in the order of dev.jsonl; <out>/snapshots.sha256. A file already there must be identical.
  plain    prints the names of the plain runs; scored, of all runs that are scored; stored, one line "<run> <tag>/<name>"
           per run that repeats an earlier Dev run.
  nospk    converts with the speaker vectors set to zero, through run_mvc.run.
  samples  draws eight samples per pair at temperature 1 and at temperature 0 for one <network>_<settings>, decodes the
           average of the first 1, 2, 4 and 8 at temperature 1 and the first one at temperature 0, all through
           run_mvc.run, and writes <network>_<settings>.json (latent_stats per pair) and the latents themselves (.npz).
           The averages of one sample repeat the runs t1 and t0: that is the check of this code.
  same     the audio of the pairs of one manifest against another one; appends the counts to --log.
  conv     every scored manifest has one row without error on each pair.
Every subcommand prints counts and paths, never a metric value, and exits 1 after its ERROR lines.
"""
import argparse
import hashlib
import json
import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import t1_check as tc  # noqa: E402
import xmvc2_check as x2c  # noqa: E402

RUNS_DIR = '/datastore/ceai/crt/mimi_vc/data_storage/mvc/runs'
NETS = {  # network: run folder, snapshot, sha256 as earlier Dev runs recorded it (None: never converted with before)
    'p60': ('p6_V', 'ema_last.pt', 'e93839e824b49925bc6164ce6ca8d99c3924795bc763fbe4e027549beaae96b5'),
    'm20': ('r1', 'ema_0020000.pt', None),
    'm60': ('r1', 'ema_0060000.pt', '1c667764483c44e70deedce3aa49ee0b66a5427fab86e38f7e662d31e27474e4'),
    'm100': ('r1', 'ema_0100000.pt', '2aa3000328f6c60d0c01f85e4ef80cb32559187b5ca185ab18b88f57d8a45a7f'),
    'm150': ('r1', 'ema_0150000.pt', '85d48dc7ba46839da8f058e365cbd32e3cb88feda5104fcb1afc14a623dacc42'),
    'm200': ('r1', 'ema_0200000.pt', 'f82d70cc9a6a66e842afe52bcb76cf10840c2bb0df77d159a49b27d026f1920b')}
SETTINGS = {'v1': {}, 'pl': {'cfg': 0.7, 'neg_src': 0.0, 'relax': 0.0}}
PL_NETS = ('p60', 'm60', 'm200')
TEMPS = {'t02': 0.2, 't04': 0.4, 't06': 0.6, 't08': 0.8}
STEPS = (1, 2, 4, 8, 32)
K = 8                                  # samples per pair and temperature
KS = (1, 2, 4, 8)                      # averages that are decoded
MEANS = ('p60_pl', 'm200_v1')          # where the effect was largest, and the tested system
N_PAIRS = 100
BUDGET = '30'
STORED = {  # run: the earlier Dev run with the same settings, converted in October (dev_eval/<tag>/<name>)
    'm200_v1_t0': 'r2_1/r2_1_c1_w1', 'm100_v1_t0': 'e4/r1k100_w1_ns1.0', 'm150_v1_t0': 'e5/r1k150_w1_ns1.0',
    'p60_pl_t1': 'p6sweep/V_base', 'p60_pl_t0': 'p8/T0_w0.7'}


def _runs():
    """{run: (network, settings, the further changes of mvc_v1.json)} for the runs that differ in the cfg only."""
    R = {}
    for n in NETS:
        R[f'{n}_v1_t0'] = (n, 'v1', {})
        R[f'{n}_v1_t1'] = (n, 'v1', {'temp': 1.0})
        R[f'{n}_v1_t0_norelax'] = (n, 'v1', {'relax': 0.0})
    for n in PL_NETS:
        R[f'{n}_pl_t0'] = (n, 'pl', {})
        R[f'{n}_pl_t1'] = (n, 'pl', {'temp': 1.0})
    for k, t in TEMPS.items():
        R[f'm200_v1_{k}'] = ('m200', 'v1', {'temp': t})
    for s in STEPS:
        R[f'm200_v1_n{s}'] = ('m200', 'v1', {'steps': s})
    return R


RUNS = _runs()
NOSPK = 'm200_v1_nospk'
SCORED = (*RUNS, NOSPK, *(f'{m}_mean{k}' for m in MEANS for k in KS if k > 1))


def run_cfg(v1, name):
    """The cfg of a run: mvc_v1.json with the run's snapshot and changes. nospk and the averages have the cfg of their
    base run (t0, t1); the adapters below do the rest."""
    base = name
    if name == NOSPK:
        base = 'm200_v1_t0'
    elif '_mean' in name:
        base = name.split('_mean')[0] + '_t1'
    net, settings, more = RUNS[base]
    run, ckpt, _ = NETS[net]
    new = dict(SETTINGS[settings], **more, run_dir=f'{RUNS_DIR}/{run}', ckpt=ckpt)
    unknown = set(new) - set(v1)
    if unknown:
        raise ValueError(f'mvc_v1.json has no {sorted(unknown)}')
    return dict(v1, **new)


# ── the two adapters ─────────────────────────────────────────

def no_spk(base):
    """base with every speaker vector set to zero, the reference's and, for SNG, the source's: what the network got in
    training when the vector was dropped (model.flow_loss)."""
    class NoSpk(base):
        def spk_vector(self, r, v1=True):
            v = super().spk_vector(r, v1)
            return None if v is None else np.zeros_like(v)

        def describe(self):
            d = super().describe()
            return dict(d, settings=dict(d['settings'], spk_vector='zero'))
    return NoSpk


def samples(base):
    """base whose output is the average of the latents of the first k of K samples. The harness seeds each pair; the K
    seeds are the next K draws of that generator, so the first sample is the plain run's. The samples are averaged as
    the sampler gives them; relax, if the cfg has it, follows the average, as it follows a single sample."""
    class Samples(base):
        def __init__(self):
            super().__init__()
            self.k, self.bank = 1, {}

        def convert_latent(self, s, ref):
            key = tuple(hashlib.sha256(np.asarray(v, dtype=np.float32).tobytes()).hexdigest() for v in (s, ref))
            relax = self.cfg['relax']
            if key not in self.bank:
                self.cfg['relax'] = 0.0
                try:
                    x = np.stack([base.convert_latent(self, s, ref) for _ in range(K)])
                finally:
                    self.cfg['relax'] = relax
                self.bank[key] = (x, np.asarray(self.io.encode(np.asarray(s, dtype=np.float32))[0]))
            x = self.bank[key][0][:self.k].mean(0)
            return self.io.relax(x, relax, self.cfg['relax_k']) if relax > 0 else x

        def describe(self):
            d = super().describe()
            return dict(d, settings=dict(d['settings'], samples=K, average_of_first=self.k))
    return Samples


def latent_stats(x, y, src, mean, std, smoothness):
    """Of one pair: x, y [K, T, D], its samples at temperature 1 and 0, and src, the natural latent of the source, all
    standardised with the network's statistics. Means over frames and dimensions:
      var_t1, var_t0   variance between the samples (K - 1 in the denominator);
      dist2            squared distance between the expected outputs at the two temperatures. The samples of one index
                       share their seed, so the averages come from different halves: E |mean(x_a) - mean(y_b)|^2 is the
                       squared distance plus var_t1 / h + var_t0 / h for halves of h samples;
      time_*           variance over time, of the natural source latent, of a single sample at each temperature and of
                       the average of the K samples at temperature 1;
      smooth_*         model.smoothness of the same four (about 1 for white noise, low for slowly varying latents)."""
    x, y, src = ((np.asarray(v, np.float64) - mean) / std for v in (x, y, src))
    n, h = len(x), len(x) // 2
    if x.shape != y.shape or n != 2 * h:
        raise ValueError(f'samples of shapes {x.shape} and {y.shape}')
    v1, v0 = float(x.var(0, ddof=1).mean()), float(y.var(0, ddof=1).mean())
    d = [float(((x[a].mean(0) - y[b].mean(0)) ** 2).mean())
         for a, b in ((slice(0, h), slice(h, n)), (slice(h, n), slice(0, h)))]
    over_time = lambda z: float(z.var(0).mean())  # noqa: E731
    m = x.mean(0)
    return dict(frames=int(x.shape[1]), var_t1=v1, var_t0=v0, dist2=sum(d) / 2 - (v1 + v0) / h,
                time_src=over_time(src), time_t1=float(np.mean([over_time(z) for z in x])),
                time_t0=float(np.mean([over_time(z) for z in y])), time_mean=over_time(m),
                smooth_src=smoothness(src), smooth_t1=float(np.mean([smoothness(z) for z in x])),
                smooth_t0=float(np.mean([smoothness(z) for z in y])), smooth_mean=smoothness(m))


# ── setup and checks ─────────────────────────────────────────

def write_same(path, text, P):
    """Writes text, or checks that the file there already holds it."""
    if os.path.exists(path):
        if open(path).read() != text:
            P(f'{path} exists and differs from what this job would write')
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def setup(src, pairs, ids, out, P, sha=tc.sha256_file):
    v1 = json.load(open(src))
    for n in SCORED:
        write_same(os.path.join(out, 'cfg', f'{n}.json'), json.dumps(run_cfg(v1, n)) + '\n', P)
    if run_cfg(v1, 'm200_v1_t0') != v1:
        P(f'm200_v1_t0 is not {src}')
    want = {x.strip() for x in open(ids) if x.strip()}
    rows = [x for x in open(pairs) if x.strip() and json.loads(x)['pair_id'] in want]
    if len(want) != N_PAIRS or len(rows) != N_PAIRS:
        P(f'{ids} names {len(want)} pairs, {pairs} has {len(rows)} of them; expected {N_PAIRS}')
        return
    write_same(os.path.join(out, 'pairs_s100.jsonl'), ''.join(rows), P)
    lines = []
    for n, (run, ckpt, known) in NETS.items():
        path = f'{RUNS_DIR}/{run}/{ckpt}'
        got = sha(path)
        if known and got != known:
            P(f'{path} has sha256 {got}, not {known} as in October')
        lines.append(f'{got}  {path}\n')
    write_same(os.path.join(out, 'snapshots.sha256'), ''.join(lines), P)
    print(f'setup {out}: {len(SCORED)} runs, {len(rows)} pairs, {len(lines)} snapshots', flush=True)


def same(new, ref, n, min_snr, log, P):
    """The audio of the n pairs of manifest new against ref's. min_snr None: nothing is refused, the counts are kept."""
    N = tc.read_jsonl(new) if os.path.isfile(new) else []
    R = {r['pair_id']: r for r in tc.read_jsonl(ref)} if os.path.isfile(ref) else {}
    if len({r.get('pair_id') for r in N}) != n or len(N) != n:
        P(f'{new}: {len(N)} rows, not one on each of {n} pairs')
    equal, snr, bad = 0, [], []
    for r in N:
        q = R.get(r.get('pair_id')) or {'error': 'no row'}
        try:
            if 'error' in r or 'error' in q:
                raise ValueError(r.get('error') or q['error'])
            (sr, x), (sr_ref, y) = x2c.read_wav(r['wav']), x2c.read_wav(q['wav'])
            if (sr, len(x)) != (sr_ref, len(y)):
                raise ValueError(f'{len(x)} samples at {sr} Hz against {len(y)} at {sr_ref}')
        except (OSError, EOFError, KeyError, ValueError, wave.Error) as e:
            bad.append(f'{r.get("pair_id")}: {type(e).__name__}: {e}')
            continue
        if x == y:
            equal += 1
        else:
            snr.append(x2c.snr_db(x, y))
    if bad:
        P(f'{len(bad)} pairs cannot be compared with {ref} (e.g. {bad[0]})')
    low = 0 if min_snr is None else sum(not v >= min_snr for v in snr)
    if low:
        P(f'{low} of {len(N)} pairs differ from {ref} by more than {min_snr:g} dB below the signal')
    rec = dict(new=new, ref=ref, pairs=len(N), identical=equal, min_snr_db=round(min(snr), 1) if snr else None)
    if log:
        with open(log, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    print(f'same: {new} against {ref}: identical audio on {equal} of {len(N)} pairs'
          + (f', smallest SNR of the others {min(snr):.1f} dB' if snr else ''), flush=True)


def manifest(conv_dir, name):
    return os.path.join(conv_dir, 'dev', BUDGET, name, 'manifest.jsonl')


def conv(conv_dir, pairs, P):
    ids = [json.loads(x)['pair_id'] for x in open(pairs) if x.strip()]
    for n in SCORED:
        path = manifest(conv_dir, n)
        rows = tc.read_jsonl(path) if os.path.isfile(path) else []
        ok = [r for r in rows if 'error' not in r and r.get('system') == n and os.path.isfile(r['wav'])]
        if sorted(r['pair_id'] for r in ok) != sorted(ids) or len(rows) != len(ids) \
                or len({r['conv_cfg_sha'] for r in ok}) > 1:
            P(f'{path}: {len(ok)} good rows of {len(rows)}; expected one on each of {len(ids)} pairs under one cfg')
    print(f'conv: {len(SCORED)} runs of {len(ids)} pairs', flush=True)


# ── conversion ───────────────────────────────────────────────

def adapter_base(journal):
    """The frozen adapter, imported as run_mvc.main does: the journal folder first on sys.path."""
    sys.path.insert(0, journal)
    import vc_adapter
    return vc_adapter.MimiVC


def convert(adapter, name, journal, pairs, out_dir):
    """run_mvc.main for an adapter that is loaded already. Returns the number of errors."""
    import run_baselines as rb
    import run_conversions as rc
    import run_mvc
    a = run_mvc.parse(['--journal', journal, '--pairs', pairs, '--set', 'dev', '--budget', BUDGET, '--name', name,
                       '--out_dir', out_dir])
    return run_mvc.run(a, adapter, rb, rc, log=lambda m: print(m, flush=True))


def run_nospk(a, P):
    ad = no_spk(adapter_base(a.journal))()
    ad.load('cuda', **json.load(open(os.path.join(a.cfg_dir, f'{NOSPK}.json'))))
    if convert(ad, NOSPK, a.journal, a.pairs, a.out_dir):
        P(f'{NOSPK}: conversion errors')


def run_samples(a, P):
    base = adapter_base(a.journal)
    from model import smoothness
    ids = [json.loads(x)['pair_id'] for x in open(a.pairs) if x.strip()]
    if os.path.exists(os.path.join(a.stats_dir, f'{a.base}.json')):
        P(f'{a.stats_dir}/{a.base}.json exists')
        return
    bank = {}
    for t, ks in (('t1', KS), ('t0', (1,))):
        ad = samples(base)()
        ad.load('cuda', **json.load(open(os.path.join(a.cfg_dir, f'{a.base}_{t}.json'))))
        for k in ks:
            ad.k = k
            name = f'{a.base}_mean{k}' if t == 't1' else f'{a.base}_first_t0'
            if convert(ad, name, a.journal, a.pairs, a.out_dir):
                P(f'{name}: conversion errors')
        if len(ad.bank) != len(ids):
            P(f'{a.base} {t}: samples of {len(ad.bank)} pairs, not {len(ids)}: a folder of an earlier attempt was used')
        bank[t] = list(ad.bank.values())                 # in the order of the pairs: run_mvc.run converts them in order
    if P:
        return
    out = [dict(pair_id=p, **latent_stats(x, y, src, ad.mean, ad.std, smoothness))
           for p, (x, src), (y, _) in zip(ids, bank['t1'], bank['t0'])]
    os.makedirs(a.stats_dir, exist_ok=True)
    np.savez(os.path.join(a.stats_dir, f'{a.base}.npz'),
             **{f'{k}_{i}': v.astype(np.float32) for i, ((x, src), (y, _)) in enumerate(zip(bank['t1'], bank['t0']))
                for k, v in (('t1', x), ('t0', y), ('src', src))})
    write_same(os.path.join(a.stats_dir, f'{a.base}.json'),
               json.dumps(dict(base=a.base, samples=K, step=ad.step, pairs=out), indent=0) + '\n', P)
    print(f'samples {a.base}: {len(out)} pairs, {K} samples at each of two temperatures', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('setup')
    s.add_argument('--src', required=True, help="the record's mvc_v1.json")
    s.add_argument('--pairs', required=True, help='dev.jsonl')
    s.add_argument('--ids', required=True, help='dev_s100.txt')
    s.add_argument('--out', required=True)
    for c in ('plain', 'scored', 'stored'):
        sub.add_parser(c)
    for c in ('nospk', 'samples'):
        s = sub.add_parser(c)
        s.add_argument('--journal', required=True)
        s.add_argument('--pairs', required=True)
        s.add_argument('--cfg_dir', required=True)
        s.add_argument('--out_dir', required=True)
        if c == 'samples':
            s.add_argument('--base', required=True, choices=MEANS)
            s.add_argument('--stats_dir', required=True)
    s = sub.add_parser('same')
    s.add_argument('--new', required=True)
    s.add_argument('--ref', required=True)
    s.add_argument('--n', type=int, default=N_PAIRS)
    s.add_argument('--min_snr', type=float, default=None)
    s.add_argument('--log', default='')
    s = sub.add_parser('conv')
    s.add_argument('--conv_dir', required=True)
    s.add_argument('--pairs', required=True)
    a = ap.parse_args(argv)
    P = tc.Problems()
    if a.cmd == 'setup':
        setup(a.src, a.pairs, a.ids, a.out, P)
    elif a.cmd in ('plain', 'scored'):
        print(' '.join(RUNS if a.cmd == 'plain' else SCORED))
    elif a.cmd == 'stored':
        print('\n'.join(f'{n} {old}' for n, old in STORED.items()))
    elif a.cmd == 'nospk':
        run_nospk(a, P)
    elif a.cmd == 'samples':
        run_samples(a, P)
    elif a.cmd == 'same':
        same(a.new, a.ref, a.n, a.min_snr, a.log, P)
    elif a.cmd == 'conv':
        conv(a.conv_dir, a.pairs, P)
    for p in P:
        print(f'ERROR: {p}', flush=True)
    return 1 if P else 0


if __name__ == '__main__':
    sys.exit(main())
