#!/usr/bin/env python3
"""
X-mvc-6 (DEVIATIONS_mvc_v1.md, "X-mvc-6"): the training ablations of PLAN.md R3 on Dev, for job_xmvc6_train.slurm,
job_xmvc6.slurm, dnsmos_xmvc6.py and analyze_xmvc6.py. It reads no test set.

ARMS are three networks trained as mvc_v1's (R1) with one change each, up to step STOP = 100,000:
  clean   the content comes from the recording itself, not from a perturbed copy: its CB0 tokens and the Whisper features
          of the unperturbed audio;
  nospk   no CAM++ speaker vector: the voice comes from the prompt alone;
  small   the size of the pilot network (d 512, 8 layers, 8 heads) with R1's data and recipe.
They have R1's seed, so they see R1's batches in R1's order, and R1's learning rate at every step.

NETS are the networks that are scored: full, R1's own snapshot of that step; the three arms; seed1, the snapshot of that
step of X-mvc-4's network, which differs from full in the seed only; pilot, p6_V after its 60k steps. A run is named
<network>_<settings>: v1, the settings of mvc_v1.json; ng, the same without guidance (CFG 0, no SNG); v1_t1, those of
mvc_v1.json at temperature 1. RUNS lists the 15 runs, all on the 1,000 pairs of Dev at 30 s.

  code      the training and feature code has the sha256 of FREEZE_mvc_v1.sha256.
  mirror    for the arm clean: folders with R1's shards as links, without anything computed from perturbed audio, on a
            disk that has room for the features.
  features  fills them with the Whisper features of the recordings (whisper_feats.py with no perturbation), one part of
            the shards per process.
  features_check  every shard has its features, and they are aligned with those of the perturbed copy.
  args      prints train.py's command line: R1's settings with the arm's change.
  train     runs train.py on it and ends when the snapshot of step STOP is written; no earlier snapshot is kept.
  trained   the settings, the statistics, the logged steps and the batches of a finished arm against R1's; prints
            "snapshot sha256 <sha256>" last.
  setup     cfg/<run>.json, pairs_dev.jsonl, pairs_control.jsonl (the first 16 pairs of Dev-S100, for the reconversion
            control) and snapshots.sha256 in --out; a file already there must be identical.
  runs      prints the names of the runs.
  conv      every manifest has one row without error on each pair.
Every subcommand prints counts, paths, identities and training losses, never a metric value of a conversion, and exits
1 after its ERROR lines.
"""
import argparse
import json
import os
import re
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import t1_check as tc  # noqa: E402
import xmvc4_check as xc  # noqa: E402
import xmvc5_run as x5  # noqa: E402

STOP = 100_000
ARMS = {'clean': {'content': 'cb0'}, 'nospk': {'spk': 0}, 'small': {'d': 512, 'layers': 8, 'heads': 8}}
CODE = (*xc.CODE, 'whisper_feats.py', 'encode_perturbed.py', 'encode_mimi.py')
LINKS = ('.json', '.lat.npy', '.codes.npy', '.spk.npy')       # what train.py reads with --content cb0, but the features
FEATURES = '.pwhisper0.npy'
SAME = ('batch', 'seq', 'lr')                                 # logged values that depend on the data order and the step

ARMS_DIR = '/datastore/ceai/crt/mimi_vc/data_storage/mvc/xmvc6/runs'
SNAP = f'ema_{STOP:07d}.pt'
NETS = {  # network: folder, snapshot, sha256 as earlier Dev runs recorded it (None: the arms, and X-mvc-4's network)
    'full': (f'{x5.RUNS_DIR}/r1', SNAP, x5.NETS['m100'][2]),
    **{arm: (f'{ARMS_DIR}/{arm}', SNAP, None) for arm in ARMS},
    'seed1': (f'{x5.RUNS_DIR}/r1s1', SNAP, None),
    'pilot': (f'{x5.RUNS_DIR}/{x5.NETS["p60"][0]}', *x5.NETS['p60'][1:])}
SETTINGS = {'v1': {}, 'ng': {'cfg': 0.0, 'neg_src': 0.0}, 'v1_t1': {'temp': 1.0}}
TEMP_NETS = ('full', 'small', 'pilot')
RUNS = (*(f'{n}_{s}' for n in NETS for s in ('v1', 'ng')), *(f'{n}_v1_t1' for n in TEMP_NETS))
N_PAIRS, N_CONTROL = 1000, 16


def run_cfg(v1, name):
    """The cfg of a run: mvc_v1.json with the network's snapshot and the changes of the settings."""
    net, settings = name.split('_', 1)
    new = dict(SETTINGS[settings], run_dir=NETS[net][0], ckpt=NETS[net][1])
    unknown = set(new) - set(v1)
    if unknown:
        raise ValueError(f'mvc_v1.json has no {sorted(unknown)}')
    return dict(v1, **new)


# ── the arms ─────────────────────────────────────────────────

def code(freeze, code_dir, P):
    want = xc.frozen(freeze)
    for f in CODE:
        path = os.path.join(code_dir, f)
        got = tc.sha256_file(path) if os.path.isfile(path) else 'no file'
        if got != want.get(f'mvc/{f}'):
            P(f'{path}: {got}, frozen {want.get(f"mvc/{f}")}')
    if not P:
        print(f'code: {", ".join(CODE)} as frozen', flush=True)


def changes(arm, r1, mimi):
    """The settings of an arm that differ from R1's args.json, without --out."""
    new = dict(ARMS[arm])
    if arm == 'clean':
        for k in ('train_dirs', 'val_dirs'):
            new[k] = ','.join(os.path.join(mimi, os.path.basename(d)) for d in r1[k].split(','))
    return new


def shards(d):
    return sorted(os.path.join(d, f)[:-5] for f in os.listdir(d) if re.fullmatch(r'shard_\d+\.json', f))


def mirror(r1, mimi, P, usage=shutil.disk_usage):
    """mimi/<subset>/ with links to the files of R1's shards that LINKS names. Its disk must have room for the features that
    are not there yet, which are as large as those of the perturbed copies."""
    n = need = 0
    for d in (r1['train_dirs'] + ',' + r1['val_dirs']).split(','):
        out = os.path.join(mimi, os.path.basename(d))
        os.makedirs(out, exist_ok=True)
        for base in shards(d):
            for s in LINKS:
                link = os.path.join(out, os.path.basename(base) + s)
                if not os.path.lexists(link):
                    os.symlink(base + s, link)
            if not os.path.isfile(os.path.join(out, os.path.basename(base) + FEATURES)):
                need += os.path.getsize(base + FEATURES)
            n += 1
    free = usage(mimi).free
    if free < 1.1 * need:
        P(f'{mimi}: {free / 2**30:.1f} GiB free, the features need {need / 2**30:.1f}')
    print(f'mirror {mimi}: {n} shards', flush=True)


def mirrored(mimi):
    """[(shard in the mirror, R1's shard)]"""
    return [(b, os.path.realpath(b + '.json')[:-5]) for d in sorted(os.listdir(mimi)) for b in shards(os.path.join(mimi, d))]


def unchanged(w, sr, rng):
    """whisper_feats.feats_shard's perturb_fn for the arm clean."""
    return w


def features(mimi, raw, part, parts, wf=None, **kw):
    import whisper_feats as wh
    wf = wf or wh.WhisperFeat('cuda')
    for base, _ in mirrored(mimi)[part::parts]:
        new = wh.feats_shard(wf, base, raw, 1, 0, perturb_fn=unchanged, log=lambda m: None, **kw)
        print(f'{base}: Whisper features of the recordings {"written" if new else "were there"}', flush=True)


def features_check(mimi, P, n=2000, shift=5):
    """Per shard: one row of features per stored frame; and on a block of n frames in the middle they are nearer to the
    features of the perturbed copy at the same frame than at any other frame up to shift before or after it, but not equal
    to them (a value that is not finite fails this)."""
    ratio = []
    for base, orig in mirrored(mimi):
        if not os.path.isfile(base + FEATURES):
            P(f'{base}{FEATURES} missing')
            continue
        new, old = (np.load(b + FEATURES, mmap_mode='r') for b in (base, orig))
        if new.shape != old.shape or new.dtype != old.dtype:
            P(f'{base}{FEATURES}: {new.shape} {new.dtype}, the perturbed copy has {old.shape} {old.dtype}')
            continue
        a = max(0, (len(new) - n) // 2 - shift)
        x, y = (np.asarray(v[a:a + n + 2 * shift], np.float64) for v in (new, old))
        m = len(x) - 2 * shift
        d = {s: float(((x[shift:shift + m] - y[shift + s:shift + s + m]) ** 2).mean()) for s in range(-shift, shift + 1)}
        here, best = d.pop(0), min(d, key=d.get)
        if not 0 < here < d[best]:
            P(f'{base}{FEATURES}: distance {here:.3g} to the perturbed copy at the same frame, {d[best]:.3g} at {best:+d} '
              f'frames')
            continue
        ratio.append(here / d[best])
    if not P:
        print(f'features: {len(ratio)} shards; distance to the perturbed copy at the same frame over the smallest at '
              f'another, up to {shift} away: at most {max(ratio):.2f}', flush=True)


def history(run_dir):
    """({step: logged row}, the number of times the run was resumed) of a train.log. `hours` counts from the start of the
    process, so it falls where a run goes on from last.pt, also when no step is logged twice."""
    path = os.path.join(run_dir, 'train.log')
    h = [r['hours'] for r in tc.read_jsonl(path) if 'loss' in r]
    return xc.by_step(path)[0], sum(b < a for a, b in zip(h, h[1:]))


class Reached(Exception):
    """The snapshot of step STOP is on disk."""


def run_train(argv, r1_dir, stop=STOP):
    """train.py's main with three additions that leave the training as it is. It ends when the snapshot of step `stop` is on
    disk, while --steps stays R1's, since the learning rate follows from it. The snapshots before that step are not
    written: nothing uses them, and the disk is nearly full. And a run from step 0 ends with an error at the first logged
    step whose batch or learning rate is not R1's."""
    import train
    a = train.parse(argv)
    ref, _ = history(r1_dir)
    fresh, save = not os.path.exists(os.path.join(a.out, 'last.pt')), train.save_atomic

    def log(m):
        print(m, flush=True)
        r = json.loads(m) if fresh and m.startswith('{') else {}
        if 'loss' in r and any(r[k] != ref[r['step']][k] for k in SAME):
            raise SystemExit(f'ERROR: step {r["step"]}: {[r[k] for k in SAME]}, R1 {[ref[r["step"]][k] for k in SAME]} '
                             f'({", ".join(SAME)})')

    def save_and_stop(obj, path):
        m = re.search(r'ema_(\d+)\.pt$', str(path))
        if m and int(m[1]) < stop:
            return
        save(obj, path)
        if m:
            raise Reached

    train.save_atomic = save_and_stop
    try:
        mio = None
        if a.device == 'cuda' and a.n_samples:
            import mimi_io
            mio = mimi_io.MimiIO('cuda')
        train.train(a, mio, log=log)
    except Reached:
        print(f'training ends: the snapshot of step {stop} is written', flush=True)
    finally:
        train.save_atomic = save


def trained(arm, run_dir, r1, r1_dir, mimi, P, stop=STOP):
    want = {**xc.OFF, **r1, **changes(arm, r1, mimi), 'out': run_dir}
    got = json.load(open(os.path.join(run_dir, 'args.json')))
    if got != want:
        P(f'{run_dir}/args.json: {sorted(k for k in set(got) | set(want) if got.get(k, "?") != want.get(k, "?"))} are not '
          f"as the arm {arm} has them")
    (rows, resumed), (ref, _) = history(run_dir), history(r1_dir)
    if sorted(rows) != list(range(r1['log_every'], stop + 1, r1['log_every'])):
        P(f'{run_dir}/train.log has {len(rows)} logged steps up to {max(rows, default=0)}, not every {r1["log_every"]}th '
          f'up to {stop}')
        return
    other = [s for s in rows if any(rows[s][k] != ref[s][k] for k in SAME)]
    if other and not resumed:
        P(f'{len(other)} logged steps have another batch or learning rate than R1 (first {other[0]})')
    x, y = (np.load(os.path.join(d, 'stats.npz')) for d in (run_dir, r1_dir))
    if set(x.files) != set(y.files) or not all(np.array_equal(x[k], y[k]) for k in x.files):
        P(f'{run_dir}/stats.npz does not hold the statistics of R1')
    snap = os.path.join(run_dir, f'ema_{stop:07d}.pt')
    if not os.path.isfile(snap):
        P(f'{snap} missing')
    if P:
        return
    print(f'trained: {arm}, {stop} steps, resumed {resumed} times, R1\'s batch and learning rate at {len(rows) - len(other)} of '
          f'{len(rows)} logged steps, last training loss {rows[stop]["loss"]:.4f}: {snap}')
    print(f'snapshot sha256 {tc.sha256_file(snap)}', flush=True)


# ── setup and checks of the evaluation ───────────────────────

def setup(src, pairs, ids, out, P, sha=tc.sha256_file):
    v1 = json.load(open(src))
    for n in RUNS:
        x5.write_same(os.path.join(out, 'cfg', f'{n}.json'), json.dumps(run_cfg(v1, n)) + '\n', P)
    rows = [x for x in open(pairs) if x.strip()]
    if len(rows) != N_PAIRS or len({json.loads(x)['pair_id'] for x in rows}) != N_PAIRS:
        P(f'{pairs} has {len(rows)} rows, not one for each of {N_PAIRS} pairs')
    x5.write_same(os.path.join(out, 'pairs_dev.jsonl'), ''.join(rows), P)
    s100 = {x.strip() for x in open(ids)}
    control = [x for x in rows if json.loads(x)['pair_id'] in s100][:N_CONTROL]
    x5.write_same(os.path.join(out, 'pairs_control.jsonl'), ''.join(control), P)
    lines = []
    for n, (run, ckpt, known) in NETS.items():
        got = sha(f'{run}/{ckpt}')
        if n in ARMS:
            known = open(os.path.join(out, f'{n}.done')).read().split()[-1]
        if known and got != known:
            P(f'{run}/{ckpt} has sha256 {got}, not {known} as {"its training job" if n in ARMS else "October"} recorded')
        lines.append(f'{got}  {run}/{ckpt}\n')
    x5.write_same(os.path.join(out, 'snapshots.sha256'), ''.join(lines), P)
    print(f'setup {out}: {len(RUNS)} runs, {len(rows)} pairs, {len(lines)} snapshots', flush=True)


def conv(conv_dir, pairs, P):
    ids = sorted(json.loads(x)['pair_id'] for x in open(pairs) if x.strip())
    for n in RUNS:
        path = x5.manifest(conv_dir, n)
        rows = tc.read_jsonl(path) if os.path.isfile(path) else []
        ok = [r for r in rows if 'error' not in r and r.get('system') == n and os.path.isfile(r['wav'])]
        if sorted(r['pair_id'] for r in ok) != ids or len(rows) != len(ids) or len({r['conv_cfg_sha'] for r in ok}) > 1:
            P(f'{path}: {len(ok)} good rows of {len(rows)}; expected one on each of {len(ids)} pairs under one cfg')
    print(f'conv: {len(RUNS)} runs of {len(ids)} pairs', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def command(name, *opts):
        s = sub.add_parser(name)
        for o in opts:
            s.add_argument(f'--{o}', required=True, type=int if o in ('part', 'parts') else str,
                           choices=sorted(ARMS) if o == 'arm' else None)
        return s
    command('code', 'freeze', 'code_dir')
    command('mirror', 'r1', 'freeze', 'mimi')
    command('features', 'mimi', 'raw', 'part', 'parts')
    command('features_check', 'mimi')
    command('args', 'arm', 'r1', 'freeze', 'mimi', 'out')
    command('train', 'ref').add_argument('args', nargs=argparse.REMAINDER)
    command('trained', 'arm', 'r1', 'freeze', 'mimi', 'run_dir')
    command('setup', 'src', 'pairs', 'ids', 'out')
    command('runs')
    command('conv', 'conv_dir', 'pairs')
    a = ap.parse_args(argv)
    P = tc.Problems()
    r1 = xc.r1_args(os.path.join(a.r1, 'args.json'), a.freeze, P) if 'r1' in a else None
    if a.cmd == 'code':
        code(a.freeze, a.code_dir, P)
    elif a.cmd == 'mirror' and r1:
        mirror(r1, a.mimi, P)
    elif a.cmd == 'features':
        features(a.mimi, a.raw, a.part, a.parts)
    elif a.cmd == 'features_check':
        features_check(a.mimi, P)
    elif a.cmd == 'args' and r1:
        import train
        try:
            print(' '.join(xc.command(r1, train.parse, **changes(a.arm, r1, a.mimi), out=a.out)), flush=True)
        except ValueError as e:
            P(str(e))
    elif a.cmd == 'train':
        run_train(a.args[a.args[0] == '--':], a.ref)
    elif a.cmd == 'trained' and r1:
        trained(a.arm, a.run_dir, r1, a.r1, a.mimi, P)
    elif a.cmd == 'setup':
        setup(a.src, a.pairs, a.ids, a.out, P)
    elif a.cmd == 'runs':
        print(' '.join(RUNS))
    elif a.cmd == 'conv':
        conv(a.conv_dir, a.pairs, P)
    for p in P:
        print(f'ERROR: {p}', file=sys.stderr if a.cmd == 'args' else sys.stdout, flush=True)
    return 1 if P else 0


if __name__ == '__main__':
    sys.exit(main())
