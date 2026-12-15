#!/usr/bin/env python3
"""
Checks of the X-mvc-4 jobs (DEVIATIONS_mvc_v1.md, "X-mvc-4"; mvc/ANALYSIS_PLAN_mvc_v1.md §9 on later test-set runs):
R1's recipe trained once more with seed 1 (job_xmvc4_train.slurm), and that network on VCTK-2k and LTC-2k at 30 s with
mvc_v1's frozen inference settings (job_xmvc4.slurm). The manifests and the copy list are checked by xmvc1_check.py.
Every subcommand prints counts, paths, identities and training losses, never a metric value of a conversion, and exits
1 after its ERROR lines.

  code      the training code at --code_dir has the sha256 of FREEZE_mvc_v1.sha256 (CODE).
  args      prints train.py's command line for R1's settings with --seed, --out and, for the control, --steps changed.
            R1's args.json must be the frozen one, and train.py must read the line back as exactly those settings; an
            option train.py has gained since R1 started keeps the value that switches it off (OFF).
  repeat    the training control: the current code with R1's settings and seed 0 for a few hundred steps, against R1's
            log and statistics. Same batches and learning rate at every logged step, loss within --tol, and the same
            mean and standard deviation of the latents.
  trained   the second run: its args.json is R1's with only seed and out changed, its log ends at --steps, and the
            snapshot of that step exists; prints "snapshot sha256 <sha256>" last. A log that restarts (a job resumed
            from last.pt) is counted, not refused.
  cfg       the record's mvc_v1.json with only run_dir changed, at --out; a file already there must be identical.
  snapshot  the two files run_mvc.py loads from run_dir, the snapshot (as --train_done names it) and the run's own
            stats.npz, in sha256sum format at --out; a file already there must be identical.
"""
import argparse
import json
import os
import re
import sys

import t1_check as tc

CODE = ('train.py', 'model.py', 'data.py', 'mimi_io.py')
OFF = {'init_ckpt': '', 'null_noise_prompt': 0.0, 'rewarm': 0, 'rewarm_from': 0}


def frozen(freeze):
    """{path as written: sha256} of a FREEZE file."""
    out = {}
    for line in open(freeze):
        m = re.fullmatch(r'([0-9a-f]{64})  (\S+)\n?', line)
        if m:
            out[m[2]] = m[1]
    return out


def write_once(out, text, P):
    """Writes text to out, or requires the file there to hold exactly it."""
    if os.path.exists(out):
        if open(out).read() != text:
            P(f'{out} exists and differs from what this job would write')
            return False
        return True
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = f'{out}.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, out)
    return True


def code(freeze, code_dir, P):
    want = frozen(freeze)
    for f in CODE:
        path = os.path.join(code_dir, f)
        got = tc.sha256_file(path) if os.path.isfile(path) else 'no file'
        if got != want.get(f'mvc/{f}'):
            P(f'{path}: {got}, frozen {want.get(f"mvc/{f}")}')
    if not P:
        print(f'training code: {", ".join(CODE)} as frozen', flush=True)


def r1_args(ref, freeze, P):
    got, want = tc.sha256_file(ref), frozen(freeze).get(os.path.abspath(ref))
    if got != want:
        P(f'{ref} has sha256 {got}, frozen {want}')
        return None
    return json.load(open(ref))


def command(r1, parse, **changes):
    """train.py's argument list for R1's settings with the changes, read back by train.py's own parser."""
    want = dict(r1, **changes)
    argv = []
    for k, v in want.items():
        if v is True:
            argv.append(f'--{k}')
        elif v is not False:
            if not str(v) or re.search(r'\s', str(v)):
                raise ValueError(f'{k} = {v!r} cannot be passed as one word')
            argv += [f'--{k}', str(v)]
    got = vars(parse(argv))
    if got != {**OFF, **want}:
        diff = sorted(k for k in set(got) | set(want) if got.get(k, '?') != {**OFF, **want}.get(k, '?'))
        raise ValueError(f'train.py reads {diff} differently from R1')
    return argv


def by_step(log):
    """({step: row} of the training rows, the number of restarts) of a train.log; a step logged again after a restart
    replaces the first one."""
    out, last, restarts = {}, 0, 0
    for r in tc.read_jsonl(log):
        if 'loss' in r:
            restarts += r['step'] <= last
            last = r['step']
            out[last] = r
    return out, restarts


def repeat(log, ref, stats, ref_stats, steps, tol, P):
    import numpy as np
    (new, _), (old, _) = by_step(log), by_step(ref)
    worst = 0.0
    for s in steps:
        a, b = new.get(s), old.get(s)
        if not a or not b:
            P(f'step {s} is not in {log if not a else ref}')
            continue
        diff = [k for k in ('batch', 'seq', 'lr') if a[k] != b[k]]
        if diff:
            P(f'step {s}: {", ".join(f"{k} {a[k]}, R1 {b[k]}" for k in diff)}')
        d = abs(a['loss'] - b['loss'])
        worst = max(worst, d)
        if not d <= tol:
            P(f'step {s}: loss {a["loss"]:.5f}, R1 {b["loss"]:.5f}: further apart than {tol:g}')
    x, y = np.load(stats), np.load(ref_stats)
    same = set(x.files) == set(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files)
    if not same:
        P(f'{stats} does not hold the statistics of {ref_stats}')
    print(f'training control: steps {", ".join(map(str, steps))} of R1 repeated, largest difference in loss {worst:.2e}'
          f' -> {"FAIL" if P else "pass"}', flush=True)


def trained(run_dir, ref, freeze, seed, steps, P):
    r1 = r1_args(ref, freeze, P)
    if P:
        return
    want = {**OFF, **r1, 'seed': seed, 'out': run_dir}
    got = json.load(open(os.path.join(run_dir, 'args.json')))
    if got != want:
        P(f'{run_dir}/args.json differs from R1\'s in '
          f'{sorted(k for k in set(got) | set(want) if got.get(k, "?") != want.get(k, "?"))}, not in seed and out only')
    rows, restarts = by_step(os.path.join(run_dir, 'train.log'))
    if sorted(rows) != list(range(r1['log_every'], steps + 1, r1['log_every'])):
        P(f'{run_dir}/train.log has {len(rows)} logged steps up to {max(rows, default=0)}, not every '
          f'{r1["log_every"]}th up to {steps}')
    snap = os.path.join(run_dir, f'ema_{steps:07d}.pt')
    if not os.path.isfile(snap):
        P(f'{snap} missing')
    if P:
        return
    print(f'trained: {steps} steps with R1\'s settings and seed {seed}, {restarts} restarts, last training loss '
          f'{rows[steps]["loss"]:.4f}: {snap}')
    print(f'snapshot sha256 {tc.sha256_file(snap)}', flush=True)


def build_cfg(src, run_dir, out, P):
    v1 = json.load(open(src))
    if v1.get('mode') != 'convert' or v1.get('run_dir') in (None, run_dir):
        P(f'{src} is not a mode convert cfg of another run than {run_dir} (mvc_v1.json, §2.1)')
        return
    if write_once(out, json.dumps(dict(v1, run_dir=run_dir)) + '\n', P):
        print(f'cfg {out}: {src} (sha256 {tc.sha256_file(src)}) with run_dir {run_dir}; the other {len(v1) - 1} keys '
              f'unchanged', flush=True)


def snapshot(path, stats, train_done, out, P):
    for p in (path, stats, train_done):
        if not os.path.isfile(p):
            P(f'{p} missing')
    if P:
        return
    sha = [tc.sha256_file(p) for p in (path, stats)]
    if not open(train_done).read().rstrip('\n').endswith(f' snapshot sha256 {sha[0]}'):
        P(f'{path} has sha256 {sha[0]}, not the one {train_done} names')
        return
    if write_once(out, f'{sha[0]}  {path}\n{sha[1]}  {stats}\n', P):
        print(f'snapshot {path} sha256 {sha[0]}, {stats} sha256 {sha[1]} -> {out}', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('code')
    s.add_argument('--freeze', required=True)
    s.add_argument('--code_dir', required=True)
    s = sub.add_parser('args')
    s.add_argument('--ref', required=True, help="R1's args.json")
    s.add_argument('--freeze', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--steps', type=int)
    s = sub.add_parser('repeat')
    s.add_argument('--log', required=True)
    s.add_argument('--ref', required=True, help="R1's train.log")
    s.add_argument('--stats', required=True)
    s.add_argument('--ref_stats', required=True, help="R1's stats.npz")
    s.add_argument('--steps', required=True, help='comma list of logged steps')
    s.add_argument('--tol', type=float, required=True)
    s = sub.add_parser('trained')
    s.add_argument('--run_dir', required=True)
    s.add_argument('--ref', required=True, help="R1's args.json")
    s.add_argument('--freeze', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--steps', type=int, required=True)
    s = sub.add_parser('cfg')
    s.add_argument('--src', required=True, help="the record's mvc_v1.json")
    s.add_argument('--run_dir', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('snapshot')
    s.add_argument('--snapshot', required=True)
    s.add_argument('--stats', required=True, help="the run's own stats.npz")
    s.add_argument('--train_done', required=True)
    s.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    P = tc.Problems()
    if a.cmd == 'code':
        code(a.freeze, a.code_dir, P)
    elif a.cmd == 'args':
        r1 = r1_args(a.ref, a.freeze, P)
        if r1:
            import train
            ch = dict(seed=a.seed, out=a.out, **({'steps': a.steps} if a.steps else {}))
            try:
                print(' '.join(command(r1, train.parse, **ch)), flush=True)
            except ValueError as e:
                P(str(e))
    elif a.cmd == 'repeat':
        repeat(a.log, a.ref, a.stats, a.ref_stats, [int(x) for x in a.steps.split(',')], a.tol, P)
    elif a.cmd == 'trained':
        trained(a.run_dir, a.ref, a.freeze, a.seed, a.steps, P)
    elif a.cmd == 'cfg':
        build_cfg(a.src, a.run_dir, a.out, P)
    elif a.cmd == 'snapshot':
        snapshot(a.snapshot, a.stats, a.train_done, a.out, P)
    for p in P:
        print(f'ERROR: {p}', file=sys.stderr if a.cmd == 'args' else sys.stdout, flush=True)
    return 1 if P else 0


if __name__ == '__main__':
    sys.exit(main())
