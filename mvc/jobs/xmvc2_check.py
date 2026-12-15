#!/usr/bin/env python3
"""
Checks of the X-mvc-2 job (DEVIATIONS_mvc_v1.md, "X-mvc-2"; mvc/ANALYSIS_PLAN_mvc_v1.md §9 on later test-set runs), run
by job_xmvc2.slurm: mvc_v1 with one inference setting changed (VARIANTS) on VCTK-2k and LTC-2k at 30 s. Standard
library only; the helpers are t1_check.py's, and the snapshot, the manifests and the copy list are checked by
xmvc1_check.py. Every subcommand prints counts and paths, never a metric value, and exits 1 after its ERROR lines.

  cfg    <out_dir>/<variant>.json for every variant: the record's mvc_v1.json with that one key changed and every other
         key unchanged; a file already there must be identical.
  repro  the reconversion control: --n pairs converted again now with mvc_v1.json itself, against T1's conversions of
         the same pairs (the comparator of every X-mvc-2 difference, converted on 28 Oct 2026). Every pair needs the
         same conv_cfg (code, settings, snapshot) and audio that is identical or differs from T1's by at least --min_snr
         dB below the signal. If this fails, the environment changed since T1, and a difference between a variant and
         mvc_v1 could come from that.
"""
import argparse
import array
import json
import math
import os
import sys
import wave

import t1_check as tc

VARIANTS = {'mvc_v1_temp1': ('temp', 1.0), 'mvc_v1_norelax': ('relax', 0.0)}


def variant_cfg(v1, name):
    """mvc_v1's cfg with the variant's one key changed."""
    key, value = VARIANTS[name]
    return dict(v1, **{key: value})


def build_cfgs(src, out_dir, P):
    try:
        v1 = json.load(open(src))
    except (OSError, ValueError) as e:
        P(f'{src}: {e}')
        return
    if not isinstance(v1, dict) or v1.get('mode') != 'convert':
        P(f'{src} is not a mode convert cfg (mvc_v1.json, §2.1)')
        return
    for name, (key, value) in VARIANTS.items():
        if key not in v1 or v1[key] == value:
            P(f'{src}: {key} is {v1.get(key, "missing")}, so {name} would not differ from mvc_v1')
            continue
        out, text = os.path.join(out_dir, f'{name}.json'), json.dumps(variant_cfg(v1, name)) + '\n'
        if os.path.exists(out):
            if open(out).read() != text:
                P(f'{out} exists and differs from mvc_v1.json with {key} {value}')
                continue
        else:
            os.makedirs(out_dir, exist_ok=True)
            tmp = f'{out}.tmp{os.getpid()}'
            with open(tmp, 'w') as f:
                f.write(text)
            os.replace(tmp, out)
        print(f'cfg {out}: {src} (sha256 {tc.sha256_file(src)}) with {key} {v1[key]} -> {value}; the other '
              f'{len(v1) - 1} keys unchanged', flush=True)


def read_wav(path):
    """(sample rate, samples) of a mono PCM_16 WAV (run_conversions.write_wav)."""
    with wave.open(path, 'rb') as w:
        if (w.getnchannels(), w.getsampwidth()) != (1, 2):
            raise ValueError(f'{path} is not mono PCM_16')
        return w.getframerate(), array.array('h', w.readframes(w.getnframes()))


def snr_db(x, ref):
    """dB of ref's energy over the energy of x - ref, for two different signals of one length."""
    e = sum(b * b for b in ref)
    return 10 * math.log10(e / sum((a - b) ** 2 for a, b in zip(x, ref))) if e else -math.inf


def repro(new, ref, n, min_snr, P):
    N = tc.read_jsonl(new) if os.path.isfile(new) else []
    R = {r['pair_id']: r for r in tc.read_jsonl(ref)} if os.path.isfile(ref) else {}
    if len(N) != n or len({r.get('pair_id') for r in N}) != n:
        P(f'{new}: {len(N)} rows, not one on each of {n} pairs')
    bad, same, snr = [], 0, []
    for r in N:
        q = R.get(r.get('pair_id')) or {'error': 'no row'}
        try:
            if 'error' in r or 'error' in q:
                raise ValueError('a row with an error')
            if r['conv_cfg_sha'] != q['conv_cfg_sha']:
                raise ValueError(f'conv_cfg {r["conv_cfg_sha"]}, T1 {q["conv_cfg_sha"]}')
            (sr, x), (sr_ref, y) = read_wav(r['wav']), read_wav(q['wav'])
            if (sr, len(x)) != (sr_ref, len(y)):
                raise ValueError(f'{len(x)} samples at {sr} Hz, T1 {len(y)} at {sr_ref}')
        except (OSError, EOFError, KeyError, ValueError, wave.Error) as e:
            bad.append(f'{r.get("pair_id")}: {type(e).__name__}: {e}')
            continue
        if x == y:
            same += 1
        else:
            snr.append(snr_db(x, y))
    if bad:
        P(f'{len(bad)} pairs cannot be compared with {ref} (e.g. {bad[0]})')
    low = sum(not v >= min_snr for v in snr)
    if low:
        P(f'{low} of {len(N)} pairs differ from T1\'s audio by more than {min_snr:g} dB below the signal: the '
          f'conversions are no longer those of T1')
    print(f'reconversion control: {len(N)} pairs of {ref} converted again with mvc_v1.json: identical audio on {same}'
          + (f', smallest SNR of the others {min(snr):.1f} dB' if snr else '') + f' -> {"FAIL" if P else "pass"}',
          flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('cfg')
    s.add_argument('--src', required=True, help="the record's mvc_v1.json")
    s.add_argument('--out_dir', required=True)
    s = sub.add_parser('repro')
    s.add_argument('--new', required=True, help='the manifest of the pairs converted again')
    s.add_argument('--ref', required=True, help="T1's manifest of mvc_v1 on the same set at 30 s")
    s.add_argument('--n', type=int, required=True)
    s.add_argument('--min_snr', type=float, required=True)
    a = ap.parse_args(argv)
    P = tc.Problems()
    if a.cmd == 'cfg':
        build_cfgs(a.src, a.out_dir, P)
    elif a.cmd == 'repro':
        repro(a.new, a.ref, a.n, a.min_snr, P)
    for p in P:
        print(f'ERROR: {p}', flush=True)
    return 1 if P else 0


if __name__ == '__main__':
    sys.exit(main())
