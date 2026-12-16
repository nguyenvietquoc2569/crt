#!/usr/bin/env python3
"""
X-mvc-7 (DEVIATIONS_mvc_v1.md, "X-mvc-7"), for job_xmvc7.slurm, dnsmos_xmvc7.py and analyze_xmvc7.py: speech of every
system as Mimi tokens. The T1 outputs of BASES at 30 s (source_copy: the source recordings themselves) are read back,
encoded by Mimi and decoded from the tokens of the first 32 and of the first 8 codebooks (<base>_e32, <base>_e8).
mvc_v1_q8 is mvc_v1 on its token route of T1 (mvc_v1_q32) with the decoder given the first 8 codebooks only. Moshi reads
and writes 8.

  systems  prints the new systems.
  encode   <out_dir>/<set>/30/<base>_e{32,8}/ from the rows of one base: one WAV and one row per pair, the row of the base
           with system, wav and out_s changed and encoded_from and codebooks added. A finished pair of manifests is kept.
  convert  run_mvc.py with Mimi's decoder given the first --codebooks codebooks. With 32 nothing changes: the control.
  conv     every new system has one row without error on each pair, with its WAV.
Prints counts, never a metric value; exits 1 after its ERROR lines.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import t1_check as tc  # noqa: E402

BASELINES = ('knnvc', 'freevc', 'seedvc', 'facodec')
BASES = (*BASELINES, 'mvc_v1', 'source_copy')
CODEBOOKS = (32, 8)
DIRECT = {32: 'mvc_v1_q32', 8: 'mvc_v1_q8'}                   # mvc_v1's own tokens; the first is T1's
NEW = (*(f'{b}_e{k}' for k in CODEBOOKS for b in BASES), DIRECT[8])


def manifest(conv_dir, set_, name):
    return os.path.join(conv_dir, set_, '30', name, 'manifest.jsonl')


def encode(src, base, set_, out_dir, write_wav, io=None):
    rows = [r for r in tc.read_jsonl(src) if r.get('system') == base]
    if {(r.get('set'), r.get('budget'), 'error' in r) for r in rows} != {(set_, 30, False)}:
        raise SystemExit(f'ERROR: {src} does not hold {base} on {set_} at 30 s without errors')
    names = {k: f'{base}_e{k}' for k in CODEBOOKS}
    if all(os.path.isfile(manifest(out_dir, set_, n)) for n in names.values()):
        print(f'{set_} {base}: encoded before', flush=True)
        return
    import encode_mimi as em
    if io is None:
        import mimi_io
        io = mimi_io.MimiIO('cuda')
    out = {k: [] for k in CODEBOOKS}
    for r in rows:
        w = em.read_wav(r['wav'])
        codes = io.encode(w)[1]
        for k, n in names.items():
            path = os.path.join(os.path.dirname(manifest(out_dir, set_, n)), f'{r["pair_id"]}.wav')
            wav = io.decode_codes(codes[:, :k])[:len(w)]
            write_wav(path, wav, em.SR)
            out[k].append(dict(r, system=n, wav=path, out_s=round(len(wav) / em.SR, 3), encoded_from=r['wav'], codebooks=k))
    for k, n in names.items():
        tc.write_jsonl(manifest(out_dir, set_, n), out[k])
    print(f'{set_} {base}: {len(rows)} outputs encoded, decoded from {" and ".join(map(str, CODEBOOKS))} codebooks', flush=True)


def convert(codebooks, argv):
    import mimi_io
    import run_mvc
    decode = mimi_io.MimiIO.decode_codes
    mimi_io.MimiIO.decode_codes = lambda self, codes: decode(self, codes[:, :codebooks])
    try:
        return run_mvc.main(argv)
    finally:
        mimi_io.MimiIO.decode_codes = decode


def conv(conv_dir, set_, pairs, P):
    ids = sorted(json.loads(x)['pair_id'] for x in open(pairs) if x.strip())
    for n in NEW:
        path = manifest(conv_dir, set_, n)
        rows = tc.read_jsonl(path) if os.path.isfile(path) else []
        ok = [r for r in rows if 'error' not in r and r.get('system') == n and os.path.isfile(r['wav'])]
        if sorted(r['pair_id'] for r in ok) != ids or len(rows) != len(ids):
            P(f'{path}: {len(ok)} good rows of {len(rows)}; expected one on each of {len(ids)} pairs')
    print(f'conv {set_}: {len(NEW)} systems on {len(ids)} pairs', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('systems')
    s = sub.add_parser('encode')
    s.add_argument('--journal', required=True, help='the journal tooling directory ($J), for run_conversions.write_wav')
    s.add_argument('--rows', required=True, help='a manifest, or job M\'s rows, with the rows of --base')
    s.add_argument('--base', required=True, choices=BASES)
    s.add_argument('--set', required=True)
    s.add_argument('--out_dir', required=True)
    s = sub.add_parser('convert')
    s.add_argument('--codebooks', type=int, required=True, choices=CODEBOOKS)
    s.add_argument('args', nargs=argparse.REMAINDER, help='-- and the options of run_mvc.py')
    s = sub.add_parser('conv')
    for x in ('conv_dir', 'set', 'pairs'):
        s.add_argument(f'--{x}', required=True)
    a = ap.parse_args(argv)
    P = tc.Problems()
    if a.cmd == 'systems':
        print(' '.join(NEW))
    elif a.cmd == 'encode':
        sys.path.insert(0, a.journal)
        from run_conversions import write_wav
        encode(a.rows, a.base, a.set, a.out_dir, write_wav)
    elif a.cmd == 'convert':
        return convert(a.codebooks, a.args[a.args[0] == '--':])
    elif a.cmd == 'conv':
        conv(a.conv_dir, a.set, a.pairs, P)
    for p in P:
        print(f'ERROR: {p}', flush=True)
    return 1 if P else 0


if __name__ == '__main__':
    sys.exit(main())
