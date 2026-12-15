"""Tests of X-mvc-2 (DEVIATIONS_mvc_v1.md, "X-mvc-2"; mvc/ANALYSIS_PLAN_mvc_v1.md §9 on later test-set runs):
  - mvc/jobs/job_xmvc2.slurm end to end on test_t1_jobs.World's synthetic ceai tree, as test_xmvc1.py does for
    job_xmvc1.slurm, with a run_mvc.py simulator that writes audio which depends only on the pair and the cfg: it writes
    only under $X, refuses before the decision is logged or T1 is done, builds each cfg as mvc_v1.json with one key
    changed, converts nothing when T1's audio does not come out again, runs the drift checks before any row is scored
    and the T1 scorer commands on the two variants together, and resumes each variant by itself;
  - xmvc2_check.py's cfg and reconversion control, submit_xmvc2.sh and mvc/analysis/dnsmos_xmvc2.py;
  - mvc/analysis/analyze_xmvc2.py on synthetic rows (levels, paired differences and NL recomputed independently, no p
    value or decision in the output, the refusals) and, where the T1 and X-mvc-1 rows are on this Mac, on X-mvc-1's rows
    and mvc_v1's own rows relabelled as the two variants: the first must give the numbers EXPLORATORY_XMVC1_v1.json
    reports, the second mvc_v1's numbers and differences of 0."""
import array
import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MVC_DIR = HERE.parent
REPO = MVC_DIR.parent
for p in (HERE, MVC_DIR / 'analysis', MVC_DIR / 'jobs'):
    sys.path.insert(0, str(p))
import analyze_mvc as am  # noqa: E402
import analyze_tests as at  # noqa: E402
import analyze_xmvc1 as ax1  # noqa: E402
import analyze_xmvc2 as ax  # noqa: E402
import dnsmos_t1 as dt  # noqa: E402
import dnsmos_xmvc1 as dx1  # noqa: E402
import dnsmos_xmvc2 as dx  # noqa: E402
import stats  # noqa: E402
import test_analyze_mvc as tam  # noqa: E402
import test_dnsmos_t1 as tdt  # noqa: E402
import test_t1_jobs as t1t  # noqa: E402
import test_xmvc1 as tx1  # noqa: E402
import xmvc2_check as xc  # noqa: E402

SENTINEL, sha, wj, rj = t1t.SENTINEL, t1t.sha, t1t.wj, t1t.rj
T1, NR = XS = ('mvc_v1_temp1', 'mvc_v1_norelax')
BOTH, MVC = ','.join(XS), am.MVC
JOB = 'job_xmvc2.slurm'
DECISION = '\n## X-mvc-2 (15 Dec 2026, exploratory, §9)\n\n- Decided.\n'
SIM_WAV = "            open(r['wav'], 'w').close()\n"
SIM_WAV_X = '''            import array, random, wave
            g = random.Random(p['pair_id'] + json.dumps(cfg, sort_keys=True) + os.environ.get('SIM_OTHER', ''))
            x = [g.randrange(-9000, 9000) for _ in range(240)]
            x = [v + int(os.environ.get('SIM_LSB', 0)) * (i % 2) for i, v in enumerate(x)]
            with wave.open(r['wav'], 'wb') as f:
                f.setnchannels(1), f.setsampwidth(2), f.setframerate(24000)
                f.writeframes(array.array('h', x).tobytes())
'''
SIM_MAX = ("    n_max = int(arg('--max_pairs') or os.environ.get('SIM_STOP_' + name) or 10 ** 9)\n"
           "    for p in rj(arg('--pairs'))[:n_max]:\n")
ROUTE_X = '*/t1_check.py|*/xmvc1_check.py|*/xmvc2_check.py|*/lab_rows.py)'
CONV = ['run_mvc', 'x1_conv']
PRE = ['selection', 'frozen', 'x2_cfg', 'x1_snapshot', 'run_mvc', 'x2_repro']
SCORE = ['ecapa_smoke', 'ecapa_drift_rows', 'score_ecapa', 'drift_ecapa', 'drift_metrics', 'drift_m', 'lab_rows',
         'metrics', 'metrics', 'metrics', 'score_ecapa', 'score_ecapa', 'ecapa', 'guard_rows', 'acoustic_guard',
         'guard', 'x1_files']
LISTED = ('cfg/mvc_v1_temp1.json', 'cfg/mvc_v1_norelax.json', 'snapshot.sha256', 'conv/{s}.mvc_v1_temp1.conv.done',
          'conv/{s}.mvc_v1_norelax.conv.done', 'm/{p}/rows/{s}_30.jsonl', 'm/{p}/rows/{s}_30_src.jsonl',
          'm/{p}/metrics/{s}_30.jsonl', 'm/{p}/metrics/{s}_30_src.jsonl', 'x2/ecapa/{s}_30.jsonl',
          'x2/ecapa/{s}_30_src.jsonl', 'guard/{s}_30.jsonl')


class World(t1t.World):
    """test_t1_jobs.World with mvc_v1 at temp 0, R1's stats.npz, T1 done under the record with its conversions made by
    the simulator, and the X-mvc-2 decision in the log. The job's 16 control pairs are 4 here, the size of the list."""

    def __init__(self, tmp, t1_done=tx1.T1_DONE, log=DECISION):
        super().__init__(tmp)
        for f in ('xmvc1_check.py', 'xmvc2_check.py'):
            (self.C / 'jobs' / f).symlink_to(t1t.JOBS / f)
        self.X = self.M / 'xmvc2'
        st = Path(self.snap).parent / 'stats.npz'
        st.write_bytes(b'mean and std of R1')
        fr = self.C / 'FREEZE_mvc_v1.sha256'
        fr.write_text(fr.read_text() + f'{sha(st)}  {st}\n')
        sim = (tmp / 'sim.py').read_text()
        assert sim.count(SIM_WAV) == 1 and sim.count(tx1.SIM_PAIRS) == 1
        (tmp / 'sim.py').write_text(sim.replace(SIM_WAV, SIM_WAV_X).replace(tx1.SIM_PAIRS, SIM_MAX))
        env = (tmp / 'env.sh').read_text()
        assert tx1.ROUTE in env
        (tmp / 'env.sh').write_text(env.replace(tx1.ROUTE, ROUTE_X))
        for f in t1_done:
            p = self.T / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f'job 6841 2026-10-28 16:36:06 selection sha256 {sha(self.record)}\n')
        with open(self.C / 'DEVIATIONS_mvc_v1.md', 'a') as f:
            f.write(log)
        e = dict(os.environ, SIM_COMMIT=self.commit, SIM_SNAPSHOT=self.snap, SIM_SNAPSHOT_SHA=self.snap_sha)
        for s in ax.SETS:
            subprocess.run([sys.executable, str(tmp / 'sim.py'), 'run_mvc.py', '--pairs', str(self.pairs[s]), '--set',
                            s, '--budget', '30', '--name', MVC, '--cfg', json.dumps(self.cfgs[MVC]), '--out_dir',
                            str(self.T / 'conv')], env=e, check=True)

    def selection(self):
        super().selection()
        for k, v in self.cfgs.items():
            v['temp'] = 0.0 if v['mode'] == 'convert' else 1.0
            (self.cfg_dir / f'{k}.json').write_text(json.dumps(v) + '\n')
        self.write_record()

    def runx(self, **env):
        text = (t1t.JOBS / JOB).read_text()
        assert text.count('--max_pairs 16 ') == 1 and text.count('--n 16 ') == 1 and text.count(t1t.ENV_LINE) == 1
        script = self.tmp / 'run_x.sh'
        script.write_text(text.replace('--max_pairs 16 ', '--max_pairs 4 ').replace('--n 16 ', '--n 4 ')
                          .replace(t1t.ENV_LINE, f'source {self.tmp}/env.sh'))
        self.n_job += 1
        e = {k: v for k, v in os.environ.items() if k not in ('ONLY', 'ECAPA_RESCORE', 'PYTHONPATH')}
        e.update(env, SLURM_JOB_ID=str(self.n_job), PYTHONDONTWRITEBYTECODE='1')
        p = subprocess.run(['bash', str(script)], capture_output=True, text=True, env=e)
        return p.returncode, p.stdout + p.stderr

    def tree(self):
        """sha256 of every file outside $X."""
        return {str(p): sha(p) for p in self.W.rglob('*') if p.is_file() and self.X not in p.parents}


def kinds(calls):
    out = []
    for x in calls:
        tool = os.path.basename(x.split()[0])
        out += [f'x{tool[4]}_' + x.split()[1]] if re.fullmatch(r'xmvc[12]_check\.py', tool) else t1t.kinds([x])
    return out


def problems(fn, *args):
    P = xc.tc.Problems()
    fn(*args, P)
    return P


# ── the job end to end ───────────────────────────────────────

def tool_calls(w, s, part, job):
    """The job's run_mvc.py, lab_rows.py, metrics.py, score_ecapa.py and acoustic_guard.py command lines on set s: T1's
    commands with $X's paths, the two variants in one call of each scorer, and the control pairs first."""
    J, x, wavlm = w.J, w.X, f'{w.J}/models/wavlm-base-plus-sv'
    ecapa = (f'{J}/score_ecapa.py --model_dir {w.DS}/models/spkrec-ecapa-voxceleb --savedir {x}/x2/ecapa_model_{s} '
             f'--device cuda')
    drift = f'{x}/drift/{{}}_xmvc2_{s}_job{job}_r0_{{}}.jsonl'
    se = f' --source_e {J}/pairs/vctk2k_source_E.json' if s == 'vctk2k' else ''

    def conv(name, cfg, out, more=''):
        return (f'{w.C}/run_mvc.py --journal {J} --pairs {J}/pairs/{s}.jsonl --set {s} --budget 30 --name {name} --cfg '
                f'{cfg.read_text().strip()} --out_dir {out}{more} --device cuda')
    m = f'{x}/m/{part}'
    return [conv(MVC, w.cfg_dir / 'mvc_v1.json', f'{x}/repro/job{job}_r0', ' --max_pairs 4'),
            *(conv(n, x / 'cfg' / f'{n}.json', f'{x}/conv') for n in XS),
            f'{ecapa} --smoke',
            f'{ecapa} --systems faiss,crt_tau0.4,cand_pm18_rq,knnvc,freevc,seedvc,facodec,source_copy,target_copy '
            f'--rows {drift.format("ecapa", "rows")} --out {drift.format("ecapa", "vctk2k_30")}',
            f'{J}/metrics.py --in_jsonl {J}/v1/m/t1/rows/vctk2k_30.jsonl --out_jsonl {drift.format("m", "vctk2k_30")} '
            f'--max_rows 32 --metrics mcd,wer,sim,secs,utmos --whisper_models large-v3,base --wavlm_model {wavlm} '
            f'--device cuda',
            f'{J}/lab_rows.py --pairs {J}/pairs/{s}.jsonl{se} '
            + ' '.join(f'--manifest {x}/conv/{s}/30/{n}/manifest.jsonl' for n in XS) + f' --out {m}/rows/{s}_30.jsonl',
            f'{J}/metrics.py --in_jsonl {m}/rows/{s}_30.jsonl --out_jsonl {m}/metrics/{s}_30.jsonl '
            f'--metrics mcd,wer,sim,secs,utmos --whisper_models large-v3,base --wavlm_model {wavlm} --device cuda',
            f'{J}/metrics.py --in_jsonl {m}/rows/{s}_30_src.jsonl --out_jsonl {m}/metrics/{s}_30_src.jsonl '
            f'--metrics sim,secs --wavlm_model {wavlm} --device cuda',
            f'{ecapa} --systems {BOTH} --rows {m}/rows/{s}_30.jsonl --out {x}/x2/ecapa/{s}_30.jsonl',
            f'{ecapa} --systems {BOTH} --rows {m}/rows/{s}_30_src.jsonl --out {x}/x2/ecapa/{s}_30_src.jsonl',
            f'{w.C}/acoustic_guard.py --rows {x}/guard/input/{s}_30.jsonl --out {x}/tmp/guard_{s}/{s}_30.jsonl '
            f'--workers 2']


def test_job_end_to_end_writes_only_under_x(tmp_path):
    w = World(tmp_path)
    before = w.tree()
    for s, part, n in (('vctk2k', 't1', 4), ('ltc2k', 't2', 103)):
        rc, out = w.runx(ONLY=s)
        assert rc == 0, out
        assert SENTINEL not in out                                         # counts only (§8.3)
        calls = w.calls()
        assert kinds(calls) == PRE + CONV + CONV + SCORE                   # control first, drift checks before scores
        assert [c for c in calls if os.path.basename(c.split()[0]) in tx1.TOOLS] == tool_calls(w, s, part, w.n_job)
        assert f'{w.T}/conv/{s}/30/mvc_v1/manifest.jsonl converted again with mvc_v1.json: identical audio on 4 -> ' \
               f'pass' in out
        for x in XS:
            assert f'conv {s} 30 s {x}: {n} rows for {n} pairs, 0 failed' in out
            assert {r['system'] for r in rj(w.X / 'conv' / s / '30' / x / 'manifest.jsonl')} == {x}
            assert rj(w.X / 'conv' / s / '30' / x / 'runs.jsonl')[0]['conv_cfg']['describe']['checkpoints'] == \
                {w.snap: w.snap_sha}
        assert f'{s}_30: {2 * n} metric rows (2 systems x {n} pairs), 0 shortfall rows, 0 failed conversions' in out
        assert f'ECAPA {s}_30: {2 * n} rows (2 systems x {n} pairs), 0 errors' in out
        assert 'drift (ECAPA): 32 rows' in out and 'drift (WavLM-SV, UTMOS, Whisper): 32 rows' in out
        tail = f'snapshot sha256 {w.snap_sha} selection sha256 {sha(w.record)}'
        for f in (f'{s}.done', *(f'conv/{s}.{x}.conv.done' for x in XS)):
            assert re.fullmatch(rf'job {w.n_job} \d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d {tail}\n', (w.X / f).read_text()), f
        for f in LISTED[5:]:
            assert {r['system'].split('@')[0] for r in rj(w.X / f.format(s=s, p=part))} == set(XS), f
        assert (w.X / f'{s}.sha256').read_text() == ''.join(
            f'{sha(w.X / f)}  {f}\n' for f in (x.format(s=s, p=part) for x in LISTED))
    assert w.tree() == before                                              # nothing written outside $X
    assert not list(w.X.rglob('*.summary.json')) and not list((w.X / 'tmp').iterdir())   # §8.3: deleted unread
    v1 = w.cfgs[MVC]
    for x, want in ((T1, {'temp': 1.0}), (NR, {'relax': 0.0})):
        cfg = json.loads((w.X / 'cfg' / f'{x}.json').read_text())
        assert set(cfg) == set(v1) and {k: cfg[k] for k in cfg if cfg[k] != v1[k]} == want
    st = Path(w.snap).parent / 'stats.npz'
    assert (w.X / 'snapshot.sha256').read_text() == f'{w.snap_sha}  {w.snap}\n{sha(st)}  {st}\n'


def test_job_converts_nothing_when_t1s_audio_does_not_come_out_again(tmp_path):
    w = World(tmp_path)
    rc, out = w.runx(ONLY='vctk2k', SIM_OTHER='another library version')
    assert rc == 1 and '4 of 4 pairs differ from T1\'s audio by more than 40 dB' in out and 'nothing converted' in out
    assert kinds(w.calls()) == PRE and not (w.X / 'conv').exists()
    rc, out = w.runx(ONLY='vctk2k', SIM_LSB='1')                           # rounding noise of one step of PCM_16
    assert rc == 0 and re.search(r'identical audio on 0, smallest SNR of the others 7\d\.\d dB -> pass', out), out
    assert [p.name for p in sorted((w.X / 'repro').iterdir())] == ['job101_r0', 'job102_r0']   # never mixed


@pytest.mark.parametrize('missing', tx1.T1_DONE)
def test_job_refuses_before_t1_is_done(tmp_path, missing):
    w = World(tmp_path, t1_done=[f for f in tx1.T1_DONE if f != missing])
    other = w.T / missing
    for text in (None, f'job 6841 2026-10-28 16:36:06 selection sha256 {"0" * 64}\n'):
        if text:
            other.parent.mkdir(parents=True, exist_ok=True)
            other.write_text(text)
        rc, out = w.runx(ONLY='vctk2k')
        assert rc == 1 and f'{missing} missing or written under another record' in out and 'nothing run' in out
        assert not w.calls('run_mvc.py') and not w.X.exists()


def test_job_other_refusals(tmp_path):
    w = World(tmp_path, log='\nX-mvc-2 is mentioned, not decided\n')
    rc, out = w.runx(ONLY='vctk2k')
    assert rc == 1 and 'has no section X-mvc-2: log the decision first' in out and not w.calls() and not w.X.exists()
    w = World(tmp_path / 'b')
    for env, msg in ((dict(ONLY='vctk'), 'is not vctk2k or ltc2k'), (dict(), 'is not vctk2k or ltc2k'),
                     (dict(ONLY='vctk2k', ECAPA_RESCORE='yes'), 'is not 1')):
        rc, out = w.runx(**env)
        assert rc == 1 and msg in out and not w.calls('run_mvc.py')
    (w.J / 'v1' / 'm' / 't4' / 'm.done').unlink()                          # the drift checks read job M's rows
    rc, out = w.runx(ONLY='vctk2k')
    assert rc == 1 and 'm/t4/m.done missing or not written under the journal selection' in out and not w.X.exists()
    (w.C / 'run_mvc.py').write_text('# changed\n')                         # not the code of the record
    rc, out = w.runx(ONLY='vctk2k')
    assert rc == 1 and 'mvc/*.py differ from the code of the record' in out and 'nothing run' in out
    w = World(tmp_path / 'c')
    (Path(w.snap).parent / 'stats.npz').write_bytes(b'other statistics')
    rc, out = w.runx(ONLY='vctk2k')
    assert rc == 1 and 'nothing' in out and not w.calls('run_mvc.py')


def test_job_resumes_each_variant_by_itself(tmp_path):
    """§5.4: a variant whose pairs have all been attempted is never converted again, the other one is completed; a
    failed conversion stays counted; with every variant attempted a resubmission only scores."""
    w = World(tmp_path)
    fail = w.ltc[102]['pair_id']
    rc, out = w.runx(ONLY='ltc2k', SIM_FAIL=fail, SIM_STOP_mvc_v1_norelax='50')
    assert rc == 1 and 'rows on 50 of the 103 pairs' in out and 'nothing scored' in out
    assert kinds(w.calls()) == PRE + CONV + CONV and not (w.X / 'm').exists()
    done = {x: w.X / 'conv' / f'ltc2k.{x}.conv.done' for x in XS}
    assert done[T1].exists() and not done[NR].exists()
    f = w.J / 'v1/m/t1/metrics/vctk2k_30.jsonl'
    good = f.read_text()
    rows = rj(f)
    rows[7]['utmos'] += 1e-9
    wj(f, rows)                                                            # the scorers do not give job M's numbers
    rc, out = w.runx(ONLY='ltc2k')
    assert rc == 1 and 'utmos on 1' in out and 'nothing scored' in out and SENTINEL not in out
    k = kinds(w.calls())
    assert k[:len(PRE) + 3] == PRE + ['x1_conv'] + CONV and k[-1] == 'drift_m' and 'lab_rows' not in k
    assert f'conv ltc2k 30 s {T1}: 103 rows for 103 pairs, 1 failed' in out    # not retried
    assert f'conv ltc2k 30 s {NR}: 103 rows for 103 pairs, 0 failed' in out
    f.write_text(good)
    rc, out = w.runx(ONLY='ltc2k')
    assert rc == 0, out
    assert kinds(w.calls()) == PRE + ['x1_conv', 'x1_conv'] + SCORE and SENTINEL not in out
    assert 'ltc2k_30: 206 metric rows (2 systems x 103 pairs), 0 shortfall rows, 1 failed conversions' in out
    assert 'ECAPA ltc2k_30: 206 rows (2 systems x 103 pairs), 1 errors (1 failed conversions)' in out
    rc, out = w.runx(ONLY='ltc2k')
    assert rc == 1 and 'ltc2k.done exists' in out and not w.calls('run_mvc.py')
    (w.X / 'ltc2k.done').unlink()
    good = done[NR].read_text()
    done[NR].write_text(good.replace(w.snap_sha, '0' * 64))                # written under another snapshot
    rc, out = w.runx(ONLY='ltc2k')
    assert rc == 1 and 'written under another snapshot or record' in out
    done[NR].unlink()                                                      # a metric exists: never convert again
    w.calls()
    rc, out = w.runx(ONLY='ltc2k')
    assert rc == 1 and f'{w.X}/m/t2 exists without {done[NR]}' in out and kinds(w.calls()) == PRE + ['x1_conv']


def test_job_rescores_ecapa_on_request_only(tmp_path):
    w = World(tmp_path)
    assert w.runx(ONLY='vctk2k')[0] == 0
    (w.X / 'vctk2k.done').unlink()
    e = w.X / 'x2' / 'ecapa' / 'vctk2k_30.jsonl'
    rows = rj(e)
    wj(e, [{k: v for k, v in rows[0].items() if k != 'sim_ecapa'} | {'error': 'RuntimeError: CUDA error'}] + rows[1:])
    rc, out = w.runx(ONLY='vctk2k')                                        # score_ecapa.py keeps the error row
    assert rc == 1 and '1 error rows on converted rows' in out and not (w.X / 'vctk2k.done').exists()
    rc, out = w.runx(ONLY='vctk2k', ECAPA_RESCORE='1')
    assert rc == 0 and out.count('unread (log it as an operational change)') == 2 and SENTINEL not in out
    assert len(rj(e)) == 8 and not any('error' in x for x in rj(e))


def test_job_follows_the_ceai_rules():
    s = (t1t.JOBS / JOB).read_text()
    for line in ('#SBATCH --account=uit', '#SBATCH --partition=normal', '#SBATCH --gres=gpu:2g.35gb:1',
                 '#SBATCH --time=08:00:00', '#SBATCH --job-name=mvc_xmvc2', 'source $WORK_DIR/mvc/jobs/t1_lib.sh',
                 f'NAMES="{" ".join(XS)}"'):
        assert line in s, line
    code = '\n'.join(x for x in s.splitlines() if not x.lstrip().startswith('#'))
    assert not re.search(r'summarize\.py', code) and '/test' not in code and '$J/v1' not in code and 'T=$X' in code
    assert tuple(xc.VARIANTS) == XS == ax.XS


# ── xmvc2_check.py ───────────────────────────────────────────

REC_CFG = MVC_DIR / 'MVC_SELECTION_RECORD_v1_cfg' / 'mvc_v1.json'


def test_cfg_is_mvc_v1_with_one_key_changed(tmp_path, capsys):
    v1 = json.loads(REC_CFG.read_text())
    assert (v1['temp'], v1['relax'], v1['cfg'], v1['neg_src']) == (0.0, 0.15, 1.0, 1.0)
    out = tmp_path / 'cfg'
    assert problems(xc.build_cfgs, str(REC_CFG), str(out)) == []
    assert json.loads((out / f'{T1}.json').read_text()) == dict(v1, temp=1.0)
    assert json.loads((out / f'{NR}.json').read_text()) == dict(v1, relax=0.0)
    assert sorted(p.name for p in out.iterdir()) == sorted(f'{x}.json' for x in XS)
    said = capsys.readouterr().out
    assert 'with temp 0.0 -> 1.0; the other 25 keys unchanged' in said
    assert 'with relax 0.15 -> 0.0; the other 25 keys unchanged' in said
    assert problems(xc.build_cfgs, str(REC_CFG), str(out)) == []                         # a resubmission
    (out / f'{NR}.json').write_text(json.dumps(dict(v1, relax=0.0, cfg=0.0)) + '\n')
    assert [p for p in problems(xc.build_cfgs, str(REC_CFG), str(out)) if 'exists and differs' in p and NR in p]
    src = tmp_path / 'v1.json'
    src.write_text(json.dumps(dict(v1, temp=1.0)))                                       # nothing would change
    assert any('temp is 1.0, so mvc_v1_temp1 would not differ' in p
               for p in problems(xc.build_cfgs, str(src), str(tmp_path / 'a')))
    src.write_text(json.dumps({k: v for k, v in v1.items() if k != 'relax'}))
    assert any('relax is missing' in p for p in problems(xc.build_cfgs, str(src), str(tmp_path / 'b')))
    src.write_text(json.dumps(dict(v1, mode='copy_latent')))
    assert any('not a mode convert cfg' in p for p in problems(xc.build_cfgs, str(src), str(tmp_path / 'c')))
    assert not (tmp_path / 'c').exists()


def wav(path, x, sr=24000, width=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1), f.setsampwidth(width), f.setframerate(sr)
        f.writeframes(array.array('h', x).tobytes())


def test_reconversion_control(tmp_path, capsys):
    x = [((i * 7919) % 18001) - 9000 for i in range(4800)]

    def manifest(d, n=5, sha_='c0', **edit):
        rows = []
        for i in range(n):
            p = tmp_path / d / f'p{i}.wav'
            wav(p, edit.get(f'x{i}', x), sr=edit.get(f'sr{i}', 24000), width=edit.get(f'w{i}', 2))
            rows.append(dict(pair_id=f'p{i}', conv_cfg_sha=edit.get(f'sha{i}', sha_), wav=str(p)))
        if edit.get('gone'):
            os.remove(rows[edit['gone']]['wav'])
        if edit.get('err'):
            rows[edit['err']]['error'] = 'RuntimeError: boom'
        wj(tmp_path / d / 'manifest.jsonl', rows)
        return str(tmp_path / d / 'manifest.jsonl')
    ref = manifest('t1', n=9)
    assert problems(xc.repro, manifest('same'), ref, 5, 40) == []
    assert 'identical audio on 5 -> pass' in capsys.readouterr().out
    near, far = [v + (i % 3 == 0) for i, v in enumerate(x)], [v + (100 if i % 2 else -100) for i, v in enumerate(x)]
    want = 10 * np.log10(np.sum(np.square(x, dtype=float)) / np.sum(np.square(np.subtract(far, x), dtype=float)))
    assert xc.snr_db(far, x) == pytest.approx(want) and 34 < want < 35
    assert problems(xc.repro, manifest('near', x1=near), ref, 5, 40) == []
    assert re.search(r'identical audio on 4, smallest SNR of the others 7\d\.\d dB -> pass', capsys.readouterr().out)
    assert any('1 of 5 pairs differ' in p for p in problems(xc.repro, manifest('far', x1=near, x2=far), ref, 5, 40))
    assert re.search(r'identical audio on 3, smallest SNR of the others 34\.\d dB -> FAIL', capsys.readouterr().out)
    for name, edit, msg in (('short', dict(x3=x[:-1]), '4799 samples at 24000 Hz, T1 4800'),
                            ('rate', dict(sr3=16000), '4800 samples at 16000 Hz, T1 4800 at 24000'),
                            ('cfg', dict(sha3='c1'), 'conv_cfg c1, T1 c0'), ('gone', dict(gone=3), 'FileNotFoundError'),
                            ('err', dict(err=3), 'a row with an error'), ('bits', dict(w3=1), 'not mono PCM_16')):
        P = problems(xc.repro, manifest(name, **edit), ref, 5, 40)
        assert len(P) == 1 and '1 pairs cannot be compared' in P[0] and msg in P[0], (name, P)
    assert any('5 rows, not one on each of 6 pairs' in p for p in problems(xc.repro, manifest('few'), ref, 6, 40))
    twice = manifest('twice')
    wj(Path(twice), rj(twice) + rj(twice)[:1])
    assert any('6 rows, not one on each of 5 pairs' in p for p in problems(xc.repro, twice, ref, 5, 40))
    P = problems(xc.repro, manifest('new', n=10), ref, 10, 40)                           # a pair T1 does not have
    assert len(P) == 1 and 'p9' in P[0]
    assert problems(xc.repro, str(tmp_path / 'none.jsonl'), ref, 5, 40)                  # run_mvc.py wrote nothing


# ── submit_xmvc2.sh ──────────────────────────────────────────

class Queue(t1t.Queue):
    """test_t1_jobs.Queue's fakes, running submit_xmvc2.sh."""

    def __init__(self, tmp, log=DECISION):
        super().__init__(tmp)
        self.X = self.R / 'data_storage' / 'mvc' / 'xmvc2'
        (self.R / 'mvc' / 'DEVIATIONS_mvc_v1.md').write_text('# log\n' + log)

    def run(self, *args, **env):
        script = self.tmp / 'submit_xmvc2.sh'
        text = (t1t.JOBS / 'submit_xmvc2.sh').read_text()
        script.write_text(text.replace('/datastore/ceai/crt/mimi_vc', str(self.R)))
        e = {k: v for k, v in os.environ.items() if k != 'ECAPA_RESCORE'}
        e.update(env, POLL='0', PATH=f'{self.R}/bin:{os.environ["PATH"]}')
        p = subprocess.run(['bash', str(script), *args], capture_output=True, text=True, env=e)
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        self.log.unlink(missing_ok=True)
        return p.returncode, p.stdout + p.stderr, lines


def test_submit_xmvc2(tmp_path):
    q = Queue(tmp_path)
    rc, out, log = q.run()
    assert rc == 0, out
    assert log == [x for s in ax.SETS for x in ('slot_wait',
                                                f'submit job_xmvc2.slurm --export=ALL,ONLY={s} in journal')]
    rc, out, log = q.run('ltc2k', ECAPA_RESCORE='1')
    assert rc == 0 and log == ['slot_wait', 'submit job_xmvc2.slurm --export=ALL,ONLY=ltc2k,ECAPA_RESCORE=1 in journal']
    rc, out, log = q.run('t1')
    assert rc == 1 and 'is not a set' in out and log == []
    q.X.mkdir(parents=True)
    (q.X / 'ltc2k.done').write_text('job 1\n')
    rc, out, log = q.run()
    assert rc == 1 and 'ltc2k.done exists' in out and log == []
    rc, out, log = q.run('vctk2k')
    assert rc == 0 and log == ['slot_wait', 'submit job_xmvc2.slurm --export=ALL,ONLY=vctk2k in journal']
    rc, out, log = Queue(tmp_path / 'b', log='X-mvc-2\n').run()
    assert rc == 1 and 'log the decision first; nothing submitted' in out and log == []


# ── dnsmos_xmvc2.py ──────────────────────────────────────────

def dnsmos_env(tmp_path, monkeypatch, other=None):
    """test_xmvc1.dnsmos_env's tree (3 pairs per set, the last a failed conversion) with each row in both variants."""
    xr, argv, fetched = tx1.dnsmos_env(tmp_path, monkeypatch)
    remote = tmp_path / 'remote'
    for s in dt.SETS:
        rel = f'm/{dt.PART[s]}/metrics/{s}_30.jsonl'
        rows = []
        for r in rj(xr / rel):
            for x in XS:
                r2 = dict(r, system=x, wav=r['wav'].replace('/xmvc1/', '/xmvc2/').replace(tx1.X, x))
                if 'error' not in r2:
                    real = remote / r2['wav'].lstrip('/')
                    real.parent.mkdir(parents=True, exist_ok=True)
                    real.write_bytes(b'RIFF')
                rows.append(r2)
        wj(xr / rel, rows + ([dict(rows[0], system=other)] if other else []))
        (xr / f'{s}.sha256').write_text(f'{sha(xr / rel)}  {rel}\n')
    return xr, argv, fetched


def test_dnsmos_scores_each_variant_of_each_set(tmp_path, monkeypatch, capsys):
    xr, argv, fetched = dnsmos_env(tmp_path, monkeypatch)
    assert dx.main(argv) == 0
    out = capsys.readouterr().out
    assert tdt.MARK not in out and '4 batches, 12 rows' in out
    assert sorted(p.name for p in (xr / 'dnsmos').iterdir()) == sorted(
        ['input'] + [f'{s}_30_{x}.jsonl' for s in dt.SETS for x in XS])
    assert not list(xr.rglob('*.summary.json')) and not [p for p in (xr / 'wav').rglob('*') if p.is_file()]
    assert len(fetched) == 8 and len(set(fetched)) == 8
    for s in dt.SETS:
        for x in XS:
            rows = rj(xr / 'dnsmos' / f'{s}_30_{x}.jsonl')
            assert len(rows) == 3 and {r['system'] for r in rows} == {x}
            assert [r['pair_id'] for r in rows if 'error' in r] == [f'{s}__s2__t']
            inp = rj(xr / 'dnsmos' / 'input' / f'{s}_30_{x}.jsonl')
            assert all(set(r) <= {'pair_id', 'system', 'wav'} for r in inp)
            assert all(f'/xmvc2/conv/{s}/30/{x}/' in r['wav'] for r in inp if 'wav' in r)
    fetched.clear()
    assert dx.main(argv) == 0 and not fetched and capsys.readouterr().out.count('already scored, skipped') == 4


def test_dnsmos_refusals(tmp_path, monkeypatch):
    xr, argv, fetched = dnsmos_env(tmp_path, monkeypatch, other=MVC)
    with pytest.raises(SystemExit, match=f'holds a row of {MVC}; the X-mvc-2 rows are of'):
        dx.main(argv)
    xr, argv, fetched = dnsmos_env(tmp_path / 'b', monkeypatch)
    f = xr / 'm' / 't2' / 'metrics' / 'ltc2k_30.jsonl'
    good = f.read_text()
    f.write_text(good + '\n')                                               # not the file the job listed
    with pytest.raises(SystemExit, match='ltc2k_30.jsonl is not the file .*ltc2k.sha256 lists'):
        dx.main(argv)
    wj(f, [r for r in rj(f) if r['system'] == T1])                          # a variant without rows
    (xr / 'ltc2k.sha256').write_text(f'{sha(f)}  m/t2/metrics/ltc2k_30.jsonl\n')
    with pytest.raises(SystemExit, match=f'0 rows of {NR}'):
        dx.main(argv)
    done = xr / 'vctk2k.done'
    done.write_text(done.read_text().replace(ax1.RECORD_SHA256, '0' * 64))
    with pytest.raises(SystemExit, match='vctk2k.done missing or not written under the selection record'):
        dx.main(argv)
    monkeypatch.setattr(dx1, 'DNSMOS_T1_SHA256', '0' * 64)                  # the T1 driver changed
    with pytest.raises(SystemExit, match='differs from the sha256 0000'):
        dx.main(argv)
    assert not fetched


# ── analyze_xmvc2.py: synthetic rows ─────────────────────────

PARAMS = {T1: dict(rate=0.04, sim=0.87, utmos=2.9, src=0.65, e=0.55, e_src=0.19, ovrl=2.80, seed=21),
          NR: dict(rate=0.03, sim=0.89, utmos=3.6, src=0.67, e=0.61, e_src=0.20, ovrl=3.10, seed=22)}
FAIL = 'vctk2k__s01_000__t01'          # a failed mvc_v1_temp1 conversion on a wer_primary VCTK-2k pair


@pytest.fixture(scope='module')
def x_params():
    mp = pytest.MonkeyPatch()
    for k, v in PARAMS.items():
        mp.setitem(tx1.LEVEL_PARAMS, k, v)
    yield
    mp.undo()


def write_world(tmp, fail=(FAIL,)):
    """test_xmvc1.write_world's --mr and --v1 trees and TEST_RESULTS_mvc_v1.json, with an X-mvc-2 tree as --xr."""
    argv, pairs, data = tx1.write_world(tmp)
    xr = tmp / 'x2r'
    for s, ps in pairs.items():
        p = ax.PART[s]
        for x in XS:
            data[s][x] = tx1.system_rows(ps, x, fail if x == T1 else ())
            wj(xr / 'dnsmos' / f'{s}_30_{x}.jsonl', data[s][x]['d'])
            wj(xr / 'dnsmos' / 'input' / f'{s}_30_{x}.jsonl', [{'pair_id': 'x', 'system': x}])
        for f, k in ((f'm/{p}/metrics/{s}_30.jsonl', 'm'), (f'm/{p}/metrics/{s}_30_src.jsonl', 'm_src'),
                     (f'x2/ecapa/{s}_30.jsonl', 'e'), (f'x2/ecapa/{s}_30_src.jsonl', 'e_src'),
                     (f'guard/{s}_30.jsonl', 'g')):
            wj(xr / f, [r for x in XS for r in data[s][x][k]])
        del data[s][tx1.X]
    job_files(xr)
    argv[argv.index('--xr') + 1] = str(xr)
    return argv, pairs, data


def job_files(xr):
    """cfg, snapshot.sha256, done files and lists as the job writes them."""
    v1 = json.loads(REC_CFG.read_text())
    for x in XS:
        (xr / 'cfg').mkdir(parents=True, exist_ok=True)
        (xr / 'cfg' / f'{x}.json').write_text(json.dumps(xc.variant_cfg(v1, x)) + '\n')
    (xr / 'snapshot.sha256').write_text(f'{ax.SNAPSHOT_SHA256}  {v1["run_dir"]}/{v1["ckpt"]}\n'
                                        f'{ax1.R1_STATS_SHA256}  {v1["run_dir"]}/stats.npz\n')
    for s in ax.SETS:
        (xr / f'{s}.done').write_text(f'job 9001 2026-12-16 10:00:00 snapshot sha256 {ax.SNAPSHOT_SHA256} selection '
                                      f'sha256 {ax1.RECORD_SHA256}\n')
    write_lists(xr)


def write_lists(xr):
    for s in ax.SETS:
        fs = [f.format(s=s, p=ax.PART[s]) for f in LISTED if 'conv.done' not in f and '/rows/' not in f]
        (xr / f'{s}.sha256').write_text(''.join(f'{sha(xr / f)}  {f}\n' for f in fs))


@pytest.fixture(scope='module')
def analysed(tmp_path_factory, x_params):
    tmp = tmp_path_factory.mktemp('xa2')
    argv, pairs, data = write_world(tmp)
    assert ax.main(argv) == 0
    out = Path(argv[argv.index('--out') + 1])
    return json.loads(out.with_suffix('.json').read_text()), out.read_text(), pairs, data, argv


ok, capped_wer = tx1.ok, tx1.capped_wer


def test_levels_recomputed_independently(analysed):
    res, md, pairs, data, _ = analysed
    for s in ax.SETS:
        wer_pids = {p['pair_id'] for p in pairs[s] if p['wer_primary']}
        assert list(res['sets'][s]['levels']) == list(res['sets'][s]['guards']) == list(XS) + [MVC]
        for n in XS + (MVC,):
            row, d = res['sets'][s]['levels'][n], data[s][n]
            m, e, dn, g = ok(d['m']), ok(d['e']), ok(d['d']), ok(d['g'])
            assert row['n_rows'] == len(pairs[s]) and row['fail'] == (1 if (n, s) == (T1, 'vctk2k') else 0)
            want = {'wer': capped_wer(m, wer_pids), 'sim': np.mean([r['sim_wavlm'] for r in m.values()]),
                    'utmos': np.mean([r['utmos'] for r in m.values()]),
                    'sim_src': np.mean([r['sim_wavlm'] for r in d['m_src']]),
                    'ecapa_sim': np.mean([r['sim_ecapa'] for r in e.values()]),
                    'dnsmos_ovrl': np.mean([r['OVRL'] for r in dn.values()]),
                    'dnsmos_p808': np.mean([r['P808'] for r in dn.values()])}
            for q, v in want.items():
                x = row[q]
                assert x['est'] == pytest.approx(v, abs=1e-12), (s, n, q)
                assert x['lo'] <= x['est'] <= x['hi'] and x['B'] == stats.B and x['mode'] == at.MODE[s]
            assert res['sets'][s]['guards'][n]['hnr']['est'] == pytest.approx(np.mean([r['hnr'] for r in g.values()]))
            part = md.split(f'## {s}, 30 s')[1].splitlines()
            line = next(x for x in part if x.startswith(f'| {n} | {len(pairs[s])} '))
            assert f' {row["utmos"]["est"]:.3f} [{row["utmos"]["lo"]:.3f}, {row["utmos"]["hi"]:.3f}] ' in line


def test_differences_recomputed_independently(analysed):
    res, md, pairs, data, _ = analysed
    for s in ax.SETS:
        hs = res['sets'][s]['differences']
        assert [(h['sys_a'], h['quantity'], h['sys_b']) for h in hs] == [(x, q, MVC) for x in XS for q in ax1.DIFFS]
        for h in hs:
            x, q = h['sys_a'], h['quantity']
            a, b = data[s][x], data[s][MVC]
            ma, mb, ea, eb = ok(a['m']), ok(b['m']), ok(a['e']), ok(b['e'])
            both = set(ma) & set(mb)
            wer_pids = {p['pair_id'] for p in pairs[s] if p['wer_primary']} & both
            want = {'wer': lambda: capped_wer(ma, wer_pids) - capped_wer(mb, wer_pids),
                    'sim': lambda: np.mean([ma[k]['sim_wavlm'] - mb[k]['sim_wavlm'] for k in both]),
                    'utmos': lambda: np.mean([ma[k]['utmos'] - mb[k]['utmos'] for k in both]),
                    'ecapa_sim': lambda: np.mean([ea[k]['sim_ecapa'] - eb[k]['sim_ecapa'] for k in both]),
                    'dnsmos_ovrl': lambda: np.mean([ok(a['d'])[k]['OVRL'] - ok(b['d'])[k]['OVRL'] for k in both])}[q]()
            assert h['est'] == pytest.approx(want, abs=1e-12), (s, x, q)
            assert h['lo'] <= h['est'] <= h['hi'] and h['mode'] == at.MODE[s] and h['B'] == stats.B
            n_fail = 1 if (s, x) == ('vctk2k', T1) else 0
            assert (h['fail_a'], h['fail_b']) == (n_fail, 0) and ('worst_case' in h) == bool(n_fail)
            d = at.digits(q)
            assert f'| {x} | {h["label"]} | {h["a"]:.{d}f} | {h["b"]:.{d}f} | {h["est"]:.{d}f} ' \
                   f'[{h["lo"]:.{d}f}, {h["hi"]:.{d}f}] |' in md
    # the direction: a variant with lower UTMOS than mvc_v1 has a negative difference
    h = next(h for h in res['sets']['ltc2k']['differences'] if (h['sys_a'], h['quantity']) == (T1, 'utmos'))
    assert h['hi'] < 0 and h['a'] < h['b']


def test_nl_as_analyze_mvc_defines_it(analysed):
    res, md, pairs, data, _ = analysed
    by = {x: tx1.by_pid(data['vctk2k'][x]['m_src']) for x in XS + (MVC, 'target_copy')}
    assert list(res['nl']) == list(stats.STRATA)
    for g, r in res['nl'].items():
        pids = [p['pair_id'] for p in pairs['vctk2k'] if p['P'] and stats.stratum(p['genders']) == g]
        assert r['n_pairs_P'] == len(pids) and r['n_no_source_E'] == 0 and set(r['diff']) == set(XS)
        for x in XS + (MVC,):
            want = np.mean([by[x][k]['sim_wavlm'] - by['target_copy'][k]['sim_wavlm'] for k in pids if k in by[x]])
            assert r['levels'][x]['est'] == pytest.approx(want, abs=1e-12)
            assert r['levels'][x]['target_copy_failures'] == 0
        for x in XS:
            common = [k for k in pids if k in by[x]]
            assert r['diff'][x]['est'] == pytest.approx(np.mean([by[x][k]['sim_wavlm'] - by[MVC][k]['sim_wavlm']
                                                                 for k in common]), abs=1e-12)
            d = r['diff'][x]
            assert f'| {g} | {len(pids)} (0) | {x} | {am.civ(r["levels"][x])} | {am.civ(d)} | {d["n"]} ' \
                   f'({d["fail_a"]}/0) |' in md
        assert f'| {g} | {len(pids)} (0) | {MVC} | {am.civ(r["levels"][MVC])} | – | – |' in md


def test_no_p_value_holm_or_decision_and_the_header(analysed):
    res, md, _, _, _ = analysed
    assert not tx1.keys(res) & tx1.FORBIDDEN_KEYS
    for word in ('holm', 'p value', 'p-value', '| p |', 'reject', 'favour', 'better', 'worse', 'significan', 'improv'):
        assert word not in md.lower(), word
    head = md.split('## vctk2k')[0]
    for x in ('# Exploratory addition X-mvc-2', '**Exploratory (§9).**', '**Descriptive only.**',
              'nothing here is a test or a decision', 'never replaces or relabels a mvc_v1 result',
              '(`temp` 0.0 → 1.0)', '(`relax` 0.15 → 0.0)', 'configurations R2 did not choose are not run',
              f'B = {stats.B}, seed {stats.SEED}: VCTK-2k independent, LTC-2k linked'):
        assert x in head, x
    assert res['changed'] == {T1: ['temp', 0.0, 1.0], NR: ['relax', 0.15, 0.0]}
    assert res['analyze_mvc_sha256'] == ax1.ANALYZE_MVC_SHA256 and res['frozen'] == am.FROZEN
    # X-mvc-2: 2 cfgs, snapshot.sha256, and per set 2 metrics, 2 ECAPA, 2 DNSMOS, 1 guard, 1 list
    assert (len(res['inputs']['x_mvc_2']), len(res['inputs']['t1']), len(res['inputs']['other'])) == (19, 17, 2)
    assert set(res['done']) == {'X-mvc-2 vctk2k', 'X-mvc-2 ltc2k', 'MimiFlow-VC T1 part t1', 'MimiFlow-VC T1 part t2',
                                'journal job M part t1'}
    env = dict(x.split('=', 1) for x in (MVC_DIR / 'mvc_selection.env').read_text().split())
    assert ax.SNAPSHOT_SHA256 == env['SNAPSHOT_SHA256']


def test_refusals(tmp_path, analysed, monkeypatch):
    argv = analysed[4]
    with pytest.raises(SystemExit, match='an earlier output is never overwritten'):
        ax.main(argv)
    with monkeypatch.context() as mp:                                       # not the record's mvc_v1.json
        mp.setattr(ax1, 'MVC_V1_CFG_SHA256', '0' * 64)
        with pytest.raises(SystemExit, match='not the record'):
            ax.check_cfg(argv[argv.index('--xr') + 1], str(REC_CFG))

    def run(edit):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        a, _, _ = write_world(d)
        edit(d / 'x2r', d)
        return ax.main(a)

    def change(f, fn, relist=True):
        def edit(xr, _):
            wj(xr / f, fn(rj(xr / f)))
            if relist:
                write_lists(xr)
        return edit

    def replace(f, a, b):
        def edit(xr, _):
            t = (xr / f).read_text()
            assert a in t
            (xr / f).write_text(t.replace(a, b))
            if f.startswith('cfg') or f.startswith('snap'):
                write_lists(xr)
        return edit
    for edit, msg in (
            (change('m/t1/metrics/vctk2k_30.jsonl', lambda r: r + [dict(r[1], system=MVC)]), f'holds rows of .*{MVC}'),
            (change('m/t2/metrics/ltc2k_30.jsonl', lambda r: r[1:]), f'ltc2k m {T1}: .* rows for'),
            (change('dnsmos/ltc2k_30_mvc_v1_norelax.jsonl', lambda r: r[1:]), f'ltc2k dnsmos {NR}: .* rows for'),
            (change('guard/vctk2k_30.jsonl', lambda r: r[1:]), f'vctk2k guard {T1}: .* rows for'),
            (change('x2/ecapa/vctk2k_30_src.jsonl', lambda r: r[:-1]), f'ECAPA {NR}@src: no row on 1'),
            (change('guard/ltc2k_30.jsonl', lambda r: r[::-1], relist=False), 'is not the file .*ltc2k.sha256 lists'),
            (replace('cfg/mvc_v1_temp1.json', '"cfg": 1.0', '"cfg": 0.0'), 'not mvc_v1.json with temp 1.0 and nothing'),
            (replace('cfg/mvc_v1_norelax.json', '"relax": 0.0', '"relax": 0.15'), 'not mvc_v1.json with relax 0.0'),
            (replace('snapshot.sha256', 'ema_0200000', 'ema_0150000'), "does not name mvc_v1's snapshot"),
            (replace('snapshot.sha256', ax1.R1_STATS_SHA256, '0' * 64), "does not name mvc_v1's snapshot"),
            (replace('ltc2k.done', ax.SNAPSHOT_SHA256, '0' * 64), 'does not name the snapshot sha256'),
            (lambda xr, _: (xr / 'ltc2k.done').unlink(), 'ltc2k.done missing'),
            (lambda xr, _: (xr / 'vctk2k.sha256').write_text(''.join(
                x for x in open(xr / 'vctk2k.sha256') if 'guard/' not in x)), 'not listed with their sha256'),
            (lambda _, d: wj(d / 'mr/dnsmos/ltc2k_30_mvc_v1.jsonl', rj(d / 'mr/dnsmos/ltc2k_30_mvc_v1.jsonl')[1:]),
             'are not inputs of')):
        with pytest.raises(SystemExit, match=msg):
            run(edit)


# ── analyze_xmvc2.py: the T1 and X-mvc-1 rows on this Mac ────

MR, V1, T1_RESULTS = tx1.MR, tx1.V1, tx1.T1_RESULTS
XMVC1 = MVC_DIR / 'EXPLORATORY_XMVC1_v1.json'


@pytest.mark.skipif(not (MR / 'xmvc1' / 'guard' / 'ltc2k_30.jsonl').exists() or not T1_RESULTS.exists(),
                    reason='the T1 and X-mvc-1 rows are not on this machine')
def test_real_rows_give_the_published_numbers(tmp_path, capsys):
    """main() with X-mvc-1's rows relabelled mvc_v1_temp1 and T1's mvc_v1 rows relabelled mvc_v1_norelax, against the
    real T1 files: the first gives every level, guard, difference and NL that EXPLORATORY_XMVC1_v1.json reports for
    mvc_r1x300, the second mvc_v1's own numbers and differences of exactly 0."""
    xr = tmp_path / 'xr'

    def relabel(path, a, b):
        return [dict(r, system=r['system'].replace(a, b, 1)) for r in rj(path) if r['system'].split('@')[0] == a]
    for s in ax.SETS:
        p = ax.PART[s]
        for f in (f'm/{p}/metrics/{s}_30.jsonl', f'm/{p}/metrics/{s}_30_src.jsonl', f'x2/ecapa/{s}_30.jsonl',
                  f'x2/ecapa/{s}_30_src.jsonl', f'guard/{s}_30.jsonl'):
            wj(xr / f, relabel(MR / 'xmvc1' / f, tx1.X, T1) + relabel(MR / f, MVC, NR))
        wj(xr / 'dnsmos' / f'{s}_30_{T1}.jsonl', relabel(MR / 'xmvc1' / 'dnsmos' / f'{s}_30_{tx1.X}.jsonl', tx1.X, T1))
        wj(xr / 'dnsmos' / f'{s}_30_{NR}.jsonl', relabel(MR / 'dnsmos' / f'{s}_30_{MVC}.jsonl', MVC, NR))
    job_files(xr)
    out = tmp_path / 'X.md'
    assert ax.main(['--xr', str(xr), '--mr', str(MR), '--v1', str(V1), '--t1', str(T1_RESULTS), '--out', str(out)]) == 0
    capsys.readouterr()
    res, pub = json.loads(out.with_suffix('.json').read_text()), json.loads(XMVC1.read_text())
    for s in ax.SETS:
        a, b = res['sets'][s], pub['sets'][s]
        for part in ('levels', 'guards'):
            assert a[part][T1] == b[part][tx1.X] and a[part][NR] == a[part][MVC] == b[part][MVC], (s, part)
        strip = ('id', 'sys_a', 'sys_b')
        got = [{k: v for k, v in h.items() if k not in strip} for h in a['differences'] if h['sys_a'] == T1]
        assert got == [{k: v for k, v in h.items() if k not in strip} for h in b['differences']]
        for h in a['differences']:
            if h['sys_a'] == NR:
                assert (h['est'], h['lo'], h['hi'], h['fail_a'], h['fail_b']) == (0, 0, 0, 0, 0), (s, h['quantity'])
    for g, r in res['nl'].items():
        q = pub['nl'][g]
        assert r['levels'][T1] == q[tx1.X] and r['levels'][NR] == r['levels'][MVC] == q[MVC]
        assert r['diff'][T1] == q['diff']
        assert (r['n_pairs_P'], r['n_no_source_E']) == (q['n_pairs_P'], q['n_no_source_E'])
        assert (r['diff'][NR]['est'], r['diff'][NR]['lo'], r['diff'][NR]['hi']) == (0, 0, 0)
