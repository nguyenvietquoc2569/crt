"""Tests of X-mvc-4 (DEVIATIONS_mvc_v1.md, "X-mvc-4"; mvc/ANALYSIS_PLAN_mvc_v1.md §9 on later test-set runs), a second
training run and its network on the test sets:
  - mvc/jobs/job_xmvc4_train.slurm end to end on a synthetic ceai tree, with a train.py simulator that has the real
    argument parser: the decision and the frozen code and settings come first, the training control must repeat R1's
    log and statistics, only the seed and the folder differ from R1, a stopped job resumes, nothing of R1 is touched;
  - mvc/jobs/job_xmvc4.slurm end to end on test_xmvc2.World's tree: the T1 commands on the second network only, written
    only under $X, with the snapshot the training named;
  - xmvc4_check.py, submit_xmvc4.sh and mvc/analysis/dnsmos_xmvc4.py;
  - mvc/analysis/analyze_xmvc4.py on synthetic rows (levels, differences, NL and every comparison with another system
    recomputed independently, no p value or decision in the output, the refusals) and, where the T1 and X-mvc-1 rows are
    on this Mac, on X-mvc-1's rows and mvc_v1's own rows relabelled as the second network's."""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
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
import analyze_xmvc4 as ax  # noqa: E402
import dnsmos_t1 as dt  # noqa: E402
import dnsmos_xmvc1 as dx1  # noqa: E402
import dnsmos_xmvc4 as dx  # noqa: E402
import stats  # noqa: E402
import test_analyze_mvc as tam  # noqa: E402
import test_dnsmos_t1 as tdt  # noqa: E402
import test_t1_jobs as t1t  # noqa: E402
import test_xmvc1 as tx1  # noqa: E402
import test_xmvc2 as tx2  # noqa: E402
import xmvc4_check as xc  # noqa: E402

SENTINEL, sha, wj, rj = t1t.SENTINEL, t1t.sha, t1t.wj, t1t.rj
X, MVC, CRT, SRC, SETS = ax.X, am.MVC, am.CRT, am.SRC, am.SETS
TRAIN_JOB, JOB = 'job_xmvc4_train.slurm', 'job_xmvc4.slurm'
DECISION = '\n## X-mvc-4 (16 Dec 2026, exploratory, §9)\n\n- Decided.\n'
REC_CFG = tx2.REC_CFG
_src = (MVC_DIR / 'train.py').read_text()
PARSE = ast.get_source_segment(_src, next(n for n in ast.parse(_src).body
                                          if isinstance(n, ast.FunctionDef) and n.name == 'parse'))
_ns = {'argparse': argparse, '__doc__': None}
exec(PARSE, _ns)
parse = _ns['parse']                     # train.py's own parser, without its torch import


def problems(fn, *args):
    P = xc.tc.Problems()
    fn(*args, P)
    return P


# ── the training job end to end ──────────────────────────────

SIM_TRAIN = 'import argparse, json, os, sys\nfrom pathlib import Path\nimport numpy as np\n\n\n' + PARSE + '''


def main():
    a, e = parse(), lambda k: float(os.environ.get(k, 0))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(a), indent=1))
    if not (out / 'stats.npz').exists():
        np.savez(out / 'stats.npz', mean=np.arange(4) + a.seed + e('SIM_STATS'), std=np.ones(4))
    last = out / 'last.pt'
    step = int(last.read_text()) if last.exists() else 0
    with open(out / 'train.log', 'a') as f:
        while step < a.steps:
            step += a.log_every
            f.write(json.dumps(dict(step=step, loss=2 / (1 + step / 1e4) + 0.01 * a.seed + e('SIM_DRIFT'),
                                    lr=a.lr * min(1, (step + 1) / a.warmup),
                                    batch=40 + step // 100 % 7 + int(e('SIM_ORDER')), seq=600 + a.seed)) + '\\n')
            if step % a.val_every == 0:
                f.write(json.dumps(dict(step=step, val_loss_ema=1.5, val_loss=1.6)) + '\\n')
            if step % a.ckpt_every == 0 or step == a.steps:
                last.write_text(str(step))
            if step % a.snap_every == 0:
                (out / f'ema_{step:07d}.pt').write_text(f'weights of seed {a.seed} at {step}')
            if a.seed and step == e('SIM_STOP'):
                sys.exit(1)
    (out / 'ema_last.pt').write_text('weights')


if __name__ == '__main__':
    main()
'''
R1_ARGV = ('--train_dirs /d/a,/d/b --val_dirs /d/dev --d 768 --layers 16 --steps 200000 --sampler prompt --pos '
           'segment_random --spk 192 --p_drop_cond 0.15 --p_drop_spk 0.10 --ada_single --whisper 1 --tau_dist uniform '
           '--lr 1.5e-4 --warmup 5000 --sched const_tail --beta2 0.99 --ema 0.9999 --snap_every 10000 --sample_every '
           '20000 --exclude_utts /d/exclude.txt --exclude_pairs /d/dev.jsonl,/d/vctk2k.jsonl --max_hours 70 --tokens '
           '32000').split()


class TrainWorld:
    """$WORK_DIR/mvc with the simulator as train.py, its frozen list and the log, and R1's run made by the simulator,
    its args.json without the options that train.py gained later."""

    def __init__(self, tmp, log=DECISION):
        self.tmp, self.n_job = tmp, 500
        self.C, self.M = tmp / 'w' / 'mvc', tmp / 'w' / 'data_storage' / 'mvc'
        self.X, self.R1, self.RUN = self.M / 'xmvc4', self.M / 'runs' / 'r1', self.M / 'runs' / 'r1s1'
        (self.C / 'jobs').mkdir(parents=True)
        for f in ('xmvc4_check.py', 't1_check.py'):
            (self.C / 'jobs' / f).symlink_to(t1t.JOBS / f)
        (self.C / 'train.py').write_text(SIM_TRAIN)
        for f in xc.CODE[1:]:
            (self.C / f).write_text(f'# {f} stub\n')
        subprocess.run([sys.executable, str(self.C / 'train.py'), *R1_ARGV, '--out', str(self.R1)], check=True)
        ref = self.R1 / 'args.json'
        ref.write_text(json.dumps({k: v for k, v in json.loads(ref.read_text()).items() if k not in xc.OFF}, indent=1))
        (self.C / 'FREEZE_mvc_v1.sha256').write_text(
            '# Section 1\n' + ''.join(f'{sha(self.C / f)}  mvc/{f}\n' for f in xc.CODE) + f'{sha(ref)}  {ref}\n')
        (self.C / 'DEVIATIONS_mvc_v1.md').write_text('# log\n' + log)
        self.calls_file = tmp / 'calls.txt'
        (tmp / 'env.sh').write_text(f'''WORK_DIR={tmp}/w
MVC={self.M}
python() {{
  [ "$1" = -u ] && shift
  echo "$*" >> {self.calls_file}
  {sys.executable} "$@"
}}
''')

    def run(self, **env):
        text = (t1t.JOBS / TRAIN_JOB).read_text()
        assert text.count(t1t.ENV_LINE) == 1
        script = self.tmp / 'run_train.sh'
        script.write_text(text.replace(t1t.ENV_LINE, f'source {self.tmp}/env.sh'))
        self.n_job += 1
        e = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        e.update(env, SLURM_JOB_ID=str(self.n_job), PYTHONDONTWRITEBYTECODE='1')
        p = subprocess.run(['bash', str(script)], capture_output=True, text=True, env=e)
        return p.returncode, p.stdout + p.stderr

    def steps(self):
        """The job's python calls in order: train.py, or the subcommand of xmvc4_check.py."""
        lines = self.calls_file.read_text().splitlines() if self.calls_file.exists() else []
        self.calls_file.unlink(missing_ok=True)
        return ['train' if x.split()[0].endswith('/train.py') else x.split()[1] for x in lines]

    def tree(self):
        """sha256 of every file outside $X and the second run."""
        return {str(p): sha(p) for p in (self.tmp / 'w').rglob('*')
                if p.is_file() and not {self.X, self.RUN} & set(p.parents)}


def test_training_job_end_to_end(tmp_path):
    w = TrainWorld(tmp_path)
    before = w.tree()
    rc, out = w.run()
    assert rc == 0, out
    assert w.steps() == ['code', 'args', 'train', 'repeat', 'args', 'train', 'trained']    # the control first
    r1 = json.loads((w.R1 / 'args.json').read_text())
    assert not set(r1) & set(xc.OFF) and (r1['seed'], r1['steps']) == (0, 200000)
    for d, change in ((w.X / 'control', dict(steps=300)), (w.RUN, dict(seed=1))):
        assert json.loads((d / 'args.json').read_text()) == {**xc.OFF, **r1, **change, 'out': str(d)}
    assert 'training control: steps 100, 200, 300 of R1 repeated, largest difference in loss 0.00e+00 -> pass' in out
    assert sorted(p.name for p in (w.X / 'control').iterdir()) == ['args.json', 'stats.npz', 'train.log']
    snap = w.RUN / 'ema_0200000.pt'
    assert snap.read_text() == 'weights of seed 1 at 200000'
    assert re.fullmatch(rf'job {w.n_job} \d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d snapshot sha256 {sha(snap)}\n',
                        (w.X / 'train.done').read_text())
    assert "200000 steps with R1's settings and seed 1, 0 restarts" in out
    assert w.tree() == before
    rc, out = w.run()
    assert rc == 1 and 'train.done exists' in out and not w.steps()


def test_training_job_refusals(tmp_path):
    w = TrainWorld(tmp_path, log='\nX-mvc-4 is mentioned, not decided\n')
    rc, out = w.run()
    assert rc == 1 and 'has no section X-mvc-4: log the decision first' in out and not w.steps() and not w.X.exists()
    w = TrainWorld(tmp_path / 'b')
    good = (w.C / 'model.py').read_text()
    (w.C / 'model.py').write_text('# changed\n')
    rc, out = w.run()
    assert rc == 1 and 'mvc/model.py: ' in out and 'nothing trained' in out and w.steps() == ['code']
    (w.C / 'model.py').write_text(good)
    ref = w.R1 / 'args.json'
    ref.write_text(ref.read_text().replace('"lr": 0.00015', '"lr": 0.0002'))
    rc, out = w.run()
    assert rc == 1 and 'args.json has sha256' in out and 'nothing trained' in out and w.steps() == ['code', 'args']
    assert not w.RUN.exists()


@pytest.mark.parametrize('env, msg', ((dict(SIM_DRIFT='0.0021'), 'step 100: loss 1.98230, R1 1.98020: further apart'),
                                      (dict(SIM_ORDER='1'), 'step 100: batch 42, R1 41'),
                                      (dict(SIM_STATS='0.001'), 'does not hold the statistics of')))
def test_nothing_is_trained_when_the_control_does_not_repeat_r1(tmp_path, env, msg):
    w = TrainWorld(tmp_path)
    rc, out = w.run(**env)
    assert rc == 1 and msg in out and '-> FAIL' in out and 'nothing trained; find the cause' in out
    assert w.steps() == ['code', 'args', 'train', 'repeat'] and not w.RUN.exists() and not (w.X / 'train.done').exists()
    rc, out = w.run(SIM_DRIFT='0.0019')                                    # inside the tolerance
    assert rc == 0 and 'largest difference in loss 1.90e-03 -> pass' in out


def test_training_job_resumes(tmp_path):
    w = TrainWorld(tmp_path)
    rc, out = w.run(SIM_STOP='120500')                                     # 500 steps after the last checkpoint
    assert rc == 1 and 'resubmit to continue' in out and not (w.X / 'train.done').exists()
    assert w.steps()[-1] == 'train'
    rc, out = w.run()
    assert rc == 0 and w.steps() == ['code', 'args', 'train', 'trained'] and '1 restarts' in out   # no second control
    assert (w.X / 'train.done').exists()


def test_training_job_follows_the_ceai_rules():
    s, r1 = ((t1t.JOBS / f).read_text() for f in (TRAIN_JOB, 'job_r1.slurm'))
    sb = [[x for x in t.splitlines() if x.startswith('#SBATCH') and '--job-name' not in x and 'logs/' not in x]
          for t in (s, r1)]
    assert sb[0] == sb[1] and '#SBATCH --time=72:00:00' in sb[0]           # R1's resources
    assert '#SBATCH --job-name=mvc_xmvc4_train' in s


# ── xmvc4_check.py ───────────────────────────────────────────

R1_REAL = REPO / 'paper/mimi_vc/manuscript/03_results/sources_ceai/runs/r1/args.json'


def test_command_passes_r1s_settings_unchanged():
    r1 = {k: v for k, v in vars(parse([*R1_ARGV, '--out', '/r/r1'])).items() if k not in xc.OFF}
    argv = xc.command(r1, parse, seed=1, out='/r/r1s1')
    assert vars(parse(argv)) == {**xc.OFF, **r1, 'seed': 1, 'out': '/r/r1s1'}
    with pytest.raises(ValueError, match='cannot be passed as one word'):
        xc.command(dict(r1, exclude_utts='/d/a b.txt'), parse, seed=1)
    with pytest.raises(ValueError, match='cannot be passed as one word'):
        xc.command(dict(r1, exclude_utts=''), parse, seed=1)
    with pytest.raises(ValueError, match=r"reads \['rewarm'\] differently"):
        xc.command(r1, lambda v: argparse.Namespace(**dict(vars(parse(v)), rewarm=5)), seed=1)


@pytest.mark.skipif(not R1_REAL.exists(), reason="R1's args.json is not on this machine")
def test_command_on_the_real_settings():
    """R1's frozen args.json: the later options of train.py are exactly OFF, at the parser's defaults."""
    name = '/datastore/ceai/crt/mimi_vc/data_storage/mvc/runs/r1/args.json'
    assert sha(R1_REAL) == xc.frozen(MVC_DIR / 'FREEZE_mvc_v1.sha256')[name]
    r1 = json.loads(R1_REAL.read_text())
    default = vars(parse('--train_dirs a --val_dirs b --out c'.split()))
    assert {k: default[k] for k in set(default) - set(r1)} == xc.OFF
    out = f'{os.path.dirname(r1["out"])}/r1s1'
    got = vars(parse(xc.command(r1, parse, seed=1, out=out)))
    assert {k: (r1.get(k), v) for k, v in got.items() if k not in xc.OFF and v != r1[k]} == {
        'seed': (0, 1), 'out': (r1['out'], out)}


def test_frozen_training_code_is_the_code_here():
    assert problems(xc.code, str(MVC_DIR / 'FREEZE_mvc_v1.sha256'), str(MVC_DIR)) == []


def test_trained_refuses_another_setting_or_an_unfinished_log(tmp_path, capsys):
    w = TrainWorld(tmp_path)
    assert w.run()[0] == 0
    args = (str(w.RUN), str(w.R1 / 'args.json'), str(w.C / 'FREEZE_mvc_v1.sha256'), 1, 200000)
    capsys.readouterr()
    assert problems(xc.trained, *args) == []
    assert capsys.readouterr().out.splitlines()[-1] == f'snapshot sha256 {sha(w.RUN / "ema_0200000.pt")}'
    a = w.RUN / 'args.json'
    good = a.read_text()
    a.write_text(good.replace('"p_drop_spk": 0.1', '"p_drop_spk": 0.2'))
    assert any("in ['p_drop_spk'], not in seed and out only" in p for p in problems(xc.trained, *args))
    a.write_text(good)
    log = w.RUN / 'train.log'
    log.write_text('\n'.join(log.read_text().splitlines()[:-5]) + '\n')
    assert any('not every 100th up to 200000' in p for p in problems(xc.trained, *args))
    (w.RUN / 'ema_0200000.pt').unlink()
    assert any('ema_0200000.pt missing' in p for p in problems(xc.trained, *args))


def test_cfg_and_snapshot(tmp_path, capsys):
    v1 = json.loads(REC_CFG.read_text())
    run, out = tmp_path / 'runs' / 'r1s1', tmp_path / 'cfg' / f'{X}.json'
    assert problems(xc.build_cfg, str(REC_CFG), str(run), str(out)) == []
    assert json.loads(out.read_text()) == dict(v1, run_dir=str(run)) and v1['run_dir'] != str(run)
    assert 'the other 25 keys unchanged' in capsys.readouterr().out
    assert problems(xc.build_cfg, str(REC_CFG), str(run), str(out)) == []                 # a resubmission
    out.write_text(json.dumps(dict(v1, run_dir=str(run), temp=1.0)) + '\n')
    assert any('exists and differs' in p for p in problems(xc.build_cfg, str(REC_CFG), str(run), str(out)))
    assert any('not a mode convert cfg of another run' in p
               for p in problems(xc.build_cfg, str(REC_CFG), v1['run_dir'], str(tmp_path / 'b.json')))
    run.mkdir(parents=True)
    snap, st, done, lst = run / 'ema_0200000.pt', run / 'stats.npz', tmp_path / 'train.done', tmp_path / 's.sha256'
    args = (str(snap), str(st), str(done), str(lst))
    snap.write_bytes(b'weights')
    assert len(problems(xc.snapshot, *args)) == 2                                         # stats.npz and train.done
    st.write_bytes(b'statistics')
    done.write_text(f'job 1 2026-12-18 00:00:00 snapshot sha256 {"0" * 64}\n')
    assert any('not the one' in p for p in problems(xc.snapshot, *args)) and not lst.exists()
    done.write_text(f'job 1 2026-12-18 00:00:00 snapshot sha256 {sha(snap)}\n')
    assert problems(xc.snapshot, *args) == []
    assert lst.read_text() == f'{sha(snap)}  {snap}\n{sha(st)}  {st}\n'


# ── the test-set job end to end ──────────────────────────────

PRE = ['selection', 'frozen', 'x4_cfg', 'x4_snapshot', 'run_mvc', 'x2_repro']
CONV, SCORE = tx2.CONV, tx2.SCORE
LISTED = (f'cfg/{X}.json', 'snapshot.sha256', f'conv/{{s}}.{X}.conv.done', 'm/{p}/rows/{s}_30.jsonl',
          'm/{p}/rows/{s}_30_src.jsonl', 'm/{p}/metrics/{s}_30.jsonl', 'm/{p}/metrics/{s}_30_src.jsonl',
          'x2/ecapa/{s}_30.jsonl', 'x2/ecapa/{s}_30_src.jsonl', 'guard/{s}_30.jsonl')


class World(tx2.World):
    """test_xmvc2.World with the second run's snapshot, its own stats.npz and the training's done file, the X-mvc-4
    decision in the log, and a run_mvc.py simulator that names the snapshot of its cfg."""

    def __init__(self, tmp, log=DECISION, trained=True, **kw):
        super().__init__(tmp, log=log, **kw)
        (self.C / 'jobs' / 'xmvc4_check.py').symlink_to(t1t.JOBS / 'xmvc4_check.py')
        self.X, self.run_dir = self.M / 'xmvc4', self.M / 'runs' / 'r1s1'
        self.run_dir.mkdir(parents=True)
        self.snap2, self.stats2 = self.run_dir / 'ema_0200000.pt', self.run_dir / 'stats.npz'
        self.snap2.write_bytes(b'weights of seed 1')
        self.stats2.write_bytes(b'mean and std of the second run')
        for f, a, b in (('sim.py', tx1.SIM_CK, tx1.SIM_CK_X),
                        ('env.sh', '*/xmvc2_check.py|', '*/xmvc2_check.py|*/xmvc4_check.py|')):
            text = (tmp / f).read_text()
            assert text.count(a) == 1
            (tmp / f).write_text(text.replace(a, b))
        if trained:
            self.X.mkdir()
            (self.X / 'train.done').write_text(f'job 9 2026-12-18 00:00:00 snapshot sha256 {sha(self.snap2)}\n')

    def runx(self, **env):
        keep, tx2.JOB = tx2.JOB, JOB
        try:
            return super().runx(**env)
        finally:
            tx2.JOB = keep


def kinds(calls):
    out = []
    for x in calls:
        tool = os.path.basename(x.split()[0])
        out += ['x4_' + x.split()[1]] if tool == 'xmvc4_check.py' else tx2.kinds([x])
    return out


def tool_calls(w, s, part, job):
    """The job's run_mvc.py, lab_rows.py, metrics.py, score_ecapa.py and acoustic_guard.py command lines on set s: the
    control pairs with mvc_v1.json first, then T1's commands with $X's paths on the second network."""
    J, x, wavlm = w.J, w.X, f'{w.J}/models/wavlm-base-plus-sv'
    ecapa = (f'{J}/score_ecapa.py --model_dir {w.DS}/models/spkrec-ecapa-voxceleb --savedir {x}/x2/ecapa_model_{s} '
             f'--device cuda')
    drift = f'{x}/drift/{{}}_xmvc4_{s}_job{job}_r0_{{}}.jsonl'
    se = f' --source_e {J}/pairs/vctk2k_source_E.json' if s == 'vctk2k' else ''

    def conv(name, cfg, out, more=''):
        return (f'{w.C}/run_mvc.py --journal {J} --pairs {J}/pairs/{s}.jsonl --set {s} --budget 30 --name {name} --cfg '
                f'{cfg.read_text().strip()} --out_dir {out}{more} --device cuda')
    m = f'{x}/m/{part}'
    return [conv(MVC, w.cfg_dir / 'mvc_v1.json', f'{x}/repro/job{job}_r0', ' --max_pairs 4'),
            conv(X, x / 'cfg' / f'{X}.json', f'{x}/conv'),
            f'{ecapa} --smoke',
            f'{ecapa} --systems faiss,crt_tau0.4,cand_pm18_rq,knnvc,freevc,seedvc,facodec,source_copy,target_copy '
            f'--rows {drift.format("ecapa", "rows")} --out {drift.format("ecapa", "vctk2k_30")}',
            f'{J}/metrics.py --in_jsonl {J}/v1/m/t1/rows/vctk2k_30.jsonl --out_jsonl {drift.format("m", "vctk2k_30")} '
            f'--max_rows 32 --metrics mcd,wer,sim,secs,utmos --whisper_models large-v3,base --wavlm_model {wavlm} '
            f'--device cuda',
            f'{J}/lab_rows.py --pairs {J}/pairs/{s}.jsonl{se} --manifest {x}/conv/{s}/30/{X}/manifest.jsonl --out '
            f'{m}/rows/{s}_30.jsonl',
            f'{J}/metrics.py --in_jsonl {m}/rows/{s}_30.jsonl --out_jsonl {m}/metrics/{s}_30.jsonl '
            f'--metrics mcd,wer,sim,secs,utmos --whisper_models large-v3,base --wavlm_model {wavlm} --device cuda',
            f'{J}/metrics.py --in_jsonl {m}/rows/{s}_30_src.jsonl --out_jsonl {m}/metrics/{s}_30_src.jsonl '
            f'--metrics sim,secs --wavlm_model {wavlm} --device cuda',
            f'{ecapa} --systems {X} --rows {m}/rows/{s}_30.jsonl --out {x}/x2/ecapa/{s}_30.jsonl',
            f'{ecapa} --systems {X} --rows {m}/rows/{s}_30_src.jsonl --out {x}/x2/ecapa/{s}_30_src.jsonl',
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
        assert kinds(calls) == PRE + CONV + SCORE                          # control first, drift checks before scores
        assert [c for c in calls if os.path.basename(c.split()[0]) in tx1.TOOLS] == tool_calls(w, s, part, w.n_job)
        assert f'{w.T}/conv/{s}/30/mvc_v1/manifest.jsonl converted again with mvc_v1.json: identical audio on 4 -> ' \
               f'pass' in out
        assert f'conv {s} 30 s {X}: {n} rows for {n} pairs, 0 failed' in out
        assert {r['system'] for r in rj(w.X / 'conv' / s / '30' / X / 'manifest.jsonl')} == {X}
        assert rj(w.X / 'conv' / s / '30' / X / 'runs.jsonl')[0]['conv_cfg']['describe']['checkpoints'] == \
            {str(w.snap2): sha(w.snap2)}
        assert f'{s}_30: {n} metric rows (1 systems x {n} pairs), 0 shortfall rows, 0 failed conversions' in out
        assert f'ECAPA {s}_30: {n} rows (1 systems x {n} pairs), 0 errors' in out
        tail = f'snapshot sha256 {sha(w.snap2)} selection sha256 {sha(w.record)}'
        for f in (f'{s}.done', f'conv/{s}.{X}.conv.done'):
            assert re.fullmatch(rf'job {w.n_job} \d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d {tail}\n', (w.X / f).read_text()), f
        for f in LISTED[3:]:
            assert {r['system'].split('@')[0] for r in rj(w.X / f.format(s=s, p=part))} == {X}, f
        assert (w.X / f'{s}.sha256').read_text() == ''.join(
            f'{sha(w.X / f)}  {f}\n' for f in (x.format(s=s, p=part) for x in LISTED))
    assert w.tree() == before                                              # nothing written outside $X
    assert not list(w.X.rglob('*.summary.json')) and not list((w.X / 'tmp').iterdir())   # §8.3: deleted unread
    v1, cfg = w.cfgs[MVC], json.loads((w.X / 'cfg' / f'{X}.json').read_text())
    assert cfg == dict(v1, run_dir=str(w.run_dir)) and v1['run_dir'] != str(w.run_dir)
    assert (w.X / 'snapshot.sha256').read_text() == \
        f'{sha(w.snap2)}  {w.snap2}\n{sha(w.stats2)}  {w.stats2}\n'


def test_job_refusals(tmp_path):
    w = World(tmp_path, log='\nX-mvc-4 is mentioned, not decided\n')
    rc, out = w.runx(ONLY='vctk2k')
    assert rc == 1 and 'has no section X-mvc-4: log the decision first' in out and not w.calls()
    w = World(tmp_path / 'b', trained=False)
    rc, out = w.runx(ONLY='vctk2k')
    assert rc == 1 and 'train.done missing: the second network is not trained' in out and not w.X.exists()
    assert not w.calls('run_mvc.py')
    w = World(tmp_path / 'c')
    for env, msg in ((dict(ONLY='vctk'), 'is not vctk2k or ltc2k'), (dict(), 'is not vctk2k or ltc2k'),
                     (dict(ONLY='vctk2k', ECAPA_RESCORE='yes'), 'is not 1')):
        rc, out = w.runx(**env)
        assert rc == 1 and msg in out and not w.calls('run_mvc.py')
    good = w.snap2.read_bytes()
    w.snap2.write_bytes(b'other weights')                                  # not the snapshot the training named
    rc, out = w.runx(ONLY='vctk2k')
    assert rc == 1 and 'not the one' in out and 'nothing converted' in out and not w.calls('run_mvc.py')
    w.snap2.write_bytes(good)
    rc, out = w.runx(ONLY='vctk2k', SIM_OTHER='another library version')
    assert rc == 1 and '4 of 4 pairs differ from T1\'s audio' in out and kinds(w.calls()) == PRE
    assert not (w.X / 'conv').exists()
    (w.T / 'guard' / 'guard.done').unlink()
    rc, out = w.runx(ONLY='vctk2k')
    assert rc == 1 and 'guard/guard.done missing or written under another record' in out
    (w.C / 'run_mvc.py').write_text('# changed\n')
    rc, out = w.runx(ONLY='vctk2k')
    assert rc == 1 and 'mvc/*.py differ from the code of the record' in out and 'nothing run' in out


def test_job_resumes_and_keeps_a_failed_conversion(tmp_path):
    """§5.4: the pairs left are attempted once more, then never again; the failed one stays counted."""
    w = World(tmp_path)
    fail = w.ltc[102]['pair_id']
    rc, out = w.runx(ONLY='ltc2k', **{f'SIM_STOP_{X}': '50'})
    assert rc == 1 and 'rows on 50 of the 103 pairs' in out and 'nothing scored' in out
    done = w.X / 'conv' / f'ltc2k.{X}.conv.done'
    assert kinds(w.calls()) == PRE + CONV and not (w.X / 'm').exists() and not done.exists()
    f = w.J / 'v1/m/t1/metrics/vctk2k_30.jsonl'
    good = f.read_text()
    rows = rj(f)
    rows[7]['utmos'] += 1e-9
    wj(f, rows)                                                            # the scorers do not give job M's numbers
    rc, out = w.runx(ONLY='ltc2k', SIM_FAIL=fail)
    assert rc == 1 and 'utmos on 1' in out and 'nothing scored' in out and SENTINEL not in out and done.exists()
    f.write_text(good)
    w.calls()
    rc, out = w.runx(ONLY='ltc2k')
    assert rc == 0, out
    assert kinds(w.calls()) == PRE + ['x1_conv'] + SCORE
    assert 'ltc2k_30: 103 metric rows (1 systems x 103 pairs), 0 shortfall rows, 1 failed conversions' in out
    rc, out = w.runx(ONLY='ltc2k')
    assert rc == 1 and 'ltc2k.done exists' in out and not w.calls('run_mvc.py')
    (w.X / 'ltc2k.done').unlink()
    done.write_text(done.read_text().replace(sha(w.snap2), '0' * 64))
    rc, out = w.runx(ONLY='ltc2k')
    assert rc == 1 and 'written under another snapshot or record' in out
    done.unlink()                                                          # a metric exists: never convert again
    w.calls()
    rc, out = w.runx(ONLY='ltc2k')
    assert rc == 1 and f'{w.X}/m/t2 exists without {done}' in out and kinds(w.calls()) == PRE


def test_job_is_x_mvc_2s_with_one_system():
    s = (t1t.JOBS / JOB).read_text()
    for line in ('#SBATCH --account=uit', '#SBATCH --partition=normal', '#SBATCH --gres=gpu:2g.35gb:1',
                 '#SBATCH --time=08:00:00', '#SBATCH --job-name=mvc_xmvc4', 'source $WORK_DIR/mvc/jobs/t1_lib.sh',
                 f'NAME={X}', 'RUN=$MVC/runs/r1s1', 'X=$MVC/xmvc4', 'T=$X '):
        assert line in s, line
    code = '\n'.join(x for x in s.splitlines() if not x.lstrip().startswith('#'))
    assert not re.search(r'summarize\.py', code) and '/test' not in code and '$J/v1' not in code
    assert X == dx.X


# ── submit_xmvc4.sh ──────────────────────────────────────────

class Queue(t1t.Queue):
    """test_t1_jobs.Queue's fakes running submit_xmvc4.sh; the training job leaves train.done when it ends unless
    trains is False."""

    def __init__(self, tmp, log=DECISION, x3=True, trains=True, **kw):
        super().__init__(tmp, **kw)
        self.D = self.R / 'data_storage' / 'mvc'
        self.X = self.D / 'xmvc4'
        (self.R / 'mvc' / 'DEVIATIONS_mvc_v1.md').write_text('# log\n' + log)
        f = self.R / 'benchmark/journal/submit_ceai.sh'
        text = f.read_text()
        assert text.count('  *PART=*)') == 1
        f.write_text(text.replace('  *PART=*)', f'  *{TRAIN_JOB}*) d={self.X}/train.done ;;\n  *PART=*)'))
        if not trains:
            (tmp / 'no_done').write_text(f'{self.X}/train.done\n')
        if x3:
            (self.D / 'xmvc3').mkdir(parents=True)
            (self.D / 'xmvc3' / 'done').write_text('job 1\n')

    def run(self, *args):
        script = self.tmp / 'submit_xmvc4.sh'
        script.write_text((t1t.JOBS / 'submit_xmvc4.sh').read_text()
                          .replace('/datastore/ceai/crt/mimi_vc', str(self.R)))
        e = dict(os.environ, PAUSE='0', PATH=f'{self.R}/bin:{os.environ["PATH"]}')
        p = subprocess.run(['bash', str(script), *args], capture_output=True, text=True, env=e)
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        self.log.unlink(missing_ok=True)
        return p.returncode, p.stdout + p.stderr, lines


def test_submit_xmvc4(tmp_path):
    train = ['slot_wait', f'submit {TRAIN_JOB}  in journal']
    sets = [x for s in SETS for x in ('slot_wait', f'submit {JOB} --export=ALL,ONLY={s} in journal')]
    q = Queue(tmp_path, polls=2, fails=1)
    rc, out, log = q.run()
    assert rc == 0, out
    assert log == train + ['squeue -h -u ceai -o %i'] * 4 + sets           # 1 failed, 2 busy, then gone
    assert 'is job 101' in out and 'job 101 has left the queue' in out and 'submitted: train vctk2k ltc2k' in out
    rc, out, log = q.run()                                                 # the training is done
    assert rc == 1 and 'train.done exists' in out and log == []
    rc, out, log = q.run('vctk2k', 'ltc2k')
    assert rc == 0 and log == sets
    rc, out, log = q.run('t1')
    assert rc == 1 and 'is not a step' in out and log == []


def test_submit_xmvc4_stops(tmp_path):
    q = Queue(tmp_path, trains=False)                                      # the training job ended without train.done
    rc, out, log = q.run()
    assert rc == 1 and 'train.done missing: the second network is not trained; vctk2k not submitted' in out
    assert [x for x in log if x.startswith('submit')] == [f'submit {TRAIN_JOB}  in journal']
    rc, out, log = Queue(tmp_path / 'b', log='X-mvc-4\n').run()
    assert rc == 1 and 'log the decision first; nothing submitted' in out and log == []
    rc, out, log = Queue(tmp_path / 'c', x3=False).run()
    assert rc == 1 and 'waiting for X-mvc-3' in out and 'X-mvc-3 is not done after 24 h' in out and log == []


# ── dnsmos_xmvc4.py ──────────────────────────────────────────

def dnsmos_env(tmp_path, monkeypatch, other=None):
    """test_xmvc1.dnsmos_env's tree (3 pairs per set, the last a failed conversion) with the second network's rows."""
    xr, argv, fetched = tx1.dnsmos_env(tmp_path, monkeypatch)
    remote = tmp_path / 'remote'
    for s in dt.SETS:
        rel = f'm/{dt.PART[s]}/metrics/{s}_30.jsonl'
        rows = []
        for r in rj(xr / rel):
            r = dict(r, system=X, wav=r['wav'].replace('/xmvc1/', '/xmvc4/').replace(tx1.X, X))
            if 'error' not in r:
                real = remote / r['wav'].lstrip('/')
                real.parent.mkdir(parents=True, exist_ok=True)
                real.write_bytes(b'RIFF')
            rows.append(r)
        wj(xr / rel, rows + ([dict(rows[0], system=other)] if other else []))
        (xr / f'{s}.sha256').write_text(f'{sha(xr / rel)}  {rel}\n')
    return xr, argv, fetched


def test_dnsmos_scores_the_second_network(tmp_path, monkeypatch, capsys):
    xr, argv, fetched = dnsmos_env(tmp_path, monkeypatch)
    assert dx.main(argv) == 0
    out = capsys.readouterr().out
    assert tdt.MARK not in out and '2 batches, 6 rows' in out
    assert sorted(p.name for p in (xr / 'dnsmos').iterdir()) == sorted(['input'] + [f'{s}_30_{X}.jsonl' for s in dt.SETS])
    assert not list(xr.rglob('*.summary.json')) and not [p for p in (xr / 'wav').rglob('*') if p.is_file()]
    assert len(fetched) == 4 and all(f'/xmvc4/conv/{s}/30/{X}/' in x for s, x in zip(('vctk2k',) * 2 + ('ltc2k',) * 2,
                                                                                     sorted(fetched, reverse=True)))
    for s in dt.SETS:
        rows = rj(xr / 'dnsmos' / f'{s}_30_{X}.jsonl')
        assert len(rows) == 3 and {r['system'] for r in rows} == {X}
        assert [r['pair_id'] for r in rows if 'error' in r] == [f'{s}__s2__t']
    fetched.clear()
    assert dx.main(argv) == 0 and not fetched and capsys.readouterr().out.count('already scored, skipped') == 2


def test_dnsmos_refusals(tmp_path, monkeypatch):
    xr, argv, fetched = dnsmos_env(tmp_path, monkeypatch, other=MVC)
    with pytest.raises(SystemExit, match=f'holds a row of {MVC}; the X-mvc-4 rows are of {X}'):
        dx.main(argv)
    xr, argv, fetched = dnsmos_env(tmp_path / 'b', monkeypatch)
    f = xr / 'm' / 't2' / 'metrics' / 'ltc2k_30.jsonl'
    good = f.read_text()
    f.write_text(good + '\n')
    with pytest.raises(SystemExit, match='ltc2k_30.jsonl is not the file .*ltc2k.sha256 lists'):
        dx.main(argv)
    wj(f, rj(f) + rj(f)[:1])
    (xr / 'ltc2k.sha256').write_text(f'{sha(f)}  m/t2/metrics/ltc2k_30.jsonl\n')
    with pytest.raises(SystemExit, match='4 rows, 3 pairs'):
        dx.main(argv)
    (xr / 'vctk2k.done').unlink()
    with pytest.raises(SystemExit, match='X-mvc-4 on vctk2k is not done'):
        dx.main(argv)
    monkeypatch.setattr(dx1, 'DNSMOS_T1_SHA256', '0' * 64)
    with pytest.raises(SystemExit, match='differs from the sha256 0000'):
        dx.main(argv)
    assert not fetched


# ── analyze_xmvc4.py: synthetic rows ─────────────────────────

PARAMS = {X: dict(rate=0.03, sim=0.91, utmos=3.7, src=0.65, e=0.60, e_src=0.21, ovrl=3.15, seed=41),
          **{b: dict(tam.BASE[b], seed=50 + i) for i, b in enumerate(ax.OTHERS)}}
FAIL = 'vctk2k__s01_000__t01'            # a failed conversion of the second network on a wer_primary VCTK-2k pair
SNAP, STATS = 'ab' * 32, 'cd' * 32


@pytest.fixture(scope='module')
def x_params():
    mp = pytest.MonkeyPatch()
    for k, v in PARAMS.items():
        mp.setitem(tx1.LEVEL_PARAMS, k, v)
    yield
    mp.undo()


def write_lists(xr):
    for s in SETS:
        fs = [f.format(s=s, p=ax.PART[s]) for f in LISTED if 'conv.done' not in f and '/rows/' not in f]
        (xr / f'{s}.sha256').write_text(''.join(f'{sha(xr / f)}  {f}\n' for f in fs))


def job_files(xr):
    """cfg, snapshot.sha256, done files and lists as the jobs write them."""
    v1 = json.loads(REC_CFG.read_text())
    run = os.path.join(os.path.dirname(v1['run_dir'].rstrip('/')), 'r1s1')
    (xr / 'cfg').mkdir(parents=True, exist_ok=True)
    (xr / 'cfg' / f'{X}.json').write_text(json.dumps(dict(v1, run_dir=run)) + '\n')
    (xr / 'snapshot.sha256').write_text(f'{SNAP}  {run}/{v1["ckpt"]}\n{STATS}  {run}/stats.npz\n')
    (xr / 'train.done').write_text(f'job 9000 2026-12-18 00:00:00 snapshot sha256 {SNAP}\n')
    for s in SETS:
        (xr / f'{s}.done').write_text(f'job 9001 2026-12-18 02:00:00 snapshot sha256 {SNAP} selection sha256 '
                                      f'{ax1.RECORD_SHA256}\n')
    write_lists(xr)


def write_xr(xr, rows):
    """The X-mvc-4 tree of {set: system_rows of the second network}."""
    for s, d in rows.items():
        p = ax.PART[s]
        for f, k in ((f'm/{p}/metrics/{s}_30.jsonl', 'm'), (f'm/{p}/metrics/{s}_30_src.jsonl', 'm_src'),
                     (f'x2/ecapa/{s}_30.jsonl', 'e'), (f'x2/ecapa/{s}_30_src.jsonl', 'e_src'),
                     (f'guard/{s}_30.jsonl', 'g'), (f'dnsmos/{s}_30_{X}.jsonl', 'd')):
            wj(xr / f, d[k])
    job_files(xr)


def write_t1(path, mr, v1, xr, pairs):
    """TEST_RESULTS_mvc_v1.json: every --mr and --v1 file as an input and mvc_v1's comparisons as computed here (they are
    recomputed independently below)."""
    src_e = set(json.loads((v1 / 'pairs' / 'vctk2k_source_E.json').read_text()))
    R, _, _ = ax.load(str(xr), str(mr), str(v1), pairs, src_e)
    a, nl = ax.against(R, MVC), ax.nl(R['m']['vctk2k'])

    def pick(*starts):
        return [h for k, h in a.items() if k.startswith(starts)]
    path.write_text(json.dumps({
        'script_sha256': ax1.ANALYZE_MVC_SHA256,
        'inputs': [{'path': str(p), 'sha256': sha(p)} for d in (mr, v1) for p in sorted(d.rglob('*.json*'))],
        'families': {'H1': {'hypotheses': pick('H1-')}, 'S': {'hypotheses': pick('S-')}},
        'l': {'strata': {k: a[k] for k in ax.L_IDS.values()}}, 'ecapa': {'sim': pick('E-')},
        'dnsmos': {'comparisons': pick('D-')},
        'nl': {'strata': {g: dict(nl[g][MVC], id=i) for g, i in (('same', 'NL1s'), ('cross', 'NL1c'))}}}, default=float))


def write_world(tmp):
    """test_xmvc1.write_world's --mr and --v1 trees with the rows of CRT-AL and the four baselines as job M, job X2 and
    dnsmos_t1.py leave them, TEST_RESULTS_mvc_v1.json, and the X-mvc-4 tree as --xr."""
    argv, pairs, data = tx1.write_world(tmp)
    xr, mr, v1 = tmp / 'x4r', tmp / 'mr', tmp / 'v1'
    for s, ps in pairs.items():
        del data[s][tx1.X]
        for n in (X,) + ax.OTHERS:
            data[s][n] = tx1.system_rows(ps, n, (FAIL,) if n == X else ())
        nat = data[s].get('target_copy', {'m': [], 'm_src': []})
        p = ax.PART[s]
        for part, names in ((p, (CRT,)), ('t4', am.BASELINES)):
            for k, suffix in (('m', ''), ('m_src', '_src')):
                wj(v1 / 'm' / part / 'metrics' / f'{s}_30{suffix}.jsonl',
                   [r for n in names for r in data[s][n][k]] + (nat[k] if part == p else []))
        for k, suffix in (('e', ''), ('e_src', '_src')):
            wj(v1 / 'x2' / 'ecapa' / f'{s}_30{suffix}.jsonl', [r for n in ax.OTHERS for r in data[s][n][k]])
        for n in ax.OTHERS:
            wj(mr / 'dnsmos' / f'{s}_30_{n}.jsonl', data[s][n]['d'])
    for f in ('m/t1/m.done', 'm/t2/m.done', 'm/t4/m.done', 'x2/x2.done'):
        (v1 / f).write_text(f'job 4653 2026-10-20 06:45:22 selection sha256 {am.JOURNAL_SELECTION_SHA256}\n')
    write_xr(xr, {s: data[s][X] for s in SETS})
    write_t1(Path(argv[argv.index('--t1') + 1]), mr, v1, xr, pairs)
    argv[argv.index('--xr') + 1] = str(xr)
    return argv, pairs, data


@pytest.fixture(scope='module')
def analysed(tmp_path_factory, x_params):
    argv, pairs, data = write_world(tmp_path_factory.mktemp('xa4'))
    assert ax.main(argv) == 0
    out = Path(argv[argv.index('--out') + 1])
    return json.loads(out.with_suffix('.json').read_text()), out.read_text(), pairs, data, argv


ok, capped_wer, by_pid = tx1.ok, tx1.capped_wer, tx1.by_pid


def want_diff(s, q, a, b, pairs, stratum=None):
    """The paired difference a − b of quantity q over the endpoint's pairs where neither conversion failed."""
    if q == 'wer':
        ra, rb = ok(a['m']), ok(b['m'])
        pids = {p['pair_id'] for p in pairs[s] if p['wer_primary']} & set(ra) & set(rb)
        return capped_wer(ra, pids) - capped_wer(rb, pids)
    kind, key = {'sim': ('m', 'sim_wavlm'), 'utmos': ('m', 'utmos'), 'sim_src': ('m_src', 'sim_wavlm'),
                 'ecapa_sim': ('e', 'sim_ecapa'), 'dnsmos_ovrl': ('d', 'OVRL'), 'dnsmos_p808': ('d', 'P808')}[q]
    ra, rb = ok(a[kind]), ok(b[kind])
    pids = [p['pair_id'] for p in pairs[s] if p['pair_id'] in ra and p['pair_id'] in rb
            and (stratum is None or stats.stratum(p['genders']) == stratum)]
    return np.mean([ra[k][key] - rb[k][key] for k in pids])


def test_levels_guards_and_differences_recomputed_independently(analysed):
    res, md, pairs, data, _ = analysed
    for s in SETS:
        r = res['sets'][s]
        assert list(r['levels']) == list(r['guards']) == [X, MVC]
        wer_pids = {p['pair_id'] for p in pairs[s] if p['wer_primary']}
        for n in (X, MVC):
            row, d = r['levels'][n], data[s][n]
            m, e, dn = ok(d['m']), ok(d['e']), ok(d['d'])
            assert row['n_rows'] == len(pairs[s]) and row['fail'] == (1 if (n, s) == (X, 'vctk2k') else 0)
            want = {'wer': capped_wer(m, wer_pids), 'sim': np.mean([x['sim_wavlm'] for x in m.values()]),
                    'utmos': np.mean([x['utmos'] for x in m.values()]),
                    'sim_src': np.mean([x['sim_wavlm'] for x in d['m_src']]),
                    'ecapa_sim': np.mean([x['sim_ecapa'] for x in e.values()]),
                    'dnsmos_ovrl': np.mean([x['OVRL'] for x in dn.values()]),
                    'dnsmos_p808': np.mean([x['P808'] for x in dn.values()])}
            for q, v in want.items():
                assert row[q]['est'] == pytest.approx(v, abs=1e-12), (s, n, q)
                assert row[q]['lo'] <= row[q]['est'] <= row[q]['hi'] and row[q]['mode'] == at.MODE[s]
            assert r['guards'][n]['hnr']['est'] == pytest.approx(np.mean([x['hnr'] for x in ok(d['g']).values()]))
        assert [h['quantity'] for h in r['differences']] == ['wer', 'sim', 'utmos', 'ecapa_sim', 'dnsmos_ovrl',
                                                             'dnsmos_p808']
        for h in r['differences']:
            q, d = h['quantity'], at.digits(h['quantity'])
            assert (h['sys_a'], h['sys_b']) == (X, MVC)
            assert h['est'] == pytest.approx(want_diff(s, q, data[s][X], data[s][MVC], pairs), abs=1e-12), (s, q)
            assert h['lo'] <= h['est'] <= h['hi'] and h['mode'] == at.MODE[s] and h['B'] == stats.B
            assert (h['fail_a'], h['fail_b']) == ((1, 0) if s == 'vctk2k' else (0, 0))
            assert ('worst_case' in h) == (s == 'vctk2k')
            assert f'| {h["label"]} | {h["a"]:.{d}f} | {h["b"]:.{d}f} | {h["est"]:.{d}f} [{h["lo"]:.{d}f}, ' in md


def test_every_comparison_of_t1_recomputed_for_both_networks(analysed):
    res, md, pairs, data, _ = analysed
    ids = [f'H1-{i}' for i in range(1, 7)] + [f'S-{b}-{i}' for b in am.BASELINES for i in range(1, 7)] + \
        ['L1s', 'L1c', 'L2s', 'L2c'] + [x for s in SETS for b in ax.OTHERS
                                        for x in (f'E-{b}-{s}', f'D-OVRL-{b}-{s}', f'D-P808-{b}-{s}')]
    for n in (X, MVC):
        got = res['against'][n]
        assert sorted(got) == sorted(ids) and len(ids) == 64
        for k, h in got.items():
            s, b = h['set'], h['sys_b']
            assert h['id'] == k and h['sys_a'] == n
            if k.startswith(('H1-', 'S-')):
                assert (s, h['quantity']) == am.ENDPOINTS[int(k[-1]) - 1]
            want = want_diff(s, h['quantity'], data[s][n], data[s][b], pairs, h.get('stratum'))
            assert h['est'] == pytest.approx(want, abs=1e-12), (n, k)
            assert h['lo'] <= h['est'] <= h['hi'] and h['mode'] == at.MODE[s]
    assert {res['against'][X][k]['sys_b'] for k in ids if k.startswith('H1')} == {CRT}
    assert [(h['set'], h['stratum'], h['quantity'], h['sys_b']) for k, h in res['against'][X].items() if k[0] == 'L'] == \
        [(s, g, 'sim_src', 'knnvc') for s in SETS for g in stats.STRATA]


def test_sides_and_their_counts(analysed):
    res, md, _, _, _ = analysed
    a, b = res['against'][MVC], res['against'][X]

    def side(h):
        return 'above' if h['lo'] > 0 else 'below' if h['hi'] < 0 else 'across'
    assert res['sides'] == {k: [side(a[k]), side(b[k])] for k in a}
    assert {'above', 'below', 'across'} <= {x for v in res['sides'].values() for x in v}
    assert [ax.side(dict(lo=x, hi=y)) for x, y in ((0.1, 0.2), (-0.2, -0.1), (-0.1, 0.1), (0, 0.1), (-0.1, 0))] == \
        ['above', 'below', 'across', 'across', 'across']
    for start, n in (('H1-', 6), ('S-', 24), ('E-', 10), ('D-', 20), ('L', 4)):
        same = sum(x == y for k, (x, y) in res['sides'].items() if k.startswith(start))
        assert f'or both across it, in {same} of {n} comparisons.' in md
    for k, h in a.items():
        d = at.digits(h['quantity'])
        assert f'{b[k]["est"]:.{d}f} [{b[k]["lo"]:.{d}f}, {b[k]["hi"]:.{d}f}] | {" / ".join(res["sides"][k])} |' in md


def test_nl_as_analyze_mvc_defines_it(analysed):
    res, md, pairs, data, _ = analysed
    by = {x: by_pid(data['vctk2k'][x]['m_src']) for x in (X, MVC, 'target_copy')}
    assert list(res['nl']) == list(stats.STRATA)
    for g, r in res['nl'].items():
        pids = [p['pair_id'] for p in pairs['vctk2k'] if p['P'] and stats.stratum(p['genders']) == g]
        assert r['n_pairs_P'] == len(pids) and r['n_no_source_E'] == 0
        for x in (X, MVC):
            want = np.mean([by[x][k]['sim_wavlm'] - by['target_copy'][k]['sim_wavlm'] for k in pids if k in by[x]])
            assert r[x]['est'] == pytest.approx(want, abs=1e-12) and r[x]['target_copy_failures'] == 0
        common = [k for k in pids if k in by[X]]
        assert r['diff']['est'] == pytest.approx(np.mean([by[X][k]['sim_wavlm'] - by[MVC][k]['sim_wavlm']
                                                          for k in common]), abs=1e-12)
        assert f'| {g} | {len(pids)} (0) | {am.civ(r[X])} | {am.civ(r[MVC])} | {am.civ(r["diff"])} |' in md


def test_no_p_value_or_decision_and_the_header(analysed):
    res, md, _, _, _ = analysed
    assert not tx1.keys(res) & tx1.FORBIDDEN_KEYS
    for word in ('holm', 'p value', 'p-value', '| p |', 'reject', 'favour', 'better', 'worse', 'significan', 'improv'):
        assert word not in md.lower(), word
    head = md.split('## vctk2k')[0]
    for x in ('# Exploratory addition X-mvc-4', '**Exploratory (§9).**', '**Descriptive only.**',
              'nothing here is a test or a decision', 'never replaces or relabels a mvc_v1 result',
              'trained once more with seed 1 instead of 0 and nothing else changed', 'No snapshot or setting was chosen',
              'one further run does not estimate it', '66 estimates of mvc_v1 and their intervals repeat',
              f'B = {stats.B}, seed {stats.SEED}: VCTK-2k independent, LTC-2k linked'):
        assert x in head, x
    assert list(res['changed']) == ['run_dir'] and res['changed']['run_dir'][1].endswith('/runs/r1s1')
    assert res['analyze_mvc_sha256'] == ax1.ANALYZE_MVC_SHA256 and res['frozen'] == am.FROZEN
    # X-mvc-4: cfg, snapshot.sha256, train.done, and per set 2 metrics, 2 ECAPA, 1 DNSMOS, 1 guard, 1 list
    assert (len(res['inputs']['x_mvc_4']), len(res['inputs']['other'])) == (17, 2)
    assert set(res['done']) == {'X-mvc-4 vctk2k', 'X-mvc-4 ltc2k', 'MimiFlow-VC T1 part t1', 'MimiFlow-VC T1 part t2',
                                'journal job M part t1', 'journal job M part t2', 'journal job M part t4',
                                'journal job X2'}


def test_refusals(tmp_path, analysed):
    argv = analysed[4]
    with pytest.raises(SystemExit, match='an earlier output is never overwritten'):
        ax.main(argv)

    def run(edit):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        a, _, _ = write_world(d)
        edit(d / 'x4r', d)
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
            write_lists(xr)
        return edit

    def t1_number(_, d):
        p = d / 'TEST_RESULTS_mvc_v1.json'
        t = json.loads(p.read_text())
        t['families']['S']['hypotheses'][3]['lo'] += 1e-6
        p.write_text(json.dumps(t))
    for edit, msg in (
            (change('m/t1/metrics/vctk2k_30.jsonl', lambda r: r + [dict(r[1], system=MVC)]), f'holds rows of .*{MVC}'),
            (change('m/t2/metrics/ltc2k_30.jsonl', lambda r: r[1:]), f'ltc2k m {X}: .* rows for'),
            (change(f'dnsmos/ltc2k_30_{X}.jsonl', lambda r: r[1:]), f'ltc2k dnsmos {X}: .* rows for'),
            (change('x2/ecapa/vctk2k_30_src.jsonl', lambda r: r[:-1]), f'ecapa {X}@src: no row on 1'),
            (change('guard/ltc2k_30.jsonl', lambda r: r[::-1], relist=False), 'is not the file .*ltc2k.sha256 lists'),
            (replace(f'cfg/{X}.json', '"temp": 0.0', '"temp": 1.0'), r"differs from mvc_v1.json in \['run_dir', 'temp'\]"),
            (replace(f'cfg/{X}.json', '/r1s1"', '/r1s2"'), 'changes only run_dir'),
            (replace('snapshot.sha256', 'ema_0200000', 'ema_0190000'), 'is not the sha256sum lines of'),
            (replace('train.done', SNAP, '0' * 64), 'does not name the snapshot sha256'),
            (replace('ltc2k.done', SNAP, '0' * 64), 'does not name the snapshot sha256'),
            (lambda xr, _: (xr / 'train.done').unlink(), 'train.done missing'),
            (lambda xr, _: (xr / 'ltc2k.done').unlink(), 'ltc2k.done missing'),
            (lambda xr, _: (xr / 'vctk2k.sha256').write_text(''.join(
                x for x in open(xr / 'vctk2k.sha256') if 'guard/' not in x)), 'not listed with their sha256'),
            (lambda _, d: wj(d / 'mr/dnsmos/ltc2k_30_seedvc.jsonl', rj(d / 'mr/dnsmos/ltc2k_30_seedvc.jsonl')[1:]),
             'are not inputs of'),
            (t1_number, r"1 values of mvc_v1 differ from TEST_RESULTS_mvc_v1.json: \['S-knnvc-4 lo'\]")):
        with pytest.raises(SystemExit, match=msg):
            run(edit)


# ── analyze_xmvc4.py: the T1 and X-mvc-1 rows on this Mac ────

MR, V1, T1_RESULTS, XMVC1 = tx2.MR, tx2.V1, tx2.T1_RESULTS, tx2.XMVC1


@pytest.mark.skipif(not (MR / 'xmvc1' / 'guard' / 'ltc2k_30.jsonl').exists() or not T1_RESULTS.exists(),
                    reason='the T1 and X-mvc-1 rows are not on this machine')
@pytest.mark.parametrize('own', (False, True))
def test_real_rows_give_the_published_numbers(tmp_path, capsys, own):
    """main() on the real T1 and journal files, whose mvc_v1 numbers must come out again, with X-mvc-1's rows relabelled
    as the second network's (levels, guards, differences and NL as EXPLORATORY_XMVC1_v1.json reports them) or with
    mvc_v1's own (every comparison as T1's, every difference exactly 0)."""
    src, name = (MR, MVC) if own else (MR / 'xmvc1', tx1.X)
    xr = tmp_path / 'xr'

    def relabel(path):
        return [dict(r, system=r['system'].replace(name, X, 1)) for r in rj(path) if r['system'].split('@')[0] == name]
    for s in SETS:
        p = ax.PART[s]
        for f in (f'm/{p}/metrics/{s}_30.jsonl', f'm/{p}/metrics/{s}_30_src.jsonl', f'x2/ecapa/{s}_30.jsonl',
                  f'x2/ecapa/{s}_30_src.jsonl', f'guard/{s}_30.jsonl'):
            wj(xr / f, relabel(src / f))
        wj(xr / 'dnsmos' / f'{s}_30_{X}.jsonl', relabel(src / 'dnsmos' / f'{s}_30_{name}.jsonl'))
    job_files(xr)
    out = tmp_path / 'X.md'
    assert ax.main(['--xr', str(xr), '--mr', str(MR), '--v1', str(V1), '--t1', str(T1_RESULTS), '--out', str(out)]) == 0
    capsys.readouterr()
    res, pub = json.loads(out.with_suffix('.json').read_text()), json.loads(XMVC1.read_text())
    assert res['repeated'] == 66
    if own:
        a, b = (({k: {f: v for f, v in h.items() if f != 'sys_a'} for k, h in res['against'][x].items()}) for x in ax.NETS)
        assert a == b and all(x == y for x, y in res['sides'].values())
        zero = [h for s in SETS for h in res['sets'][s]['differences']] + [r['diff'] for r in res['nl'].values()]
        assert len(zero) == 14 and {(h['est'], h['lo'], h['hi']) for h in zero} == {(0, 0, 0)}
        return
    strip = ('id', 'sys_a', 'sys_b')
    for s in SETS:
        a, b = res['sets'][s], pub['sets'][s]
        for part in ('levels', 'guards'):
            assert a[part][X] == b[part][tx1.X] and a[part][MVC] == b[part][MVC], (s, part)
        assert [{k: v for k, v in h.items() if k not in strip} for h in a['differences'] if h['quantity'] in ax1.DIFFS] \
            == [{k: v for k, v in h.items() if k not in strip} for h in b['differences']]
    for g, r in res['nl'].items():
        q = pub['nl'][g]
        assert r[X] == q[tx1.X] and r[MVC] == q[MVC] and r['diff'] == q['diff']
