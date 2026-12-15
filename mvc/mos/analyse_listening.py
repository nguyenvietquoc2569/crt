#!/usr/bin/env python3
"""
Screening and analysis of the MOS/SMOS listening test of MimiFlow-VC (mvc_v1), under mvc/LISTENING_ADDENDUM_mvc_v1.md
§7.1, §8, §9 and §15 and the deviations logged in mvc/DEVIATIONS_mvc_v1.md. CPU only. load_results, screen, ratings,
crossed, summarise (here interval), paired_diff, mixed, session_minutes and background are copied from
benchmark/listening_analysis.py (sha256 faa564e727113c1731c19828d7515b9725335664f40ceacb786df26a2aa2d577) and changed as
§9.5 lists.

  screen   During collection, for the stopping rule (§7.1). Prints, for every rater who has answered every trial,
           "kept" or "excluded" with the reasons of §8, then the kept raters per half over both routes. It prints no
           rating, mean or difference, and reads no condition from the key, only which trials are gold, gold_src and
           attention trials.
  final    Once, after the close (--closed) and the grace period (§12 step 10). Reads also the status saved with the
           export, items.json, the build manifest, and the T1, DNSMOS and ECAPA rows of the 32 items. Writes <out>.md
           and <out>.json, with the sha256 of the inputs, and two files that stay out of the repository until the paper
           is published: the ratings (§11.5) and what is reported about the listeners. It overwrites none of them.

The export (README.md): with --export -, the tar stream that get_export.sh sends, which leaves no copy of the answers on
this machine; or the folder the site wrote, under the name the site gave it, with the raters list and the status saved
in it (raters.json, status.json). The key and items.json are read from $MOS_DATA_DIR/private (default
~/mos_data/private).

What is published (§11.5 and the information text the raters agreed to): the ratings of the raters who passed the sound
check and answered every trial, by rater ID, and everything else as counts and means over raters. Nothing may tell,
together with those ratings, who gave which answer to the six questions. So the two variants of §9.4 that leave raters
out by these answers are reported as decisions only. The counts of the answers, the session length and the plays are
given over at least 10 raters, and in the second of the two files: beside a version from before a withdrawal they would
tell the answers of the rater who withdrew. The answer about hearing is not counted at all, because the raters were told
that it only serves the variant without those who report a problem.

Screening (§8): a rater is excluded who (1) did not pass the sound check, (2) rated natural target speech <= 2 on more
than 2 of the 16 gold MOS trials, (3) rated natural source speech >= 4 on more than 2 of the 8 gold_src SMOS trials,
(4) gave another answer than the one asked on an attention trial, or (5) did not complete both blocks (the export's
"finished" is not set). The answers of a rater who stopped early are not used, so rules 2-4 are not applied to them.
Estimand (§9.1): the mean over the items of each item's mean over the kept raters of its half. Bootstrap: B = 10,000,
seed 20260928; a replicate draws the raters with replacement within each half and the items with replacement within each
(set, half) stratum. Every call starts from the seed and draws in this order: the raters of half A, of half B, then the
items of the strata vctk2k A, vctk2k B, ltc2k A, ltc2k B; so all statistics over the same raters and items share their
draws. A part of the items (a set, or a gender stratum) is a selection: its own items are drawn within its (set, half)
strata. 95 % percentile intervals; SE: the standard deviation of the replicates.
Family LT: LT-1 (MOS) and LT-2 (SMOS) of mvc_v1 - crtal, two-sided (stats.p_two_sided), Holm over 2 at 0.05, if at least
8 raters are kept in each half. That is judged once, on the kept raters (§7.1); with fewer, LT is descriptive, in the
variants too. Everything else is descriptive or a sensitivity analysis (§9.2-§9.4). The sentences of §15 are written by
rule.

    mvc/mos/get_export.sh | .venv-stats/bin/python mvc/mos/analyse_listening.py screen --export -
    mvc/mos/get_export.sh keep | .venv-stats/bin/python mvc/mos/analyse_listening.py final --export - --closed <time>
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'benchmark')]
import build_stimuli as bs  # noqa: E402
import stats  # noqa: E402

STATS_SHA256 = 'a7129260b3c1af19f11cff49d1c4fb0fda9c8da80b70584912e272d2032835d6'
B, SEED, ALPHA = 10000, 20260928, 0.05
BLOCKS, HALVES, ROUTES = ('mos', 'smos'), ('A', 'B'), ('invite', 'open')
TARGET_PER_HALF, MIN_PER_HALF = 10, 8                # §7.1
UTC7 = timezone(timedelta(hours=7))
LAST_CLOSE, GRACE = datetime(2027, 1, 31, 23, 59, tzinfo=UTC7), timedelta(days=3)     # the deviation of 15 Dec 2026
GOLD_MAX, GOLD_FAILS = 2, 2                          # §8 rule 2: <= 2 on more than 2 of 16
SRC_MIN, SRC_FAILS = 4, 2                            # §8 rule 3: >= 4 on more than 2 of 8
REASONS = {1: 'did not pass the sound check',
           2: f'rated natural target speech {GOLD_MAX} or lower on more than {GOLD_FAILS} of the 16 gold trials',
           3: f'rated natural source speech {SRC_MIN} or higher on more than {SRC_FAILS} of the 8 gold_src trials',
           4: 'gave another answer than the one asked on an attention trial', 5: 'did not complete both blocks'}
MIN_SHOWN = 10                                       # kept raters that a count of answers or a session length needs
RATED = ('main', 'gold', 'gold_src')                 # the trial kinds that are ratings of a condition
MVC, CRT = 'mvc_v1', 'crtal'
CONVERTED = (MVC, CRT, 'seedvc', 'knnvc')
NAME = {'nat': 'natural target', MVC: 'mvc_v1', CRT: 'CRT-AL', 'seedvc': 'Seed-VC', 'knnvc': 'kNN-VC',
        'src': 'natural source'}
LT = {'LT-1': 'mos', 'LT-2': 'smos'}                 # both mvc_v1 - crtal (§9.1)
DIFFS = {'mos': ((MVC, 'seedvc'), (MVC, 'knnvc'), (MVC, 'nat'), (CRT, 'nat')),       # §9.3, descriptive
         'smos': ((MVC, 'seedvc'), (MVC, 'knnvc'), (MVC, 'nat'), (CRT, 'nat'))}
PARTS = ('pooled', 'vctk2k', 'ltc2k', 'same', 'cross')
BACKGROUND_KEYS = ('age', 'first_language', 'english', 'device', 'previous_test')   # lt_core.js BACKGROUND less hearing
COVERAGE_980 = {MVC: 0.522, CRT: 0.070, 'knnvc': 0.834, 'seedvc': 0.943}             # ECAPA, the 980 P pairs (§9.3)
AGREEMENT = (('mos', 'UTMOS'), ('mos', 'DNSMOS P808'), ('smos', 'WavLM-SV SIM'), ('smos', 'ECAPA SIM'))


def sha256(path):
    return bs.sha256(path)


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ── the export ───────────────────────────────────────────────

def when(text):
    """A time of the export or of the command line; without an offset it is +07:00."""
    t = datetime.fromisoformat(text.replace('Z', '+00:00'))
    return t if t.tzinfo else t.replace(tzinfo=UTC7)


def closing(text):
    """--closed: a date and a time of day."""
    if not re.fullmatch(r'\d{4}-\d\d-\d\d[T ]\d\d:\d\d(:\d\d)?(Z|[+-]\d\d:\d\d)?', text):
        raise ValueError
    return when(text)


def clock(t):
    return t.astimezone(UTC7).strftime('%d %b %Y, %H:%M (+07:00)')


def read_export(source):
    """(the name the site gave the export, {file: bytes}) of a folder, or of the tar stream on standard input ('-')."""
    files = {}
    if source != '-':
        root = os.path.abspath(source)
        for p in glob.glob(os.path.join(root, '*.json')) + glob.glob(os.path.join(root, 'results', '*.json')):
            with open(p, 'rb') as f:
                files[os.path.relpath(p, root)] = f.read()
        return os.path.basename(root), files
    tops = set()
    try:
        with tarfile.open(fileobj=sys.stdin.buffer, mode='r|') as tar:
            for m in tar:
                top, _, name = m.name.partition('/')
                tops.add(top)
                if m.isfile() and name.endswith('.json'):
                    files[name] = tar.extractfile(m).read()
    except tarfile.TarError as e:
        raise SystemExit(f'ERROR: no complete export on standard input ({e})')
    if len(tops) != 1:
        raise SystemExit(f'ERROR: standard input holds {len(tops)} folders, not one export')
    return tops.pop(), files


def half_of(trial):
    return HALVES[trial['rank'] % 2]                 # §6.2: ranks 0 and 2 are half A


def session_trials(key):
    """{half: {block: trial ids}}: the trials of the half's items, and the attention trials, which every rater gets."""
    out = {h: {b: set() for b in BLOCKS} for h in HALVES}
    for tid, t in key['trials'].items():
        if t['block'] in BLOCKS:
            for h in (half_of(t),) if 'rank' in t else HALVES:
                out[h][t['block']].add(tid)
    return out


def check_rater(r, key, want, clips=True):
    """Refuses a results file that does not fit the key. The message names no condition. clips: compare the clips too,
    which takes the conditions of the key; during collection §8 does not let the script read them."""
    trials = key['trials']

    def no(why):
        raise SystemExit(f'ERROR: rater {r.get("rater_id")}: {why}')
    if r.get('version') != 1 or r.get('half') not in HALVES or r.get('route') not in ROUTES:
        no('not a results file of this site')
    seen = {b: set() for b in BLOCKS}
    for block, answers in r['responses'].items():
        for x in answers:
            tid, t = x['tid'], trials.get(x['tid'])
            if t is None:
                no(f'trial {tid} is not in the key')
            if t['block'] != block or tid in seen.setdefault(block, set()):
                no(f'trial {tid} is in the wrong block or answered twice')
            seen[block].add(tid)
            if 'rank' in t and half_of(t) != r['half']:
                no(f'trial {tid} belongs to the other half')
            if clips:
                for field, condition in [('stim', t['condition'])] + [('ref', 'ref')] * (block == 'smos'):
                    clip = key['clips'].get(x.get(field), {})
                    if (clip.get('pair_id'), clip.get('condition')) != (t['pair_id'], condition):
                        no(f'trial {tid} was played with another clip than the key names')
            if type(x['rating']) is not int or not 1 <= x['rating'] <= 5:
                no(f'trial {tid} has no rating from 1 to 5')
    open_ = sum(len(want[r['half']][b] - seen[b]) for b in BLOCKS)
    if bool(r.get('finished')) != (open_ == 0):
        no(f'marked {"finished" if r.get("finished") else "not finished"}, but {open_} trials have no answer')


def load_results(files, key, clips=True):
    """{rater: results} of the export's results files; a rater must not appear twice."""
    out, want = {}, session_trials(key)
    for name in sorted(files):
        if name.startswith('results/'):
            r = json.loads(files[name])
            if r['rater_id'] in out:
                raise SystemExit(f'ERROR: rater {r["rater_id"]} appears twice ({name})')
            check_rater(r, key, want, clips)
            out[r['rater_id']] = r
    return out


def load_export(files, key, clips=True):
    """(results by rater, the raters list, the status). Refuses an export that lacks one of the three, or whose results
    files are not those of the raters who agreed to take part, all of them and nobody else."""
    for name in ('raters.json', 'status.json'):
        if name not in files:
            raise SystemExit(f'ERROR: the export holds no {name} (README.md, "Screening and analysis")')
    res, listed = load_results(files, key, clips), json.loads(files['raters.json'])['raters']
    by = {x['rater_id']: x for x in listed}
    agreed = {k for k, x in by.items() if x['consent_at']}
    if agreed - set(res):
        raise SystemExit(f'ERROR: no results file of {sorted(agreed - set(res))[:5]}, who agreed to take part: was the '
                         f'export made with "completed sessions only"? Make it again')
    if set(res) - agreed:
        raise SystemExit(f'ERROR: {sorted(set(res) - agreed)[:5]} not in the raters list: deleted since? Make the '
                         f'export again')
    for rid, r in res.items():
        if (by[rid]['half'], by[rid]['route']) != (r['half'], r['route']):
            raise SystemExit(f'ERROR: rater {rid}: the export and the raters list differ on the half or the route')
    return res, listed, json.loads(files['status.json'])


def after_the_close(res, key, listed, status, closed, made):
    """(results, raters list, number of sessions left out, kept raters missing after an early close): the sessions whose
    consent was recorded before the close (§7.1). Refuses an export that cannot be the final one, and a time after which
    somebody registered. Nothing but the screening has read a rating by then."""
    def no(why):
        raise SystemExit(f'ERROR: {why} (addendum §7.1, §12 step 9)')
    if status['open_registration']:
        no('registration was open when the status was saved: the test is not closed')
    if closed > LAST_CLOSE:
        no(f'collection closes at the latest on {clock(LAST_CLOSE)}')
    if made < closed + GRACE:
        no(f'the export was made on {clock(made)}, before the end of the 3 days of grace')
    after = [x['rater_id'] for x in listed if x['consent_at'] and when(x['created_at']) >= closed]
    if closed < LAST_CLOSE and after:                  # after LAST_CLOSE somebody may register until it is switched off
        no(f'{", ".join(after[:5])} registered after {clock(closed)}, so registration was not closed then')
    late = {r for r, x in res.items() if when(x['started']) >= closed}
    res = {r: x for r, x in res.items() if r not in late}
    n = per_half(res, kept(screen(res, key)))
    deleted = status['codes']['issued'] - len(listed)      # a rater who has withdrawn since may have been one of the 10
    missing = sum(max(0, TARGET_PER_HALF - v) for v in n.values()) if closed < LAST_CLOSE else 0
    if missing > deleted:
        no(f'closed before {clock(LAST_CLOSE)}, but {n["A"]} and {n["B"]} raters are kept, not {TARGET_PER_HALF} in '
           'each half')
    return res, [x for x in listed if x['rater_id'] not in late], len(late), missing


# ── screening (§8) ───────────────────────────────────────────

def passed(r):
    return bool((r.get('headphone') or {}).get('passed'))


def screen(res, key):
    """{rater: the rules that exclude them}; an empty list is a rater who is kept."""
    trials, out = key['trials'], {}
    for rid, r in sorted(res.items()):
        def of(block, kind):
            return [x for x in r['responses'].get(block, []) if trials[x['tid']]['kind'] == kind]
        why = {1: not passed(r), 5: not r.get('finished')}
        if r.get('finished'):
            asked = of('mos', 'attention') + of('smos', 'attention')
            why.update({2: sum(x['rating'] <= GOLD_MAX for x in of('mos', 'gold')) > GOLD_FAILS,
                        3: sum(x['rating'] >= SRC_MIN for x in of('smos', 'gold_src')) > SRC_FAILS,
                        4: any(x['rating'] != trials[x['tid']]['expected'] for x in asked)})
        out[rid] = sorted(k for k, broken in why.items() if broken)
    return out


def kept(sc, rules=tuple(REASONS)):
    return [rid for rid, why in sc.items() if not set(why) & set(rules)]


def per_half(res, raters):
    return {h: sum(res[r]['half'] == h for r in raters) for h in HALVES}


def flow(res, sc, codes):
    """Per half: what became of the codes, and how many raters each rule excludes (a rater may count under several)."""
    out = {}
    for h in HALVES:
        raters, mine = [r for r in res if res[r]['half'] == h], [x for x in codes if x['half'] == h]
        out[h] = {'codes issued': len(mine), 'codes used': sum(bool(x['first_used']) for x in mine),
                  'agreed to take part': len(raters), 'passed the sound check': sum(passed(res[r]) for r in raters),
                  'completed both blocks': sum(bool(res[r].get('finished')) for r in raters),
                  'kept': sum(not sc[r] for r in raters),
                  **{f'excluded: {why} (rule {k})': sum(k in sc[r] for r in raters) for k, why in REASONS.items()}}
    return out


# ── ratings and the stratified bootstrap (§9.1) ──────────────

def ratings(res, key, keep, block):
    """[(rater, item, condition, rating)] of the main, gold and gold_src trials of a block."""
    trials = key['trials']
    return [(rid, trials[x['tid']]['pair_id'], trials[x['tid']]['condition'], float(x['rating']))
            for rid in keep for x in res[rid]['responses'].get(block, []) if trials[x['tid']]['kind'] in RATED]


def paired_diff(rat, a, b):
    """Per rater and item, rating(a) - rating(b): [(rater, item, difference)]."""
    by = {}
    for r, i, c, v in rat:
        by.setdefault((r, i), {})[c] = v
    return [(r, i, d[a] - d[b]) for (r, i), d in sorted(by.items())]


def in_part(item, part):
    if part in ('same', 'cross'):
        return (item['genders'] in bs.CROSS) == (part == 'cross')
    return part in ('pooled', item['set'])


def interval(est, reps, test=False):
    """Rounded to 10 decimals: a replicate that is 0 must not come out as 4e-16, because it counts on both sides of the
    p-value (§9.1)."""
    est, reps = round(float(est), 10), np.round(reps, 10)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    out = {'est': est, 'lo': float(lo), 'hi': float(hi), 'se': float(np.std(reps, ddof=1))}
    if test:
        out['p'] = stats.p_two_sided(reps)
    return out


class Panel:
    """The ratings of the raters in keep on a part of the items, and the draws of the bootstrap over them."""

    def __init__(self, res, key, keep, part='pooled', B_=B, seed=SEED):
        self.items = [it for it in key['items'] if in_part(it, part)]
        self.raters = {h: sorted(r for r in keep if res[r]['half'] == h) for h in HALVES}
        self.n = {h: len(self.raters[h]) for h in HALVES}
        self.ok = all(self.n.values())               # each half needs a rater, or its items have no mean
        if not self.ok:
            return
        self.y = {b: {(r, i, c): v for r, i, c, v in ratings(res, key, keep, b)} for b in BLOCKS}
        self.cache = {}
        rng = np.random.default_rng(seed)
        self.w = {h: stats._counts(rng.integers(0, n, (B_, n)), n) for h, n in self.n.items()}
        draws = []
        for s in bs.SETS:
            for h in HALVES:
                at = np.array([k for k, it in enumerate(self.items) if it['set'] == s and half_of(it) == h], int)
                if len(at):
                    draws.append(at[rng.integers(0, len(at), (B_, len(at)))])
        self.drawn = np.concatenate(draws, axis=1)   # (B, items): the items of every replicate

    def item_means(self, block, c):
        """m_i and its replicates over the drawn raters: arrays (items,) and (B, items)."""
        if (block, c) not in self.cache:
            point, reps = np.empty(len(self.items)), np.empty((len(self.drawn), len(self.items)))
            for h in HALVES:
                at = [k for k, it in enumerate(self.items) if half_of(it) == h]
                v = np.array([[self.y[block][r, self.items[k]['pair_id'], c] for k in at] for r in self.raters[h]])
                point[at], reps[:, at] = v.mean(0), self.w[h] @ v / self.n[h]
            self.cache[block, c] = point, reps
        return self.cache[block, c]

    def level(self, block, c):
        """(estimate, replicates) of one condition: every item weighs the same."""
        point, reps = self.item_means(block, c)
        return point.mean(), np.take_along_axis(reps, self.drawn, 1).mean(1)

    def mean(self, block, c):
        return interval(*self.level(block, c)) if self.ok else None

    def diff(self, block, a, b, test=False):
        if not self.ok:
            return None
        (xa, ra), (xb, rb) = self.level(block, a), self.level(block, b)
        return interval(xa - xb, ra - rb, test)

    def coverage(self, c):
        """(SMOS_X - SMOS_src) / (SMOS_nat - SMOS_src), the ratio formed in every replicate."""
        if not self.ok:
            return None
        (x, rx), (s, rs), (n, rn) = (self.level('smos', k) for k in (c, 'src', 'nat'))
        span = np.round(rn - rs, 10)
        good = span != 0                             # else the ratio is undefined
        if round(n - s, 10) == 0 or good.sum() < 2:
            return None
        return dict(interval((x - s) / (n - s), (rx[good] - rs[good]) / (rn[good] - rs[good])),
                    replicates_undefined=int(np.sum(~good)), replicates_nat_below_src=int(np.sum(span < 0)))


# ── family LT, its secondary model and the other estimators ──

def family_lt(panel, tested=None):
    """LT-1 and LT-2 on the raters of a panel. tested: whether LT is confirmatory, which is judged once, on the kept
    raters (§7.1); None: this panel is theirs."""
    if tested is None:
        tested = min(panel.n.values()) >= MIN_PER_HALF
    return decide({h: panel.diff(b, MVC, CRT, test=True) for h, b in LT.items()}, panel.n, tested)


def decide(rows, n, tested):
    """Holm over 2 where LT is confirmatory; otherwise it is descriptive."""
    flags = stats.holm([rows[h]['p'] for h in LT], ALPHA) if tested and all(rows.values()) else [None] * len(LT)
    for h, flag in zip(LT, flags):
        if rows[h]:
            rows[h].update(reject=flag, decision='descriptive' if flag is None else 'no difference shown' if not flag
                           else f'{NAME[MVC if rows[h]["est"] > 0 else CRT]} higher')
    return {'rows': rows, 'n': dict(n), 'tested': tested}


def crossed(values, B_=B, seed=SEED):
    """(mean, replicates) of [(rater, item, value)] under the unstratified crossed rater x item bootstrap: the mean over
    all ratings (§9.4; the journal's function, unchanged)."""
    raters = sorted({v[0] for v in values})
    items = sorted({v[1] for v in values})
    ri, ii = {r: k for k, r in enumerate(raters)}, {i: k for k, i in enumerate(items)}
    S = np.zeros((len(raters), len(items)))
    N = np.zeros_like(S)
    for r, i, v in values:
        S[ri[r], ii[i]] += v
        N[ri[r], ii[i]] += 1
    rng = np.random.default_rng(seed)
    reps = np.empty(B_)
    for lo in range(0, B_, 1000):
        m = min(1000, B_ - lo)
        cr = stats._counts(rng.integers(0, len(raters), (m, len(raters))), len(raters))
        ci = stats._counts(rng.integers(0, len(items), (m, len(items))), len(items))
        num = np.einsum('br,ri,bi->b', cr, S, ci)
        den = np.einsum('br,ri,bi->b', cr, N, ci)
        bad = den <= 0
        while bad.any():
            k = int(bad.sum())
            cr[bad] = stats._counts(rng.integers(0, len(raters), (k, len(raters))), len(raters))
            ci[bad] = stats._counts(rng.integers(0, len(items), (k, len(items))), len(items))
            num[bad] = np.einsum('br,ri,bi->b', cr[bad], S, ci[bad])
            den[bad] = np.einsum('br,ri,bi->b', cr[bad], N, ci[bad])
            bad = den <= 0
        reps[lo:lo + m] = num / den
    return float(S.sum() / N.sum()), reps


def by_ratings(panel, block):
    """mvc_v1 - crtal as the mean over all (rater, item) ratings, under the stratified bootstrap of §9.1 (§9.4)."""
    (xa, ra), (xb, rb) = panel.item_means(block, MVC), panel.item_means(block, CRT)
    w = np.array([panel.n[half_of(it)] for it in panel.items], float)        # the ratings an item has
    return np.average(xa - xb, weights=w), np.average(np.take_along_axis(ra - rb, panel.drawn, 1), axis=1,
                                                      weights=w[panel.drawn])


def mixed(values):
    """Secondary (§9.2): d ~ 1 + (1 | rater) + (1 | item), REML, as stats.variance_components fits it, with the Wald SE
    and 95 % CI of the intercept from the fitted covariance. With one difference per rater and item, the rater x item
    component cannot be told from the residual: their sum is reported."""
    d, raters, items = ([v[k] for v in values] for k in (2, 0, 1))
    try:
        vc = stats.variance_components(d, raters, items)
        if not vc['converged']:
            return {'error': 'the model did not converge'}
        ra, it = np.array(raters), np.array(items)
        rest = vc['sigma2_c'] + vc['sigma2_e']
        V = vc['sigma2_a'] * (ra[:, None] == ra) + vc['sigma2_b'] * (it[:, None] == it) + rest * np.eye(len(d))
        se = 1 / math.sqrt(np.linalg.solve(V, np.ones(len(d))).sum())
    except (ValueError, np.linalg.LinAlgError) as e:               # e.g. every difference equal
        return {'error': f'{type(e).__name__}: {e}'}
    return {'mu': vc['mu'], 'se': se, 'lo': vc['mu'] - 1.959964 * se, 'hi': vc['mu'] + 1.959964 * se,
            'sigma2_rater': vc['sigma2_a'], 'sigma2_item': vc['sigma2_b'], 'sigma2_rest': rest, 'method': vc['method']}


def lt_values(res, key, keep, block):
    return paired_diff([x for x in ratings(res, key, keep, block) if x[2] in (MVC, CRT)], MVC, CRT)


def sensitivity(res, key, sc, primary):
    """§9.4: LT-1 and LT-2 under each variant, with the decisions that change. The two variants that leave raters out by
    their answers to the six questions give the decisions only: whoever has the published ratings could find the raters
    whose absence gives a Δ or an interval, and so learn who answered what (§11.5)."""
    keep, n, tested, out = kept(sc), primary['n'], primary['tested'], {}
    if not all(n.values()):
        return out

    def add(name, lt, numbers=True):
        said = {h: 'descriptive' if not tested else lt['rows'][h]['decision'] if lt['rows'][h] else 'not estimable'
                for h in LT}
        out[name] = {'decisions': said, 'changed': [h for h in LT if said[h] != primary['rows'][h]['decision']],
                     **({'rows': lt['rows'], 'n': lt['n']} if numbers else {})}
    panel = Panel(res, key, keep)
    add('unstratified crossed bootstrap, mean over all ratings', decide(
        {h: interval(*crossed(lt_values(res, key, keep, b)), test=True) for h, b in LT.items()}, n, tested))
    add('stratified bootstrap, mean over all ratings', decide(
        {h: interval(*by_ratings(panel, b), test=True) for h, b in LT.items()}, n, tested))
    add('with screening rules 2-4 ignored', family_lt(Panel(res, key, kept(sc, rules=(1, 5))), tested))

    def answered(r, k, *answers):
        return (res[r].get('background') or {}).get(k) in answers
    for name, stay in (
            ('without raters who answered Yes or Not sure on hearing, Basic on English, or Other on the device',
             [r for r in keep if not (answered(r, 'hearing', 'Yes', 'Not sure') or answered(r, 'english', 'Basic') or
                                      answered(r, 'device', 'Other'))]),
            ('without raters who answered Yes on an earlier listening test of the group',
             [r for r in keep if not answered(r, 'previous_test', 'Yes')])):
        add(name, family_lt(Panel(res, key, stay), tested), numbers=False)
    return out


# ── descriptive analyses (§9.3) ──────────────────────────────

def ranks(x):
    from scipy.stats import rankdata
    return rankdata(x, axis=1)


def pearson(x, y):
    x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    den = np.sqrt((x * x).sum(1) * (y * y).sum(1))
    return np.divide((x * y).sum(1), den, out=np.full(len(x), np.nan), where=den > 0)


def spearman(x, y):
    """Spearman's rho of every row of x and y (average ranks)."""
    return pearson(ranks(x), ranks(y))


def kendall(x, y):
    """Kendall's tau-b of every row of x and y."""
    i, j = np.triu_indices(x.shape[1], 1)
    a, b = np.sign(x[:, i] - x[:, j]), np.sign(y[:, i] - y[:, j])
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.divide((a * b).sum(1), den, out=np.full(len(x), np.nan), where=den > 0)


def agreement(panel, objective):
    """Spearman's rho over the (item, converted condition) cells and Kendall's tau of the four system means, listeners
    against an objective score; the intervals from the replicates of §9.1."""
    out = {}
    for block, score in AGREEMENT:
        cells = [panel.item_means(block, c) for c in CONVERTED]
        x = np.stack([p for p, _ in cells], 1)                                                # (items, systems)
        y = np.array([[objective[score][it['pair_id'], c] for c in CONVERTED] for it in panel.items])
        rx = np.stack([np.take_along_axis(r, panel.drawn, 1) for _, r in cells], 2)           # (B, items, systems)
        ry = y[panel.drawn]

        def both(stat, shape):
            est, reps = stat(shape(x[None]), shape(y[None]))[0], stat(shape(rx), shape(ry))
            good = reps[np.isfinite(reps)]
            return interval(est, good) if np.isfinite(est) and len(good) > 1 else None
        out[f'{block.upper()} and {score}'] = {
            'rho': both(spearman, lambda v: v.reshape(len(v), -1)),
            'tau': both(kendall, lambda v: np.round(v.mean(1), 10)),
            'cells': x.size, 'objective_means': dict(zip(CONVERTED, map(float, y.mean(0))))}
    return out


def ecapa_coverage(ecapa, items):
    """Plan §3.6 on the test's own VCTK-2k items with P: (E_out - E_src) / (E_tgt - E_src)."""
    pids = [it['pair_id'] for it in items if it['set'] == 'vctk2k' and it['has_P']]
    if not pids:
        return {'n': 0}

    def m(c):
        return float(np.mean([ecapa[p, c] for p in pids]))
    return {'n': len(pids), **{c: (m(c) - m('source_copy')) / (m('target_copy') - m('source_copy')) for c in CONVERTED}}


def background(res, raters):
    """How many of the raters gave each answer to the questions about the rater (none of them: "not answered")."""
    out = {}
    for k in BACKGROUND_KEYS:
        n = {}
        for r in raters:
            v = (res[r].get('background') or {}).get(k) or 'not answered'
            n[v] = n.get(v, 0) + 1
        out[k] = dict(sorted(n.items()))
    return out


def session_minutes(res, raters):
    """Minutes from the consent to the last rating (pauses included), and the time on the trial screens alone."""
    wall = [(when(res[r]['finished']) - when(res[r]['started'])).total_seconds() / 60 for r in raters]
    trial = [sum(v or 0 for v in res[r]['block_ms'].values()) / 60000 for r in raters]
    return {k: {'median': float(np.median(v)), 'min': float(min(v)), 'max': float(max(v))} if v else None
            for k, v in (('wall', wall), ('trial_screens', trial))}


def plays(res, raters):
    """Plays per trial and clip of the two blocks: the mean and the largest."""
    out = {}
    for name, block, field in (('MOS clip', 'mos', 'plays'), ('SMOS reference', 'smos', 'plays_ref'),
                               ('SMOS sample', 'smos', 'plays_stim')):
        v = [x[field] for r in raters for x in res[r]['responses'][block]]
        out[name] = {'mean': float(np.mean(v)), 'max': int(max(v))} if v else None
    return out


def item_notes(doc):
    """The items the paper lists (§9.3): cut references, no parallel recording, LTC-2k speakers in two roles."""
    items = doc['items']
    ltc = [it for it in items if it['set'] == 'ltc2k']
    return {'cut_reference': sorted(it['pair_id'] for it in items if it['audio']['ref']['cut_s']),
            'without_P': {s: sorted(it['pair_id'] for it in items if it['set'] == s and not it['has_P'])
                          for s in bs.SETS},
            'ltc_source_and_target': sorted({str(it['source_speaker']) for it in ltc} &
                                            {str(it['target_speaker']) for it in ltc})}


def by_route(res, key, sc, listed):
    """§9.3: what became of the codes of each route, and LT-1 and LT-2 on its kept raters alone (CIs) where both halves
    have one."""
    out, keep = {}, kept(sc)
    for route in ROUTES:
        mine = {r: x for r, x in res.items() if x['route'] == route}
        panel = Panel(res, key, [r for r in keep if r in mine])
        out[route] = {'halves': flow(mine, sc, [x for x in listed if x['route'] == route]),
                      'lt': {h: panel.diff(b, MVC, CRT) for h, b in LT.items()}}
    return out


# ── the objective scores of the items (T1, DNSMOS, ECAPA) ────

def read_scores(path, systems, fields, pids):
    """{(pair_id, name, field): value} of the rows of systems ({row system: name}) and pids."""
    out = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            m = bs.SYSTEM_RE.search(line, 0, 2000)
            if m and m.group(1) not in systems or not line.strip():
                continue
            r = json.loads(line)
            if r['system'] in systems and r['pair_id'] in pids:
                for k in fields:
                    v = r.get(k)
                    if not isinstance(v, (int, float)) or not math.isfinite(v):
                        raise SystemExit(f'ERROR: {path}: no {k} for {r["pair_id"]} of {r["system"]}')
                    if (r['pair_id'], systems[r['system']], k) in out:
                        raise SystemExit(f'ERROR: {path}: two rows for {r["pair_id"]} of {r["system"]}')
                    out[r['pair_id'], systems[r['system']], k] = float(v)
    return out


def load_objective(doc, mr, v1, seen):
    """{score: {(pair_id, condition): value}} of the four scores of §9.3 for the 32 items; seen collects the files."""
    score = {'utmos': 'UTMOS', 'sim_wavlm': 'WavLM-SV SIM', 'P808': 'DNSMOS P808', 'sim_ecapa': 'ECAPA SIM'}
    out = {v: {} for v in score.values()}

    def add(path, systems, fields, pids):
        seen.append(path)
        for (p, c, k), v in read_scores(path, systems, fields, pids).items():
            out[score[k]][p, c] = v
    for s in bs.SETS:
        pids = {it['pair_id'] for it in doc['items'] if it['set'] == s}
        for c in CONVERTED:
            tree, system = bs.SYSTEMS[c]
            path = bs.rows_path(tree, s, os.path.join(mr, 'm'), os.path.join(v1, 'm'))
            if sha256(path) != doc['inputs']['rows'][c][s]['sha256']:
                raise SystemExit(f'ERROR: {path} is not the file the items were drawn from')
            add(path, {system: c}, ('utmos', 'sim_wavlm'), pids)
            add(os.path.join(mr, 'dnsmos', f'{s}_{bs.BUDGET}_{system}.jsonl'), {system: c}, ('P808',), pids)
        for root, systems in ((mr, (MVC,)), (v1, (CRT, 'seedvc', 'knnvc'))):
            names = {bs.SYSTEMS[c][1]: c for c in systems}
            if root == v1:
                names.update(source_copy='source_copy', target_copy='target_copy')
            add(os.path.join(root, 'x2', 'ecapa', f'{s}_{bs.BUDGET}.jsonl'), names, ('sim_ecapa',), pids)
    for name, rows in out.items():
        missing = [(it['pair_id'], c) for it in doc['items'] for c in CONVERTED + (
            ('source_copy', 'target_copy') if name == 'ECAPA SIM' and it['set'] == 'vctk2k' and it['has_P'] else ())
            if (it['pair_id'], c) not in rows]
        if missing:
            raise SystemExit(f'ERROR: {name}: no row for {missing[0]}')
    return out


# ── the analysis ─────────────────────────────────────────────

def analyse(res, key, doc, listed, status, objective):
    sc = screen(res, key)
    keep = kept(sc)
    panels = {p: Panel(res, key, keep, p) for p in PARTS}
    main = panels['pooled']
    lt = family_lt(main)
    conditions = {'mos': key['design']['mos_conditions'], 'smos': key['design']['smos_conditions']}
    out = {'raters': flow(res, sc, listed), 'kept_per_half': per_half(res, keep), 'codes': status['codes'], 'lt': lt,
           'mixed': {h: mixed(lt_values(res, key, keep, b)) for h, b in LT.items()} if keep else None,
           'levels': {b: {c: {p: panels[p].mean(b, c) for p in PARTS if b == 'smos' or p not in ('same', 'cross')}
                          for c in conditions[b]} for b in BLOCKS},
           'diffs': {b: {f'{x} - {y}': {p: panels[p].diff(b, x, y) for p in ('pooled',) + bs.SETS}
                         for x, y in DIFFS[b]} for b in BLOCKS},
           'smos_by_gender': {f'{MVC} - {y}': {p: panels[p].diff('smos', MVC, y) for p in ('same', 'cross')}
                              for y in CONVERTED[1:]},
           'coverage': {c: {p: panels[p].coverage(c) for p in PARTS} for c in CONVERTED},
           'ecapa_coverage': ecapa_coverage(objective['ECAPA SIM'], key['items']), 'ecapa_coverage_980': COVERAGE_980,
           'agreement': agreement(main, objective) if main.ok else None,
           'sensitivity': sensitivity(res, key, sc, lt),
           'lt_per_set': {h: {s: panels[s].diff(b, MVC, CRT) for s in bs.SETS} for h, b in LT.items()},
           'routes': by_route(res, key, sc, listed), 'items': item_notes(doc),
           'disabled_in_export': sorted(x['rater_id'] for x in listed if x['disabled'] and x['rater_id'] in res)}
    out['wording'] = wording(out)
    return out


def wording(o):
    """The sentences §15 fixes for what was found."""
    lt, L = o['lt'], []
    if not lt['tested']:
        L.append('Fewer than 8 screened raters in a half: the test is called "a descriptive listening test".')
    more = {'mos': 'more natural', 'smos': 'more similar to the target speaker'}
    noun = {'mos': 'naturalness', 'smos': 'similarity'}
    for h, b in LT.items():
        x = lt['rows'][h]
        if not x:
            continue
        if x['reject']:
            a, c = (MVC, CRT) if x['est'] > 0 else (CRT, MVC)
            L.append(f'{h}: listeners rated {NAME[a]} as {more[b]} than {NAME[c]} (Δ {ci(x)}, Holm over 2).' +
                     ('' if a == MVC else ' To be stated in the abstract, beside the H1 result.'))
        elif lt['tested']:
            L.append(f'{h}: no difference in rated {noun[b]} shown (Δ {ci(x)}).')
        else:
            L.append(f'{h}: mvc_v1 - CRT-AL in rated {noun[b]}: Δ {ci(x)}, p {f(x["p"], 4)}, descriptive, no decision.')
    for b in ('smos', 'mos'):
        for y in ('seedvc', 'knnvc'):
            x = o['diffs'][b][f'{MVC} - {y}']['pooled']
            if not x:
                continue
            if x['lo'] <= 0 <= x['hi']:
                L.append(f'{b.upper()}, mvc_v1 - {NAME[y]}: Δ {ci(x)}, descriptive; the interval contains 0.')
                continue
            a, c = (MVC, y) if x['est'] > 0 else (y, MVC)
            L.append(f'{b.upper()}: listeners rated {NAME[a]} as {more[b]} than {NAME[c]} (Δ {ci(x)}, descriptive).' +
                     ('' if a == MVC else ' Any sentence of the abstract on the listening test says so too.'))
    return L + [
        'The gold rules of §8 remove raters who rate natural speech low or the source high, which favours the natural '
        'anchors.',
        'The values are relative to this test: non-native listeners, this rater group (both access routes together), '
        'and this range of conditions, with CRT-AL as a low anchor. They are not compared with MOS values from other '
        'papers.',
        'The request of §6.3 to take the test in two sittings did not apply: there was no pilot (deviation of 15 Dec '
        '2026, 12:17), and every rater read that one or two sittings are possible.',
        'Development draw (§0.2 item 6): while the builder was being written, the draw ran once on the real pair '
        'lists, with another seed string, six conditions and none of the duration, speaker, sentence or exclusion '
        'rules. Only AI agents read its item list, no person did, and the file was deleted on 29 Oct 2026. It is not '
        'the draw of this test.']


# ── report ───────────────────────────────────────────────────

def f(x, n=2):
    if x is None:
        return 'n/a'
    text = f'{x:.{n}f}'
    return text if float(text) else text.lstrip('-')


def decimals(x, n=2):
    """2, or more where an interval that excludes 0 would seem to touch it."""
    while n < 4 and x['lo'] * x['hi'] > 0 and not (float(f(x['lo'], n)) and float(f(x['hi'], n))):
        n += 1
    return n


def ci(x):
    """est [lo, hi]"""
    if not x or x.get('est') is None:
        return 'n/a'
    n = decimals(x)
    return f'{f(x["est"], n)} [{f(x["lo"], n)}, {f(x["hi"], n)}]'


def names(pair):
    return ' - '.join(NAME[c] for c in pair.split(' - '))


def table(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in
                                                                        rows] + ['']


def render(o):
    lt, n = o['lt'], o['kept_per_half']
    L = ['# Listening test of mvc_v1: results', '', f'Under `mvc/LISTENING_ADDENDUM_mvc_v1.md` and the deviations of '
         f'`mvc/DEVIATIONS_mvc_v1.md`. Written by `mvc/mos/analyse_listening.py` (sha256 {o["script_sha256"]}). '
         f'Δ is always mvc_v1 (or the first system named) minus the other. Intervals: 95 %, crossed bootstrap over '
         f'raters (within halves) and items (within set and half), B = {B}, seed {SEED}.', '']
    if o.get('dry_run'):
        L += ['**DRY RUN: synthetic data, not a result.**', '']
    L += ['## Raters', '', f'Collection closed on {o["closed"]}; the export was made on {o["exported"]}. Kept: '
          f'{n["A"] + n["B"]} raters (half A {n["A"]}, half B {n["B"]}; target {TARGET_PER_HALF}, at least '
          f'{MIN_PER_HALF} for a decision). Codes issued: {o["codes"]["issued"]} of at most {o["codes"]["max"]}, '
          'deleted ones included.', '', *flow_table(o['raters']), 'A rater can be excluded by more than one rule. '
          'Rules 2-4 are applied to raters who completed both blocks.', '']
    if o['late']:
        L += [f'Sessions left out because they began after the close (§7.1): {o["late"]}.', '']
    if o['missing']:
        L += [f'The test closed early, which takes {TARGET_PER_HALF} kept raters in each half (§7.1), but '
              f'{o["missing"]} of these are missing here. Codes have been deleted: these raters may have withdrawn.',
              '']
    if o['disabled_in_export']:
        L += [f'Raters in the export whose code is disabled: {", ".join(o["disabled_in_export"])}.', '']

    L += ['## mvc_v1 against the other systems', '']
    rows = []
    for h, b in LT.items():
        x, m = lt['rows'][h] or {}, (o['mixed'] or {}).get(h) or {}
        model = ci(dict(m, est=m['mu'])) if 'mu' in m else f'not estimable ({m.get("error", "no rater")})'
        rows.append((f'{h}: {b.upper()}, mvc_v1 - CRT-AL', ci(x), f(x.get('se')), f(x.get('p'), 4),
                     x.get('decision', 'n/a'), model))
    for b in ('smos', 'mos'):
        for y in ('seedvc', 'knnvc'):
            x = o['diffs'][b][f'{MVC} - {y}']['pooled']
            rows.append((f'{b.upper()}, mvc_v1 - {NAME[y]}', ci(x), f((x or {}).get('se')), '–', 'descriptive', '–'))
    L += table(['Comparison', 'Δ [95 % CI]', 'SE', 'p', 'Decision (Holm over 2)', 'Mixed model, intercept [Wald CI]'],
               rows)
    L += ['The author chose to confirm only against CRT-AL (addendum §1); every other comparison is descriptive.', '']
    L += ['## Sentences fixed by §15', ''] + [f'- {x}' for x in o['wording']] + ['']

    for b, title in (('mos', 'MOS (naturalness)'), ('smos', 'SMOS (similarity to the target speaker)')):
        parts = ('pooled',) + bs.SETS + (('same', 'cross') if b == 'smos' else ())
        L += [f'## {title}', ''] + table(['Condition', 'Pooled', 'VCTK-2k', 'LTC-2k', 'Same gender', 'Cross gender'][
            :1 + len(parts)], [[NAME[c]] + [ci(x[p]) for p in parts] for c, x in o['levels'][b].items()])
        rows = [[f'mvc_v1 - CRT-AL ({h})', ci(lt['rows'][h])] + [ci(o['lt_per_set'][h][s]) for s in bs.SETS]
                for h, bb in LT.items() if bb == b]
        rows += [[names(k)] + [ci(x[p]) for p in ('pooled',) + bs.SETS] for k, x in o['diffs'][b].items()]
        L += table(['Difference', 'Pooled', 'VCTK-2k', 'LTC-2k'], rows)
    L += ['## SMOS by gender stratum', ''] + table(['Difference', 'Same gender', 'Cross gender'], [
        [names(k), ci(x['same']), ci(x['cross'])] for k, x in o['smos_by_gender'].items()])

    e = o['ecapa_coverage']
    L += ['## Coverage of the way from the source to the target speaker', '', 'Listeners: (SMOS of the system - SMOS '
          'of the source) / (SMOS of the natural target - SMOS of the source). '
          f'ECAPA: the same ratio of speaker similarity, on the {e["n"]} VCTK-2k items with a parallel recording and '
          'on the 980 VCTK-2k pairs of the plan.', '']
    L += table(['System', 'Listeners, pooled', 'VCTK-2k', 'LTC-2k', 'Same gender', 'Cross gender', 'ECAPA, the items',
                'ECAPA, 980 pairs'],
               [[NAME[c]] + [ci(x[p]) for p in PARTS] + [f(e.get(c)), f(COVERAGE_980[c], 3)]
                for c, x in o['coverage'].items()])
    got = [x for parts in o['coverage'].values() for x in parts.values() if x]
    if got:
        undefined, below = (max(x[k] for x in got) for k in ('replicates_undefined', 'replicates_nat_below_src'))
        L += [f'The ratio is undefined in at most {undefined} of the {B} replicates of an interval; these are left '
              f'out. The natural target is rated below the source in at most {below} of them.', '']
    if o['agreement']:
        L += ['## Agreement with the objective scores', ''] + table(
            ['Listeners and score', "Spearman's ρ over the cells", 'Cells', "Kendall's τ of the four system means"],
            [[k, ci(x['rho']), x['cells'], ci(x['tau'])] for k, x in o['agreement'].items()])

    L += ['## Sensitivity analyses', '']
    rows = []
    for name, x in o['sensitivity'].items():
        cells = [f'{ci(x["rows"][h])}, p {f(x["rows"][h]["p"], 4)}: {said}' if 'rows' in x else said
                 for h, said in x['decisions'].items()]
        rows.append([name, f'{x["n"]["A"]} / {x["n"]["B"]}' if 'n' in x else 'not given', *cells,
                     ', '.join(x['changed']) or 'none'])
    L += table(['Variant', 'Raters A / B', 'LT-1', 'LT-2', 'Decisions that change'], rows)
    if not lt['tested']:
        L += ['LT is descriptive, so there is no decision that a variant could change.', '']
    L += ['The variants that leave raters out by their answers to the six questions are reported as decisions only: '
          'next to the published ratings, their numbers could show who gave which answer (addendum §11.5).', '']

    L += ['## By access route', '']
    for route, x in o['routes'].items():
        if not any(sum(v.values()) for v in x['halves'].values()):
            L += [f'No rater came by the {route} route.', '']
            continue
        L += [f'### {route}', '', *flow_table(x['halves']), f'LT-1 {ci(x["lt"]["LT-1"])}, LT-2 {ci(x["lt"]["LT-2"])} '
              'on the kept raters of this route (descriptive).', '']

    s = o['items']
    L += ['## Sessions and listeners', '', 'The session length, the plays per trial and the answers to the questions '
          'about the rater are in a file of their own, which is published with the ratings. Two versions of these '
          'numbers, from before and after a withdrawal, would show the answers of the rater who withdrew.', '',
          '## Items', '',
          f'- SMOS reference cut to 10 s ({len(s["cut_reference"])}): {", ".join(s["cut_reference"]) or "none"}.',
          f'- Items without a parallel recording: VCTK-2k {", ".join(s["without_P"]["vctk2k"]) or "none"}; LTC-2k '
          f'{len(s["without_P"]["ltc2k"])} of 16.',
          f'- LTC-2k speakers who are the source of one item and the target of another: '
          f'{", ".join(s["ltc_source_and_target"]) or "none"}.', '', '## Inputs (sha256)', '']
    L += [f'- `{k}`: {v}' for k, v in o['inputs']]
    L += ['', 'Computed with ' + ', '.join(f'{k} {v}' for k, v in o['versions'].items()) + '.']
    return '\n'.join(L) + '\n'


def flow_table(halves):
    return table(['', 'Half A', 'Half B'], [[k, halves['A'][k], halves['B'][k]] for k in halves['A']])


def render_listeners(res, sc):
    """§9.3: the session length, the plays per trial and the answers to the questions about the rater, over the kept
    raters, and by route if both routes have enough of them: the ratings name the route of a rater, so the total less
    the counts of one route would tell the answers of the few raters of the other."""
    keep = kept(sc)
    route = {x: [r for r in keep if res[r]['route'] == x] for x in ROUTES}
    few = f'fewer than {MIN_SHOWN} kept raters, and the numbers could show the answers of single raters.'
    L = ['# Listening test of mvc_v1: sessions and listeners', '', 'Written by `mvc/mos/analyse_listening.py`. To be '
         'published with the ratings, and only from the last version of the analysis. The answers about hearing are '
         'not counted: the raters were told that they only serve to check whether the results change without those who '
         'report a problem.', '']
    if len(keep) < MIN_SHOWN:
        return '\n'.join([*L, f'Nothing is given, because there are {few}', ''])
    groups = {'Kept raters': keep}
    if min(map(len, route.values())) >= MIN_SHOWN:
        groups.update({f'Kept raters of the {x} route': v for x, v in route.items()})
    elif all(route.values()):
        L += [f'Nothing is given by access route, because one of them has {few}', '']
    for name, raters in groups.items():
        s, heard = session_minutes(res, raters), plays(res, raters)
        L += [f'## {name}: {len(raters)}', '',
              f'- Session: median {f(s["wall"]["median"], 0)} min from the consent to the last rating, pauses included '
              f'({f(s["wall"]["min"], 0)} to {f(s["wall"]["max"], 0)}); median {f(s["trial_screens"]["median"], 0)} '
              'min on the trial screens.',
              '- Plays per trial: ' + '; '.join(
                  f'{k} mean {f(v["mean"])}, at most {v["max"]}' for k, v in heard.items()) + '.']
        L += [f'- {k}: ' + ', '.join(f'{v} ({n})' for v, n in a.items()) for k, a in background(res, raters).items()]
        L += ['']
    return '\n'.join(L)


# ── files ────────────────────────────────────────────────────

RATING_COLUMNS = ('rater_id', 'route', 'half', 'kept', 'excluded_by_rules', 'block', 'position', 'trial', 'kind',
                  'item', 'set', 'genders', 'condition', 'rating')


def rating_rows(res, key):
    """The ratings for publication (§11.5), of the raters who passed the sound check and answered every trial: the
    answers of the others are not used, and so not published. Nothing else about a rater: no code, answer to the six
    questions, browser, time, number of plays or response time."""
    sc = screen(res, key)
    for rid in sorted(kept(sc, rules=(1, 5))):
        r = res[rid]
        for block in BLOCKS:
            for pos, x in enumerate(r['responses'][block], 1):
                t = key['trials'][x['tid']]
                yield (rid, r['route'], r['half'], int(not sc[rid]), ' '.join(map(str, sc[rid])), block, pos, x['tid'],
                       t['kind'], t['pair_id'], t['set'], t['genders'], t['condition'], x['rating'])


def shown(path):
    """The name of an input in the report: within the repository, or the file name alone."""
    rel = os.path.relpath(path, ROOT)
    return os.path.basename(path) if rel.startswith('..') else rel


def run_screen(a):
    key = read_json(a.key)
    res, _, _ = load_export(read_export(a.export)[1], key, clips=False)
    done = {r: x for r, x in res.items() if x.get('finished')}
    sc = screen(done, key)
    for rid, why in sc.items():
        print(f'{rid} (half {done[rid]["half"]}): ' + (
            'excluded: ' + '; '.join(REASONS[k] for k in why) if why else 'kept'))
    n = per_half(done, kept(sc))
    print(f'{len(res)} raters in the export, {len(done)} have answered every trial. Kept: half A {n["A"]}, half B '
          f'{n["B"]}. The stopping rule (at least {TARGET_PER_HALF} in each half) is '
          f'{"met" if min(n.values()) >= TARGET_PER_HALF else "not met"}.')
    return sc


def rounded(x, n=2):
    """The numbers of the .json with the decimals of the report (p: 4). With all of them, the version from before a
    withdrawal and the published ratings of the others would give back every rating of the rater who withdrew."""
    if isinstance(x, dict):
        n = decimals(x) if x.get('est') is not None else 2
        return {k: v if k.startswith('ecapa') else rounded(v, {'p': 4, 'se': 2}.get(k, n)) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return (round(x, n) or 0.0) if isinstance(x, float) else x            # 0.0 and not -0.0


def run_final(a):
    outputs = [a.ratings, os.path.splitext(a.ratings)[0] + '_listeners.md', a.out + '.json', a.out + '.md']
    for p in outputs:
        if os.path.exists(p):
            raise SystemExit(f'ERROR: {p} exists: the analysis runs once (§9.5)')
        if not os.path.isdir(os.path.dirname(os.path.abspath(p))):
            raise SystemExit(f'ERROR: no folder for {p}')
    key, doc, manifest = read_json(a.key), read_json(a.items), read_json(a.manifest)
    if (sha256(a.items), sha256(a.key)) != (manifest['items_sha256'], manifest['key_sha256']) or (
            key['items_sha256'] != manifest['items_sha256']):
        raise SystemExit('ERROR: the key, items.json and the build manifest do not belong together')
    name, files = read_export(a.export)
    made = re.fullmatch(r'\w+_(\d{8}-\d{6})', name)
    if not made:
        raise SystemExit(f'ERROR: {name} is not a name the site gives an export (<package>_<time>): it tells when the '
                         f'export was made')
    made = datetime.strptime(made[1], '%Y%m%d-%H%M%S').replace(tzinfo=timezone.utc)
    res, listed, status = load_export(files, key)
    res, listed, late, missing = after_the_close(res, key, listed, status, a.closed, made)
    seen = [a.key, a.items, a.manifest]
    objective = load_objective(doc, a.mvc_results, a.journal_results, seen)
    o = {'script_sha256': sha256(__file__), 'stats_sha256': STATS_SHA256, 'dry_run': bool(key.get('dry_run')),
         'closed': clock(a.closed), 'exported': clock(made), 'late': late, 'missing': missing,
         **analyse(res, key, doc, listed, status, objective)}
    sums = {k: hashlib.sha256(files[k]).hexdigest() for k in sorted(files)}
    each = ''.join(f'{v}  {k}\n' for k, v in sums.items() if k.startswith('results/'))
    # one checksum for all results files (`shasum -a 256 results/* | shasum -a 256`): a list by rater would tell who
    # stopped, and the file of somebody who left at once can be guessed from its checksum
    o['inputs'] = [[f'export/{name}/{k}', sums[k]] for k in ('raters.json', 'status.json')] + [
        [f'export/{name}/results/*', hashlib.sha256(each.encode()).hexdigest()]] + [
        [shown(p), sha256(p)] for p in dict.fromkeys(seen)]
    o['versions'] = {'python': platform.python_version(),
                     **{k: metadata.version(k) for k in ('numpy', 'scipy', 'statsmodels', 'pandas')}}
    ratings_csv = io.StringIO()
    csv.writer(ratings_csv, lineterminator='\n').writerows([RATING_COLUMNS, *rating_rows(res, key)])
    texts = [ratings_csv.getvalue(), render_listeners(res, screen(res, key)),
             json.dumps(rounded(o), indent=1, ensure_ascii=False) + '\n', render(o)]
    for p, text in zip(outputs, texts):                        # nothing is written before everything is computed
        with open(p, 'x', encoding='utf-8', newline='') as fo:
            fo.write(text)
    print('written: ' + ', '.join(outputs))
    return o


def main(argv=None):
    if sha256(stats.__file__) != STATS_SHA256:
        raise SystemExit(f'ERROR: {stats.__file__} is not the frozen version (§9.5)')
    private = os.path.join(os.environ.get('MOS_DATA_DIR') or os.path.expanduser('~/mos_data'), 'private')
    ap = argparse.ArgumentParser(description='Screening and analysis of the mvc_v1 listening test (module text).')
    sub = ap.add_subparsers(dest='mode', required=True)
    for mode in ('screen', 'final'):
        p = sub.add_parser(mode)
        p.add_argument('--export', required=True, help='the folder the site wrote, or - for a tar stream of it')
        p.add_argument('--key', default=os.path.join(private, 'key.json'))
        if mode == 'final':
            p.add_argument('--closed', required=True, type=closing, help='logged time of the close, +07:00, as '
                           '2027-01-31T23:59, which is the latest')
            p.add_argument('--items', default=os.path.join(private, 'items.json'))
            p.add_argument('--manifest', default=os.path.join(ROOT, 'mvc', 'LISTENING_BUILD_mvc_v1.json'))
            p.add_argument('--mvc_results', default=os.path.join(ROOT, 'paper/mimi_vc/results'))
            p.add_argument('--journal_results', default=os.path.join(ROOT, 'paper/journal_extension/results/v1'))
            p.add_argument('--out', default=os.path.join(ROOT, 'mvc', 'LISTENING_RESULTS_mvc_v1'))
            # not in the repository, which is public: a rater can withdraw until the paper is published
            p.add_argument('--ratings', default=os.path.join(os.path.dirname(private), 'LISTENING_RATINGS_mvc_v1.csv'))
    a = ap.parse_args(argv)
    try:
        return run_screen(a) if a.mode == 'screen' else run_final(a)
    except FileNotFoundError as e:
        raise SystemExit(f'ERROR: no file {e.filename}')


if __name__ == '__main__':
    main()
