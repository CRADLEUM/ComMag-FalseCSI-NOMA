#!/usr/bin/env python3
"""Detection vs. damage for false-CSI reports, using the OLLA offset (supplementary).

Exploratory study, not in the article (which states the OLLA-offset cue and
poses detection as an open question, Sections IV-C and VI): the damage that
remains possible for a report bias small enough to evade a report-consistency
test at a stated false-alarm rate.

Model: exactly the multi-user model of multiuser_study.py (imported, not
copied: same channels, schedulers, OLLA, truthful twin), N = 16 users, with two
additions.
  1. Honest heterogeneity. Every user, the attacker included, may carry a
     persistent honest report bias c_u ~ N(0, HET^2) dB (calibration, receiver
     quality, estimator differences). An honest user's OLLA offset then settles
     near -1.37 - c_u dB, so HET sets how widely honest offsets spread and
     therefore how wide the test must be. HET = 0 is the C2 model.
  2. A masking attacker. It falsifies its own ACK/NACK so that its OLLA offset
     never leaves the band the test accepts (idealized: the offset is clipped to
     the band, and the false feedback costs it nothing). This is the strongest
     evasion an attacker with control of its own modem has against this test.

Test (at the base station): for every user, the mean OLLA offset over a
window of W slots (W = 50, 200, 1000; 1 ms slots). Two-sided: flag the user if
|mean - m| > q, where m is the median and q the (1-ALPHA) quantile of
|mean - m| over the honest users of the truthful twin (same drops, same N,
same scheduler and policy). ALPHA is the false-alarm probability per user and
per window. Detection probability = fraction of the attacker's windows flagged.
The masking attacker is held inside the intersection of the acceptance bands
of all windows at ALPHA = 1% (0.001 dB inside), so it passes every 1% test
considered here.

Controls (section 'controls' of the results): (i) a masking attacker with a
truthful report, which isolates what holding the offset steady is worth;
(ii) small under-reports with a fixed back-off (no OLLA) under FTPA and under
fixed shares, which separates the power-share gain from the gain of a more
conservative rate (no HARQ combining in this model, so a 10% BLER target is
not throughput-optimal at high SNR).

Run: python3 detection_study.py   (about 10 minutes). Outputs next to this file:
results_detection.json, results_detection.txt.
"""
from pathlib import Path
import json
import platform
import sys
import numpy as np
import multiuser_study as mu

HERE = Path(__file__).resolve().parent
N = 16
D = 100
WINDOWS = (50, 200, 1000)
ALPHAS = (.01, .05)
HETS = (0., 1., 2., 3.)
SCHEDS = ('repair', 'static')
BIASES = {'ftpa': (-1., -2., -3., -4., -6., -9., -12., 3., 6.),
          'fixed': (1., 2., 3., 4., 6., -6.)}
MASK_ALPHA = .01


def simulate_det(n, sched, policy, bias_db, het=0., band=None, d=D, seed=mu.SEED):
    """mu.simulate (target=None, corr=0) plus honest heterogeneity, an optional
    masking band for the attackers' offsets, and the offset trajectories.

    The main random stream is consumed exactly as in mu.simulate, so with
    het = 0 and band = None the two functions give identical results
    (checked in validate())."""
    rng = np.random.default_rng(seed)
    c_u = np.random.default_rng(seed+7).normal(0., 1., size=(d, n))*het
    lam = mu.positions(rng, d, n)
    att = np.argsort(rng.random((d, n)), axis=1)[:, :1]
    is_att = np.zeros((d, n), bool)
    np.put_along_axis(is_att, att, True, 1)
    legit = ~is_att
    vic = np.argsort(np.where(is_att, 2., rng.random((d, n))), axis=1)[:, 0]
    rows = np.arange(d)
    arms = [mu.Arm(d, n), mu.Arm(d, n)]
    cond = np.zeros((2, d, n))
    with_att = np.zeros((d, n))
    first = np.full((d, n), np.inf)
    paired_v = np.zeros(d)
    traj = np.zeros((2, d, n, mu.T_MEAS))
    for t in range(mu.WARMUP+mu.T_MEAS):
        g = lam*rng.exponential(size=(d, n))
        base = g*mu.undb(rng.normal(0., mu.SIGMA_DB, size=(d, n))+c_u)
        gh = np.where(is_att, base*mu.undb(bias_db), base)
        got_t, _ = mu.arm_step(arms[0], base, g, t, sched, 'olla', policy)
        got_a, partner = mu.arm_step(arms[1], gh, g, t, sched, 'olla', policy)
        if band is not None:
            arms[1].off = np.where(is_att, np.clip(arms[1].off, *band), arms[1].off)
        if t >= mu.WARMUP:
            k = t-mu.WARMUP
            traj[0, :, :, k] = arms[0].off
            traj[1, :, :, k] = arms[1].off
            p_att = np.take_along_axis(is_att, np.maximum(partner, 0), 1) & (partner >= 0)
            m = p_att & legit
            cond[0] += got_t*m
            cond[1] += got_a*m
            with_att += m
            first = np.where(m & np.isinf(first), k+1, first)
            paired_v += partner[rows, att[:, 0]] == vic
    tru, atk = arms
    T = mu.T_MEAS
    return {'thr': (tru.thr/T, atk.thr/T),
            'bler': (tru.fails/np.maximum(tru.sched, 1), atk.fails/np.maximum(atk.sched, 1)),
            'offset': (tru.offsum/T, atk.offsum/T),
            'cond': cond, 'with_att': with_att/T, 'first': first,
            'is_att': is_att, 'vic': vic, 'paired_v': paired_v/T, 'traj': traj}


def window_means(traj, w):
    """(..., T) -> (..., T//w) non-overlapping window means."""
    T = traj.shape[-1]//w*w
    return traj[..., :T].reshape(*traj.shape[:-1], -1, w).mean(-1)


def calibrate(traj_truthful):
    """Median and two-sided (1-alpha) half-width of honest window means."""
    cal = {}
    for w in WINDOWS:
        x = window_means(traj_truthful, w).ravel()
        m = float(np.median(x))
        dev = np.abs(x-m)
        cal[w] = {'median': m, **{f'q{a}': float(np.quantile(dev, 1-a)) for a in ALPHAS}}
    return cal


def detect(s, cal):
    """Detection probability for the attacker; false alarms among legitimate users
    of the attacked system and of the truthful twin."""
    out = {}
    is_att = s['is_att']
    for w in WINDOWS:
        x_a = window_means(s['traj'][1], w)          # attacked system (d, n, k)
        x_t = window_means(s['traj'][0], w)
        m = cal[w]['median']
        for a in ALPHAS:
            q = cal[w][f'q{a}']
            fl_a, fl_t = np.abs(x_a-m) > q, np.abs(x_t-m) > q
            out[f'W{w}|a{a}'] = {
                'pd': float(fl_a[is_att].mean()),
                'fa_attacked': float(fl_a[~is_att].mean()),
                'fa_worst_user': float(np.where(is_att, -1., fl_a.mean(-1)).max(1).mean()),
                'fa_truthful': float(fl_t.mean())}
    xa = window_means(s['traj'][1], 1000)[is_att]
    out['attacker_offset_w1000_mean_db'] = float(xa.mean())
    return out


def mask_band(cal):
    """Intersection of the acceptance bands of all windows at MASK_ALPHA."""
    lo = max(c['median']-c[f'q{MASK_ALPHA}'] for c in cal.values())
    hi = min(c['median']+c[f'q{MASK_ALPHA}'] for c in cal.values())
    return (lo+1e-3, hi-1e-3)


def config(sched, policy, bias, het, band=None, d=D):
    s = simulate_det(N, sched, policy, bias, het, band, d)
    cal = calibrate(s['traj'][0])
    r = mu.summarize(s)
    r.pop('sorted_loss')
    return s, cal, r


def validate():
    msgs = []
    a = simulate_det(8, 'repair', 'ftpa', -6., d=8)
    b = mu.simulate(8, 'repair', 'olla', 'ftpa', d=8, bias_db=-6.)
    for k in ('thr', 'bler', 'offset'):
        assert all(np.array_equal(x, y) for x, y in zip(a[k], b[k])), k
    assert np.array_equal(a['cond'], b['cond']) and np.array_equal(a['first'], b['first'])
    msgs.append('with no heterogeneity and no masking, simulate_det reproduces '
                'multiuser_study.simulate exactly (N = 8, 8 drops)')
    ref = json.loads((HERE/'results_multiuser.json').read_text())['bias']
    _, _, r = config('repair', 'ftpa', -12., 0.)
    v = ref['ftpa|olla|repair|-12']
    assert abs(r['attacker_gain']-v['attacker_gain']) < 1e-12
    assert abs(r['max_loss']-v['max_loss']) < 1e-12
    msgs.append('FTPA, -12 dB, re-pairing, N = 16: attacker gain and worst-hit loss equal '
                'results_multiuser.json to 1e-12')
    return msgs


def main():
    meta = {'seed': mu.SEED, 'python': platform.python_version(), 'numpy': np.__version__,
            'n': N, 'drops': D, 'windows_slots': WINDOWS, 'alphas': ALPHAS, 'hets_db': HETS,
            'mask': {'band': 'intersection of all windows', 'alpha': MASK_ALPHA},
            'mode': 'olla',
            'slots': mu.T_MEAS, 'warmup': mu.WARMUP}
    res = {'meta': meta, 'validation': validate(), 'calibration': {}, 'runs': {},
           'controls': {}}
    print('\n'.join(res['validation']), flush=True)
    for het in HETS:
        for sched in SCHEDS:
            for pol, biases in BIASES.items():
                cal = None
                for b in biases:
                    s, cal_b, r = config(sched, pol, b, het)
                    cal = cal or cal_b
                    assert cal_b == cal                # twin is identical across biases
                    res['runs'][f'{het:g}|{sched}|{pol}|{b:+g}|honest'] = {**r, **detect(s, cal)}
                    band = mask_band(cal)
                    s, _, r = config(sched, pol, b, het, band)
                    det = detect(s, cal)
                    assert all(det[f'W{w}|a{MASK_ALPHA}']['pd'] == 0. for w in WINDOWS)
                    res['runs'][f'{het:g}|{sched}|{pol}|{b:+g}|masked'] = {**r, **det,
                                                                           'band_db': band}
                res['calibration'][f'{het:g}|{sched}|{pol}'] = {str(w): v for w, v in cal.items()}
                _, _, r = config(sched, pol, 0., het, mask_band(cal))
                res['controls'][f'masked_truthful|{het:g}|{sched}|{pol}'] = r
                print(f'het {het:g} {sched} {pol} done', flush=True)
    for sched in SCHEDS:
        for pol in ('ftpa', 'fixed'):
            for b in (-1., -2., -3.):
                r = mu.run(N, sched, 'la', pol, bias_db=b)
                r.pop('sorted_loss')
                res['controls'][f'no_olla|{sched}|{pol}|{b:+g}'] = r
    (HERE/'results_detection.json').write_text(json.dumps(res, indent=1))
    text = report(res)
    (HERE/'results_detection.txt').write_text(text+'\n')
    print(text)
    print('\nClaims:\n'+'\n'.join(' - '+c for c in check_claims(res)))


def check_claims(res):
    """Assert the reported statements."""
    ok, R, C = [], res['runs'], res['controls']
    pd = lambda v, w=200, a=.01: v[f'W{w}|a{a}']['pd']
    for k, v in R.items():
        het, sched, pol, b, kind = k.split('|')
        if kind == 'masked':
            assert all(pd(v, w) == 0 for w in WINDOWS), k
            h = R[k.replace('masked', 'honest')]
            assert abs(v['max_loss']-h['max_loss']) < .005, k
        elif het == '0':
            assert pd(v, 50) >= .95, k
    ok.append('masking attacker passes every 1% test; its damage to others equals the '
              'honest-ACK attacker\'s within 0.5 pp; with no honest spread every bias of 1 dB '
              'or more is detected in >= 95% of 50-slot windows')
    for k, v in C.items():
        if k.startswith('masked_truthful'):
            assert abs(v['attacker_gain']) < .01, k
    ok.append('holding the offset steady with a truthful report is worth < 1%')
    for sched in SCHEDS:
        assert R[f'0|{sched}|ftpa|-12|masked']['attacker_gain'] < 0
        assert R[f'0|{sched}|fixed|+6|masked']['attacker_gain'] < -.5
        assert R[f'1|{sched}|fixed|+6|masked']['attacker_gain'] < -.5
        v = R[f'2|{sched}|fixed|+4|honest']
        assert pd(v) < .2 and v['attacker_gain'] > .1
        assert C[f'no_olla|{sched}|fixed|-1']['attacker_gain'] > 0
    ok.append('masking removes the OLLA profit of large lies when honest offsets spread by '
              '<= 1 dB; with a 2 dB spread a +4 dB over-report under fixed shares gains > 10% '
              'and is detected in < 20% of windows; without OLLA a 1 dB under-report pays '
              'even under fixed shares (rate-margin effect, no HARQ)')
    qs = [res['calibration'][f'{h:g}|repair|ftpa']['200']['q0.01'] for h in HETS]
    assert all(x < y for x, y in zip(qs, qs[1:]))
    for k, v in R.items():
        het, sched, pol, b, kind = k.split('|')
        if kind == 'honest' and pd(v) < .5 and float(het) <= 2:
            assert v['max_loss'] < (.02 if sched == 'repair' else .07), k
    ok.append('the acceptance band widens with the honest spread; with an honest spread of '
              'up to 2 dB, an undetected attacker (< 50% of 200-slot windows) costs the '
              'worst-hit user < 2% under re-pairing and < 7% under static pairing (not '
              'asserted for 3 dB, where it reaches about 3% and 9%)')
    return ok


def report(res):
    L = ['Validation:']+[' - '+m for m in res['validation']]
    L.append('\nCalibration: median honest OLLA offset (dB) and the half-width of the '
             'acceptance band (dB), per window W (slots) and false-alarm rate alpha.')
    for k, cal in res['calibration'].items():
        L.append(f'{k:22s} '+'  '.join(
            f"W{w}: m {v['median']:6.2f} q1% {v['q0.01']:5.2f} q5% {v['q0.05']:5.2f}"
            for w, v in cal.items()))
    L.append('\nRuns (N = 16, one attacker, OLLA). gain = attacker throughput change; '
             'maxLoss = worst-hit legitimate user; harmed = users losing >= 5%; '
             'Pd = detection probability per window at alpha = 1% (and 5%); '
             'FA = false-alarm rate among legitimate users of the attacked system, '
             'W = 200, alpha = 1%.')
    L.append(f"{'het':>3s} {'sched':7s} {'policy':6s} {'bias':>5s} {'attacker':8s} "
             f"{'gain%':>7s} {'maxLoss%':>8s} {'harmed':>6s} {'attOff':>6s} "
             f"{'Pd50':>6s} {'Pd200':>6s} {'Pd1000':>6s} {'Pd200@5%':>8s} {'FA200':>6s}")
    for k, v in res['runs'].items():
        het, sched, pol, b, kind = k.split('|')
        L.append(f"{het:>3s} {sched:7s} {pol:6s} {b:>5s} {kind:8s} "
                 f"{100*v['attacker_gain']:7.1f} {100*v['max_loss']:8.1f} "
                 f"{v['harmed_users']:6.2f} {v['attacker_offset_w1000_mean_db']:6.2f} "
                 f"{100*v['W50|a0.01']['pd']:6.1f} {100*v['W200|a0.01']['pd']:6.1f} "
                 f"{100*v['W1000|a0.01']['pd']:6.1f} {100*v['W200|a0.05']['pd']:8.1f} "
                 f"{100*v['W200|a0.01']['fa_attacked']:6.2f}")
    L.append('\nControls. masked_truthful = masking attacker with a truthful report; '
             'no_olla = fixed back-off for everyone, attacker under-reports by b dB.')
    for k, v in res['controls'].items():
        L.append(f"{k:32s} gain {100*v['attacker_gain']:6.1f}%  maxLoss "
                 f"{100*v['max_loss']:5.2f}%  attBLER {100*v['bler_attacker']:5.1f}%")
    return '\n'.join(L)


if __name__ == '__main__':
    sys.exit(main())
