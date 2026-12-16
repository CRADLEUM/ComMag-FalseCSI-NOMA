#!/usr/bin/env python3
"""OLLA in OMA vs. NOMA: does link adaptation neutralise a false report? (Sec. IV-C, Fig. 3c)

Park, Yi, Kim, "Revisiting
security of proportional fair scheduler in wireless cellular networks,"
Comput. Netw. 75 (2014) found that in single-user (OMA) PF scheduling with
OLLA, CQI inflation gives the liar no gain. C2 (multiuser_study.py, the
multi-user study) found that
in NOMA, OLLA turns a costly lie into a profitable one. This script puts both
in one model, so the contrast does not rest on two papers' different setups.

Model: exactly the multi-user model of multiuser_study.py (imported, not
copied: channels, positions, report error, schedulers, OLLA steps, truthful
twin, metrics), N = 16 users, persistent bias b dB on one attacker's reports.
Three access variants share every random draw:
  'noma'       the C2 model (pairing, SIC role and power split from the raw
               reports; OLLA corrects the rates only). Reproduces C2 exactly
               (checked in validate()).
  'oma'        matched OMA: the same scheduler decides who is served and who
               shares a resource block; the two users of a block split it
               half and half in time, each at rate
               0.5*log2(1 + report*offset*SNR), decoded if
               0.5*log2(1 + actual*SNR) reaches it. No interference, no SIC.
  'noma_corr'  NOMA in which the BS applies each user's OLLA offset to its
               reported gain before every allocation decision (pairing, SIC
               role, power split), not only to the rate. Tests the
               rate-only OLLA assumption of the C2 model.
Modes: 'la' (fixed back-off for 10% BLER, no OLLA) and 'olla', as in C2.

Metric: the attacker's throughput change against its own truthful twin
(same user, same channels). With statistically identical users this is Park's
"price of fabrication" (liar's / honest user's throughput) minus one, without
the position bias of comparing two different users.

Run: python3 oma_olla_study.py   (about 15 minutes). Outputs next to this
file: results_oma_olla.json, results_oma_olla.txt.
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
ACCESS = ('oma', 'noma', 'noma_corr')
SCHEDS = ('repair', 'static', 'pf')
BIASES = (-12., -9., -6., -3., 3., 6.)
OMA_FRAC = .5


def arm_step_x(arm, gh, g, t, sched, mode, policy, access):
    """mu.arm_step generalised to the three access variants.

    With access == 'noma' the computation is that of mu.arm_step, line for
    line (checked in validate())."""
    d, n = gh.shape
    tk = lambda x, ix: np.take_along_axis(x, ix, 1)
    ga = gh*mu.undb(arm.off) if access == 'noma_corr' else gh   # gains the allocator sees
    if sched == 'static':
        if t < mu.WARMUP:
            arm.hist += ga
        if arm.pairs is None or t == mu.WARMUP-1:
            order = np.argsort(-arm.hist, axis=1)
            arm.pairs = (order[:, :n//2], order[:, ::-1][:, :n//2])
        A, B = arm.pairs
    else:
        k = n if sched == 'repair' else n//2
        key = ga
        if sched == 'pf':
            metric = np.log2(1+gh*mu.undb(arm.off)*mu.RHO)/arm.tbar
            sel = np.zeros((d, n), bool)
            np.put_along_axis(sel, np.argsort(-metric, axis=1)[:, :k], True, 1)
            key = np.where(sel, ga, -np.inf)
        order = np.argsort(-key, axis=1)[:, :k]
        A, B = order[:, :k//2], order[:, ::-1][:, :k//2]
    if access == 'oma':
        r = np.zeros((d, n)); ok = np.zeros((d, n), bool); sch = np.zeros((d, n), bool)
        for ix in (A, B):
            rr = OMA_FRAC*np.log2(1+tk(gh, ix)*mu.undb(tk(arm.off, ix))*mu.RHO)
            oo = OMA_FRAC*np.log2(1+tk(g, ix)*mu.RHO) >= rr-mu.TOL
            np.put_along_axis(r, ix, rr, 1)
            np.put_along_axis(ok, ix, oo, 1)
            np.put_along_axis(sch, ix, True, 1)
    else:
        sA = tk(ga, A) >= tk(ga, B)
        S, Dd = np.where(sA, A, B), np.where(sA, B, A)
        if access == 'noma':
            args = (tk(gh, S), tk(gh, Dd), tk(arm.off, S), tk(arm.off, Dd))
        else:      # offsets already applied to the gains the allocator sees
            z = np.zeros(S.shape)
            args = (tk(ga, S), tk(ga, Dd), z, z)
        a, r_s, r_d, ok_s, ok_d = mu.pair_decision(*args, tk(g, S), tk(g, Dd), policy)
        r = np.zeros((d, n)); ok = np.zeros((d, n), bool); sch = np.zeros((d, n), bool)
        for ix, rr, oo in ((S, r_s, ok_s), (Dd, r_d, ok_d)):
            np.put_along_axis(r, ix, rr, 1)
            np.put_along_axis(ok, ix, oo, 1)
            np.put_along_axis(sch, ix, True, 1)
    got = r*ok
    if mode == 'olla':
        arm.off = np.where(sch, np.clip(np.where(ok, arm.off+mu.STEP_UP, arm.off-mu.STEP_DOWN),
                                        *mu.OFFSET_LIM), arm.off)
    arm.tbar = (1-1/mu.PF_TAU)*arm.tbar+got/mu.PF_TAU
    if t >= mu.WARMUP:
        arm.thr += got
        arm.fails += sch & ~ok
        arm.sched += sch
        arm.offsum += arm.off
    return got


def simulate_x(sched, mode, policy, bias_db, access, n=N, d=D, seed=mu.SEED):
    """mu.simulate(target=None, corr=0, n_att=1) with the access variant.

    Consumes the random stream exactly as mu.simulate does."""
    rng = np.random.default_rng(seed)
    lam = mu.positions(rng, d, n)
    att = np.argsort(rng.random((d, n)), axis=1)[:, :1]
    is_att = np.zeros((d, n), bool)
    np.put_along_axis(is_att, att, True, 1)
    rng.random((d, n))                       # victim draw in mu.simulate (unused here)
    arms = [mu.Arm(d, n), mu.Arm(d, n)]
    for t in range(mu.WARMUP+mu.T_MEAS):
        g = lam*rng.exponential(size=(d, n))
        base = g*mu.undb(rng.normal(0., mu.SIGMA_DB, size=(d, n)))
        gh = np.where(is_att, base*mu.undb(bias_db), base)
        arm_step_x(arms[0], base, g, t, sched, mode, policy, access)
        arm_step_x(arms[1], gh, g, t, sched, mode, policy, access)
    tru, atk = arms
    return {'thr': (tru.thr/mu.T_MEAS, atk.thr/mu.T_MEAS),
            'bler': (tru.fails/np.maximum(tru.sched, 1), atk.fails/np.maximum(atk.sched, 1)),
            'offset': (tru.offsum/mu.T_MEAS, atk.offsum/mu.T_MEAS),
            'is_att': is_att}


def summarize_x(s):
    is_att = s['is_att']
    legit = ~is_att
    t0, t1 = s['thr']
    eps = 1e-12
    gain = (t1*is_att).sum(1)/np.maximum((t0*is_att).sum(1), eps)-1
    loss = np.where(legit, 1-t1/np.maximum(t0, eps), np.nan)
    tot = (t1*legit).sum(1)/np.maximum((t0*legit).sum(1), eps)-1
    o0, o1 = s['offset']
    d = len(gain)
    return {'attacker_gain': float(gain.mean()),
            'attacker_gain_se': float(gain.std(ddof=1)/np.sqrt(d)),
            'attacker_gain_pos_frac': float((gain > 0).mean()),
            'max_loss': float(np.nanmax(loss, axis=1).mean()),
            'max_loss_se': float(np.nanmax(loss, axis=1).std(ddof=1)/np.sqrt(d)),
            'harmed_users': float((loss >= mu.HARM).sum(1).mean()),
            'legit_total_change': float(tot.mean()),
            'offset_attacker_db': float(o1[is_att].mean()),
            'offset_legit_db': float(o1[legit].mean()),
            'sum_thr_truthful': float(t0.sum(1).mean()),
            'attacker_thr_truthful': float((t0*is_att).sum(1).mean())}


def validate():
    msgs = []
    # (1) access='noma' reproduces mu.simulate exactly (every scheduler, both modes).
    for sched in SCHEDS:
        for mode in ('la', 'olla'):
            a = mu.simulate(8, sched, mode, 'ftpa', bias_db=-6., d=6)
            b = simulate_x(sched, mode, 'ftpa', -6., 'noma', n=8, d=6)
            for k in ('thr', 'bler', 'offset'):
                assert all(np.array_equal(x, y) for x, y in zip(a[k], b[k])), (sched, mode, k)
    msgs.append("access='noma' reproduces multiuser_study.simulate bit for bit "
                "(3 schedulers x 2 modes)")
    # (2) With truthful reports, OMA honest users settle at the 10% BLER target under OLLA.
    s = simulate_x('repair', 'olla', 'ftpa', 0., 'oma', d=20)
    b = float(s['bler'][0].mean())
    assert abs(b-mu.BLER) < .01, b
    msgs.append(f'OMA with OLLA: honest BLER {100*b:.1f}% (target 10%)')
    # (3) noma_corr with zero offsets and exact reports equals noma (same decisions).
    arm1, arm2 = mu.Arm(4, 8), mu.Arm(4, 8)
    arm1.off[:] = 0.; arm2.off[:] = 0.
    rg = np.random.default_rng(5)
    g = rg.exponential(size=(4, 8))
    for sched in ('repair', 'pf'):
        x = arm_step_x(arm1, g, g, mu.WARMUP, sched, 'la', 'ftpa', 'noma')
        y = arm_step_x(arm2, g, g, mu.WARMUP, sched, 'la', 'ftpa', 'noma_corr')
        assert np.allclose(x, y), sched
    msgs.append("access='noma_corr' equals 'noma' when every offset is zero")
    return msgs


def check_claims(res):
    """Assert the statements reported in the article."""
    ok = []
    R = res['runs']
    g = lambda a, p, m, s, b: R[f'{a}|{p}|{m}|{s}|{b:+.0f}']
    # OMA: with OLLA no lie pays beyond noise, in any scheduler.
    worst = max(g('oma', 'ftpa', 'olla', s, b)['attacker_gain'] for s in SCHEDS for b in BIASES)
    ok.append(f'OMA + OLLA: largest attacker gain over all schedulers and biases {100*worst:+.1f}%')
    for s in SCHEDS:
        for b in BIASES:
            v = g('oma', 'ftpa', 'olla', s, b)
            assert v['attacker_gain'] < 2*v['attacker_gain_se']+.01, (s, b, v['attacker_gain'])
    ok.append('OMA + OLLA: no bias gives the attacker a gain beyond 2 SE + 1% (all schedulers)')
    # NOMA: the C2 headline gains are reproduced.
    for p, b in (('ftpa', -12), ('fixed', 6)):
        for s in ('repair', 'static'):
            v = g('noma', p, 'olla', s, b)
            assert v['attacker_gain'] > 2*v['attacker_gain_se'], (p, b, s)
    ok.append('NOMA + OLLA: FTPA -12 dB and fixed +6 dB pay (re-pairing and static, > 2 SE), as in C2')
    return ok


def main():
    meta = {'seed': mu.SEED, 'python': platform.python_version(), 'numpy': np.__version__,
            'n': N, 'drops': D, 'oma_time_fraction': OMA_FRAC, 'biases_db': BIASES,
            'model': 'multiuser_study.py (imported)'}
    res = {'meta': meta, 'validation': validate(), 'runs': {}}
    print('\n'.join(res['validation']), flush=True)
    for a in ACCESS:
        for p in (('ftpa',) if a == 'oma' else ('ftpa', 'fixed')):
            for m in ('la', 'olla'):
                for s in SCHEDS:
                    for b in BIASES:
                        res['runs'][f'{a}|{p}|{m}|{s}|{b:+.0f}'] = \
                            summarize_x(simulate_x(s, m, p, b, a))
            print(f'{a} {p} done', flush=True)
    res['claims'] = check_claims(res)
    (HERE/'results_oma_olla.json').write_text(json.dumps(res, indent=1))
    text = report(res)
    (HERE/'results_oma_olla.txt').write_text(text+'\n')
    print(text)
    print('\nClaims:\n'+'\n'.join(' - '+c for c in res['claims']))


def report(res):
    L = ['Validation:']+[' - '+m for m in res['validation']]
    L.append(f'\nAttacker throughput change vs. its truthful twin (%), N = {N}, {D} drops, '
             'one attacker with a persistent bias. OMA power policy is irrelevant (listed as ftpa). '
             'worst = worst-hit legitimate user loss (%); off = attacker OLLA offset (dB).')
    L.append(f"{'access':9s} {'policy':6s} {'mode':4s} {'sched':6s} {'bias':>4s} {'attGain%':>8s} "
             f"{'+-SE':>5s} {'>0%':>4s} {'worst%':>6s} {'harmed':>6s} {'legTot%':>7s} {'off':>6s}")
    for k, v in res['runs'].items():
        a, p, m, s, b = k.split('|')
        L.append(f"{a:9s} {p:6s} {m:4s} {s:6s} {b:>4s} {100*v['attacker_gain']:8.1f} "
                 f"{100*v['attacker_gain_se']:5.1f} {100*v['attacker_gain_pos_frac']:4.0f} "
                 f"{100*v['max_loss']:6.1f} {v['harmed_users']:6.2f} "
                 f"{100*v['legit_total_change']:7.2f} {v['offset_attacker_db']:6.2f}")
    return '\n'.join(L)


if __name__ == '__main__':
    sys.exit(main())
