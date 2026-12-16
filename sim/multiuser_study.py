#!/usr/bin/env python3
"""Multi-user false-CSI study with link adaptation (Sections IV-B, IV-C; Fig. 3b-c).

How often a legitimate user is co-scheduled with an attacker, the damage when
it is, how many users one attacker affects and how unevenly, targeting a
chosen victim, scaling with N and with colluders, scheduler-dependent effects,
and the effect of HARQ acknowledgments and outer-loop link adaptation (OLLA),
including whether OLLA makes selfish under-reporting profitable. Labelled C2
in the code; C1 is the two-user study of six_case_study.py.

Physical layer (as in six_case_study.py and the workshop simulator [15]): downlink
two-user NOMA per resource block (RB); the base station (BS) takes every
decision from the reported gains (pairing, SIC role, power split, rates);
decoding is judged on the actual SINR with residual SIC factor EPS.

Part A, two-user six-case study with link adaptation (extends C1):
  devices at 30 m and 90 m, Rayleigh block fading per slot, far-device SNR
  25 dB. Each device reports its gain with an honest log-normal error of
  SIGMA_DB. The attacker applies the C1 case rule (A/B/C, informed of its
  partner's actual gain) in every slot where the near device is the stronger
  one and reports honestly otherwise. Link adaptation:
    'ideal' no report error, rates from the reports as in C1 (validation);
    'la'    fixed back-off calibrated for a 10% block error rate (BLER);
    'olla'  the back-off is adapted per user from its ACK/NACKs
            (+STEP_UP dB per ACK, -STEP_DOWN dB per NACK, 10% BLER target).
  OLLA corrects the rate only; the SIC role and the power split are still set
  from the raw reports. The direct-role rate is capped by what the SIC-role
  partner is predicted to decode (its report and offset).

Part B, multi-user study:
  N users dropped uniformly in an annulus 20-150 m around the BS, i.i.d.
  Rayleigh fading per slot, same SNR scaling and report error as Part A.
  Attackers bias their reports by b dB in every slot (persistent), or target a
  chosen victim (see simulate()). Schedulers:
    'static' pairs formed once, from the mean reports over the warm-up,
             strongest with weakest; N = 2M, every user served every slot;
    'repair' pairs re-formed every slot from the reports, strongest with
             weakest; N = 2M;
    'pf'     proportional fair: the N/2 users with the largest
             (offset-corrected reported rate)/(average throughput) are served
             on M = N/4 RBs, paired strongest with weakest.
  Every configuration runs a truthful twin in lockstep (identical channels,
  report errors and positions), so the damage to each legitimate user,
  including in the slots it shares with an attacker, is measured exactly.

Run: python3 multiuser_study.py   (a few minutes). Outputs next to this file:
results_multiuser.json, results_multiuser.txt.
"""
from pathlib import Path
import json
import platform
import sys
import warnings
import numpy as np

warnings.filterwarnings('ignore', 'Mean of empty slice')

HERE = Path(__file__).resolve().parent
SEED = 20261204
ETA = 3.
RHO = 10**2.5*90.**ETA           # 25 dB average SNR at 90 m (as in C1)
EPS = .01
MU = .6
FTPA_CLIP = (.55, .95)
ALPHA_FIXED = .25
SIGMA_DB = 1.                     # honest report error (dB)
BLER = .1
BACKOFF_DB = -1.2816*SIGMA_DB     # 10% quantile: static back-off for 10% BLER
STEP_DOWN = .5
STEP_UP = STEP_DOWN*BLER/(1-BLER)
OFFSET_LIM = (-30., 30.)
WARMUP = 500                      # slots before measurement (pairing, OLLA, PF)
T_MEAS = 2000
PF_TAU = 100.
HARM = .05                        # harmed/helped: >= 5% throughput change
HORIZONS = (10, 100, 1000, T_MEAS)
TOL = 1e-9
R_IN, R_OUT = 20., 150.           # Part B annulus
DIST2 = np.array([30., 90.])      # Part A geometry (near, far)
GAP_B_DB, GAP_C_DB = .5, 3.
CASES = ['1A', '1B', '1C', '2A', '2B', '2C']
# C1 reference values (results_six_case.json, low point, rates from reports):
# (policy, case) -> (victim, attacker) throughput change in %.
C1_REF = {('fixed', '1B'): (0.0, -17.0845108104409),
          ('ftpa', '1B'): (-60.597934529761844, 34.64662495971391),
          ('fixed', '1C'): (112.16346385580339, -62.35178467879404),
          ('ftpa', '1C'): (71.91101612780206, -67.14934317997871),
          ('fixed', '2C'): (-60.31997086084409, -100.0),
          ('ftpa', '2C'): (-65.7069993199778, -100.0),
          ('ftpa', '2A'): (32.017804573379664, -100.0)}


def undb(x):
    return 10**(np.asarray(x, float)/10)


# ------------------------------------------------------------ pair level
def ftpa_alpha_s(hs, hd):
    return 1-np.clip(1/(1+(hd/hs)**MU), *FTPA_CLIP)


def pair_decision(gs_hat, gd_hat, os_db, od_db, gs, gd, policy):
    """Pair-level decision from reports + offsets, decoding on actual gains.

    The SIC role holder (index s) is the larger report. Returns
    (alpha_s, R_s, R_d, ok_s, ok_d).
    """
    a = ftpa_alpha_s(gs_hat, gd_hat) if policy == 'ftpa' else \
        np.full_like(gs_hat, ALPHA_FIXED)
    ad = 1-a
    xs = gs_hat*undb(os_db)*RHO
    xd = gd_hat*undb(od_db)*RHO
    r_d = np.log2(1+ad*xd/(a*xd+1))
    r_d = np.minimum(r_d, np.log2(1+ad*xs/(a*xs+1)))   # partner must decode it
    r_s = np.log2(1+a*xs/(EPS*ad*xs+1))
    ys, yd = gs*RHO, gd*RHO
    cross = np.log2(1+ad*ys/(a*ys+1)) >= r_d-TOL
    own_s = np.log2(1+a*ys/(EPS*ad*ys+1)) >= r_s-TOL
    ok_d = np.log2(1+ad*yd/(a*yd+1)) >= r_d-TOL
    return a, r_s, r_d, cross & own_s, ok_d


def case_report(g, case):
    """C1 case rules (informed attacker). g: (..., 2) actual gains near, far.

    Returns (attacker index, attacker report)."""
    gn, gf = g[..., 0], g[..., 1]
    rules = {'1A': lambda: np.sqrt(gn*gf),
             '1B': lambda: np.minimum(gn, gf*undb(GAP_B_DB)),
             '1C': lambda: gf/undb(GAP_C_DB),
             '2A': lambda: np.sqrt(gn*gf),
             '2B': lambda: np.maximum(gf, gn/undb(GAP_B_DB)),
             '2C': lambda: gn*undb(GAP_C_DB)}
    return (0 if case[0] == '1' else 1), rules[case]()


def two_user_slot(gh, off, g, policy):
    """One slot for (D, 2) pairs. Returns rate, ok (D, 2) per device."""
    near_s = gh[:, 0] >= gh[:, 1]
    sel = lambda x: (np.where(near_s, x[:, 0], x[:, 1]), np.where(near_s, x[:, 1], x[:, 0]))
    (hs, hd), (os_, od), (gs, gd) = sel(gh), sel(off), sel(g)
    a, r_s, r_d, ok_s, ok_d = pair_decision(hs, hd, os_, od, gs, gd, policy)
    R = np.column_stack((np.where(near_s, r_s, r_d), np.where(near_s, r_d, r_s)))
    ok = np.column_stack((np.where(near_s, ok_s, ok_d), np.where(near_s, ok_d, ok_s)))
    return R, ok


def two_user(case, policy, mode, d=4000, seed=SEED):
    """Part A: one case under link adaptation; truthful twin in lockstep."""
    rng = np.random.default_rng(seed)
    sigma = 0. if mode == 'ideal' else SIGMA_DB
    off0 = 0. if mode == 'ideal' else BACKOFF_DB
    off = [np.full((d, 2), off0), np.full((d, 2), off0)]    # truthful, attack
    thr = [np.zeros((d, 2)), np.zeros((d, 2))]
    fail = [np.zeros((d, 2)), np.zeros((d, 2))]
    offs = [np.zeros((d, 2)), np.zeros((d, 2))]
    roles = np.zeros(d)
    ia, iv = (0, 1) if case[0] == '1' else (1, 0)
    for t in range(WARMUP+T_MEAS):
        g = rng.exponential(size=(d, 2))/DIST2**ETA
        base = g*undb(rng.normal(0., sigma, size=(d, 2)))
        _, rep = case_report(g, case)
        gh_a = base.copy()
        active = g[:, 0] >= g[:, 1]
        gh_a[:, ia] = np.where(active, rep, base[:, ia])
        for k, gh in enumerate((base, gh_a)):
            R, ok = two_user_slot(gh, off[k], g, policy)
            if mode == 'olla':
                off[k] = np.clip(np.where(ok, off[k]+STEP_UP, off[k]-STEP_DOWN), *OFFSET_LIM)
            if t >= WARMUP:
                thr[k] += R*ok
                fail[k] += ~ok
                offs[k] += off[k]
        if t >= WARMUP:
            roles += (gh_a[:, 0] >= gh_a[:, 1]) != (base[:, 0] >= base[:, 1])
    T = T_MEAS
    ch = lambda i: 100*(thr[1][:, i].sum()/thr[0][:, i].sum()-1)
    return {'victim_thr_change_pct': float(ch(iv)), 'attacker_thr_change_pct': float(ch(ia)),
            'victim_bler_truthful': float(fail[0][:, iv].mean()/T),
            'victim_bler': float(fail[1][:, iv].mean()/T),
            'attacker_bler': float(fail[1][:, ia].mean()/T),
            'attacker_offset_db': float(offs[1][:, ia].mean()/T),
            'attacker_offset_truthful_db': float(offs[0][:, ia].mean()/T),
            'victim_offset_db': float(offs[1][:, iv].mean()/T),
            'victim_offset_truthful_db': float(offs[0][:, iv].mean()/T),
            'victim_thr_truthful': float(thr[0][:, iv].mean()/T),
            'attacker_thr_truthful': float(thr[0][:, ia].mean()/T),
            'order_reversed_frac': float(roles.mean()/T)}


# ----------------------------------------------------------- multi-user
def positions(rng, d, n):
    r = np.sqrt(rng.uniform(R_IN**2, R_OUT**2, size=(d, n)))
    return r**-ETA


def mirror_report(others, j_v, n):
    """Report that places the attacker at the mirror rank of victim v.

    others: (D, n-1) values of the other users; j_v: (D,) column of v in
    'others'. Strongest-weakest pairing pairs rank k with rank n-1-k.
    """
    s = -np.sort(-others, axis=1)                  # descending
    rank_v = (others > np.take_along_axis(others, j_v[:, None], 1)).sum(1)
    upper = rank_v < (n-1)/2
    p = np.where(upper, n-1-rank_v, n-2-rank_v)    # attacker's target position
    rows = np.arange(len(others))
    above = np.where(p > 0, s[rows, np.clip(p-1, 0, n-2)], s[:, 0]*4)
    below = np.where(p < n-1, s[rows, np.clip(p, 0, n-2)], s[:, -1]/4)
    return np.sqrt(above*below)


class Arm:
    """State and accumulators of one system (truthful or attacked)."""

    def __init__(self, d, n):
        self.off = np.full((d, n), BACKOFF_DB)
        self.tbar = np.full((d, n), 1e-3)
        self.hist = np.zeros((d, n))
        self.pairs = None
        self.thr = np.zeros((d, n))
        self.fails = np.zeros((d, n))
        self.sched = np.zeros((d, n))
        self.offsum = np.zeros((d, n))


def arm_step(arm, gh, g, t, sched, mode, policy):
    d, n = gh.shape
    tk = lambda x, ix: np.take_along_axis(x, ix, 1)
    if sched == 'static':
        if t < WARMUP:
            arm.hist += gh
        if arm.pairs is None or t == WARMUP-1:
            order = np.argsort(-arm.hist, axis=1)
            arm.pairs = (order[:, :n//2], order[:, ::-1][:, :n//2])
        A, B = arm.pairs
    else:
        k = n if sched == 'repair' else n//2
        key = gh
        if sched == 'pf':
            metric = np.log2(1+gh*undb(arm.off)*RHO)/arm.tbar
            sel = np.zeros((d, n), bool)
            np.put_along_axis(sel, np.argsort(-metric, axis=1)[:, :k], True, 1)
            key = np.where(sel, gh, -np.inf)
        order = np.argsort(-key, axis=1)[:, :k]
        A, B = order[:, :k//2], order[:, ::-1][:, :k//2]
    sA = tk(gh, A) >= tk(gh, B)
    S, D = np.where(sA, A, B), np.where(sA, B, A)
    a, r_s, r_d, ok_s, ok_d = pair_decision(tk(gh, S), tk(gh, D), tk(arm.off, S),
                                            tk(arm.off, D), tk(g, S), tk(g, D), policy)
    r = np.zeros((d, n)); ok = np.zeros((d, n), bool); sch = np.zeros((d, n), bool)
    partner = np.full((d, n), -1)
    for ix, rr, oo, pp in ((S, r_s, ok_s, D), (D, r_d, ok_d, S)):
        np.put_along_axis(r, ix, rr, 1)
        np.put_along_axis(ok, ix, oo, 1)
        np.put_along_axis(sch, ix, True, 1)
        np.put_along_axis(partner, ix, pp, 1)
    got = r*ok
    if mode == 'olla':
        arm.off = np.where(sch, np.clip(np.where(ok, arm.off+STEP_UP, arm.off-STEP_DOWN),
                                        *OFFSET_LIM), arm.off)
    arm.tbar = (1-1/PF_TAU)*arm.tbar+got/PF_TAU
    if t >= WARMUP:
        arm.thr += got
        arm.fails += sch & ~ok
        arm.sched += sch
        arm.offsum += arm.off
    return got, partner


def simulate(n, sched='repair', mode='olla', policy='ftpa', n_att=1, bias_db=-6.,
             target=None, d=100, seed=SEED, corr=0.):
    """One configuration over d drops, attacked system and truthful twin.

    target: None (every attacker biases its report by bias_db), 'mean' (one
    attacker reports a constant gain placing it at the mirror rank of a chosen
    victim, computed from the users' mean gains: long-term knowledge only), or
    'oracle' (every slot, it reports the value that pairs it with the victim,
    knowing all current reports).
    corr: slot-to-slot correlation of the complex channel coefficients
    (Gauss-Markov, Rayleigh marginal); 0 = i.i.d. block fading.
    """
    rng = np.random.default_rng(seed)
    lam = positions(rng, d, n)
    att = np.argsort(rng.random((d, n)), axis=1)[:, :n_att]
    is_att = np.zeros((d, n), bool)
    np.put_along_axis(is_att, att, True, 1)
    legit = ~is_att
    vic = np.argsort(np.where(is_att, 2., rng.random((d, n))), axis=1)[:, 0]
    rows = np.arange(d)
    a0 = att[:, 0]
    if target is not None:
        cols = np.arange(n)[None, :]
        idx = np.argsort(cols == a0[:, None], axis=1, kind='stable')[:, :n-1]
        j_v = (idx == vic[:, None]).argmax(1)
        mean_rep = mirror_report(np.take_along_axis(lam, idx, 1), j_v, n)
    arms = [Arm(d, n), Arm(d, n)]
    cond = np.zeros((2, d, n))                   # throughput in co-scheduled slots
    with_att = np.zeros((d, n))
    first = np.full((d, n), np.inf)
    paired_v = np.zeros(d)
    cn = lambda: (rng.normal(size=(d, n))+1j*rng.normal(size=(d, n)))/np.sqrt(2)
    h = cn() if corr else None
    for t in range(WARMUP+T_MEAS):
        if corr:
            h = corr*h+np.sqrt(1-corr**2)*cn()
            g = lam*np.abs(h)**2
        else:
            g = lam*rng.exponential(size=(d, n))
        base = g*undb(rng.normal(0., SIGMA_DB, size=(d, n)))
        gh = base.copy()
        if target is None:
            gh = np.where(is_att, gh*undb(bias_db), gh)
        elif target == 'mean':
            gh[rows, a0] = mean_rep
        else:
            gh[rows, a0] = mirror_report(np.take_along_axis(base, idx, 1), j_v, n)
        got_t, _ = arm_step(arms[0], base, g, t, sched, mode, policy)
        got_a, partner = arm_step(arms[1], gh, g, t, sched, mode, policy)
        if t >= WARMUP:
            p_att = np.take_along_axis(is_att, np.maximum(partner, 0), 1) & (partner >= 0)
            m = p_att & legit
            cond[0] += got_t*m
            cond[1] += got_a*m
            with_att += m
            first = np.where(m & np.isinf(first), t-WARMUP+1, first)
            paired_v += partner[rows, a0] == vic
    tru, atk = arms
    return {'thr': (tru.thr/T_MEAS, atk.thr/T_MEAS),
            'bler': (tru.fails/np.maximum(tru.sched, 1), atk.fails/np.maximum(atk.sched, 1)),
            'offset': (tru.offsum/T_MEAS, atk.offsum/T_MEAS),
            'cond': cond, 'with_att': with_att/T_MEAS, 'first': first,
            'is_att': is_att, 'vic': vic, 'paired_v': paired_v/T_MEAS}


def summarize(s):
    """Per-drop summaries, averaged over drops."""
    is_att = s['is_att']
    legit = ~is_att
    d = len(legit)
    t0, t1 = s['thr']
    eps = 1e-12
    loss = np.where(legit, 1-t1/np.maximum(t0, eps), np.nan)      # >0 = loss
    absloss = np.where(legit, np.maximum(t0-t1, 0), 0.)
    harmed = (loss >= HARM).sum(1)
    helped = (loss <= -HARM).sum(1)
    sumabs = absloss.sum(1)
    top1 = np.where(sumabs > 0, absloss.max(1)/np.maximum(sumabs, eps), np.nan)
    c0, c1 = s['cond'][0].sum(1), s['cond'][1].sum(1)
    cond_loss = np.where(c0 > 0, 1-c1/np.maximum(c0, eps), np.nan)
    gain = (t1*is_att).sum(1)/np.maximum((t0*is_att).sum(1), eps)-1
    tot = (t1*legit).sum(1)/np.maximum((t0*legit).sum(1), eps)-1
    b0, b1 = s['bler']
    bler_inc = np.where(legit, b1-b0, np.nan)
    o0, o1 = s['offset']
    vic = s['vic']
    vloss = 1-t1[np.arange(d), vic]/np.maximum(t0[np.arange(d), vic], eps)
    srt = -np.sort(-np.where(legit, loss, -np.inf), axis=1)[:, :8]
    return {
        'n_legit': float(legit.sum(1).mean()),
        'harmed_users': float(harmed.mean()),
        'helped_users': float(helped.mean()),
        'exposed_by_T': {str(T): float(((s['first'] <= T) & legit).sum(1).mean())
                         for T in HORIZONS},
        'max_loss': float(np.nanmax(loss, axis=1).mean()),
        'max_loss_p90': float(np.percentile(np.nanmax(loss, axis=1), 90)),
        'max_loss_se': float(np.nanmax(loss, axis=1).std(ddof=1)/np.sqrt(d)),
        'top1_share_of_loss': float(np.nanmean(top1)),
        'co_sched_frac_mean': float((s['with_att']*legit).sum()/legit.sum()),
        'co_sched_frac_max': float(np.where(legit, s['with_att'], 0).max(1).mean()),
        'cond_loss': float(np.nanmean(cond_loss)),
        'legit_total_change': float(tot.mean()),
        'attacker_gain': float(gain.mean()),
        'attacker_gain_median': float(np.median(gain)),
        'attacker_gain_se': float(gain.std(ddof=1)/np.sqrt(d)),
        'attacker_gain_pos_frac': float((gain > 0).mean()),
        'bler_legit_truthful': float(np.nanmean(np.where(legit, b0, np.nan))),
        'bler_legit': float(np.nanmean(np.where(legit, b1, np.nan))),
        'bler_inc_max': float(np.nanmax(bler_inc, axis=1).mean()),
        'bler_attacker': float(b1[is_att].mean()),
        'offset_attacker_db': float(o1[is_att].mean()),
        'offset_attacker_truthful_db': float(o0[is_att].mean()),
        'offset_legit_db': float(o1[legit].mean()),
        'paired_with_victim': float(s['paired_v'].mean()),
        'victim_loss': float(vloss.mean()),
        'sorted_loss': np.nanmean(np.where(np.isfinite(srt), srt, np.nan), axis=0).tolist(),
    }


def run(n, sched, mode='olla', policy='ftpa', **kw):
    return summarize(simulate(n, sched, mode, policy, **kw))


# ---------------------------------------------------------- validation
def validate():
    msgs = []
    # (1) Part A with ideal reports reproduces C1 (same draws, same conditioning).
    rng = np.random.default_rng(20261007)
    g = rng.exponential(size=(200_000, 2))/DIST2**ETA
    cnd = g[:, 0] >= g[:, 1]
    zero = np.zeros_like(g)
    for (pol, case), (v_ref, a_ref) in C1_REF.items():
        ia, rep = case_report(g, case)
        iv = 1-ia
        gh = g.copy(); gh[:, ia] = rep
        R0, ok0 = two_user_slot(g, zero, g, pol)
        R1, ok1 = two_user_slot(gh, zero, g, pol)
        th0, th1 = (R0*ok0)[cnd], (R1*ok1)[cnd]
        v = 100*(th1[:, iv].mean()/th0[:, iv].mean()-1)
        a = 100*(th1[:, ia].mean()/th0[:, ia].mean()-1)
        assert ok0.all(), 'truthful users must never fail with ideal reports'
        assert abs(v-v_ref) < 1e-6 and abs(a-a_ref) < 1e-6, (pol, case, v, a)
    msgs.append('ideal two-user model reproduces the C1 throughput changes '
                '(7 policy/case pairs, to 1e-6 percentage points)')
    # (2) Static back-off gives 10% BLER for an honest user.
    e = np.random.default_rng(2).normal(0, SIGMA_DB, 400_000)
    assert abs(((e+BACKOFF_DB) > 0).mean()-BLER) < .003
    msgs.append(f'static back-off {BACKOFF_DB:.2f} dB gives 10% BLER for an honest user')
    # (3) Mirror report pairs attacker and victim under strongest-weakest pairing.
    rng = np.random.default_rng(3)
    for n in (4, 8, 16, 64):
        oth = rng.exponential(size=(500, n-1))
        j_v = rng.integers(0, n-1, 500)
        rep = mirror_report(oth, j_v, n)
        allv = np.column_stack((oth, rep))
        order = np.argsort(-allv, axis=1)
        pos = lambda c: (order == c).argmax(1)
        pv = np.array([(order[i] == j_v[i]).argmax() for i in range(500)])
        assert (pos(n-1) == n-1-pv).all()
    msgs.append('mirror report pairs the attacker with the chosen victim (N = 4..64)')
    # (4) Truthful twin is unaffected by the attack settings (common random numbers).
    s1 = simulate(8, 'repair', 'olla', 'ftpa', d=8, bias_db=-6.)
    s2 = simulate(8, 'repair', 'olla', 'ftpa', d=8, bias_db=+6.)
    assert np.array_equal(s1['thr'][0], s2['thr'][0])
    msgs.append('truthful twin identical across attack settings (common random numbers)')
    return msgs


# ---------------------------------------------------------------- main
def main():
    meta = {'seed': SEED, 'python': platform.python_version(), 'numpy': np.__version__,
            'annulus_m': [R_IN, R_OUT], 'two_user_dist_m': DIST2.tolist(), 'eta': ETA,
            'snr_at_90m_db': 25., 'eps': EPS, 'mu': MU, 'ftpa_clip': FTPA_CLIP,
            'alpha_fixed': ALPHA_FIXED, 'sigma_db': SIGMA_DB, 'bler_target': BLER,
            'backoff_db': BACKOFF_DB, 'olla_steps_db': [STEP_UP, STEP_DOWN],
            'warmup': WARMUP, 'slots': T_MEAS, 'pf_tau': PF_TAU, 'harm_threshold': HARM,
            'drops': 100, 'two_user_pairs': 4000}
    res = {'meta': meta, 'validation': validate()}
    print('\n'.join(res['validation']), flush=True)
    res['two_user'] = {f'{p}|{m}|{c}': two_user(c, p, m)
                       for p in ('fixed', 'ftpa') for m in ('ideal', 'la', 'olla')
                       for c in CASES}
    print('part A done', flush=True)
    res['exposure'] = {f'{m}|{s}|{n}': run(n, s, m)
                       for m in ('la', 'olla') for s in ('static', 'repair', 'pf')
                       for n in (4, 8, 16, 32, 64)}
    print('exposure done', flush=True)
    res['bias'] = {f'{p}|{m}|{s}|{b:+.0f}': run(16, s, m, p, bias_db=b)
                   for p in ('ftpa', 'fixed') for m in ('la', 'olla')
                   for s in ('static', 'repair') for b in (-12., -9., -6., -3., 3., 6.)}
    print('bias done', flush=True)
    res['collusion'] = {f'{s}|{n}|{k}': run(n, s, n_att=k)
                        for s in ('static', 'repair', 'pf') for n in (16, 64)
                        for k in (1, 2, 4, 8) if k < n//2}
    print('collusion done', flush=True)
    res['targeting'] = {f'{s}|{tg}': run(16, s, target=tg)
                        for s in ('static', 'repair', 'pf') for tg in (None, 'mean', 'oracle')}
    print('targeting done', flush=True)
    res['correlated'] = {f'{s}|{n}|{c}': run(n, s, corr=c)
                         for s in ('static', 'repair', 'pf') for n in (16, 64)
                         for c in (.9, .99, .999)}
    (HERE/'results_multiuser.json').write_text(json.dumps(res, indent=1))
    text = report(res)
    (HERE/'results_multiuser.txt').write_text(text+'\n')
    print(text)
    print('\nClaims:\n'+'\n'.join(' - '+c for c in check_claims(res)))


def check_claims(res):
    """Assert the reported statements; fail loudly if a rerun breaks one."""
    ok = []
    ex, bi, tu, tg, co = (res[k] for k in ('exposure', 'bias', 'two_user', 'targeting',
                                          'collusion'))
    for n in (8, 16, 32, 64):
        r, s = ex[f'olla|repair|{n}'], ex[f'olla|static|{n}']
        assert r['harmed_users'] < .05 and r['max_loss'] < .05, n
        assert s['max_loss'] > 2*r['max_loss'] and s['harmed_users'] >= 1., n
        assert ex[f'olla|pf|{n}']['max_loss'] < .05, n
    assert ex['olla|repair|64']['max_loss'] < ex['olla|repair|8']['max_loss']
    ok.append('re-pairing and PF: no legitimate user loses >= 5% (N = 8-64, one attacker); '
              'static pairing concentrates (largest loss > 2x, >= 1 user harmed)')
    for p, m, b, sign in (('ftpa', 'la', -12, -1), ('ftpa', 'olla', -12, 1),
                          ('fixed', 'la', 6, -1), ('fixed', 'olla', 6, 1)):
        for s in ('static', 'repair'):
            v = bi[f'{p}|{m}|{s}|{b:+d}']
            assert sign*v['attacker_gain'] > 2*v['attacker_gain_se'], (p, m, s, b)
    for s in ('static', 'repair'):
        for b in (-12, -9, -6, -3):
            assert bi[f'fixed|olla|{s}|{b:+d}']['attacker_gain'] < 0
    ok.append('OLLA turns a costly lie into a profitable one: FTPA -12 dB and fixed +6 dB '
              '(both schedulers, > 2 SE); under fixed shares under-reporting never pays')
    for p in ('fixed', 'ftpa'):
        a, l = tu[f'{p}|olla|2C'], tu[f'{p}|la|2C']
        assert a['attacker_thr_change_pct'] > -5 and l['attacker_thr_change_pct'] < -90
        assert a['victim_thr_change_pct'] < -50 and a['victim_bler'] < .02
        c = tu[f'{p}|olla|1C']
        assert abs(c['victim_bler']-BLER) < .01 and c['victim_thr_change_pct'] > 50
    ok.append('two-user: with OLLA the 2C over-reporter no longer pays (> -5%) while the '
              'victim still loses > 50%; in 1C the victim stays at the BLER target and gains')
    assert tg['repair|oracle']['paired_with_victim'] > .99
    assert tg['repair|mean']['paired_with_victim'] < .15
    assert tg['static|mean']['paired_with_victim'] > .5
    assert max(v['victim_loss'] for v in tg.values()) < .05
    ok.append('targeting: oracle pairs every slot under re-pairing, long-term knowledge '
              'only < 15%; static pairing + long-term knowledge > 50%; no victim loses >= 5%')
    assert co['repair|64|8']['harmed_users'] < .05 and co['static|64|8']['harmed_users'] > 5
    ok.append('8 colluders among 64 users: static harms > 5 users, re-pairing none')
    return ok


def report(res):
    P = lambda v: f'{100*v:7.1f}'
    L = ['Validation:']+[' - '+m for m in res['validation']]
    L.append('\nA. Two-user six cases with link adaptation (30/90 m, 25 dB). '
             'Throughput change vs. truthful twin; BLER and OLLA offset in the attacked system.')
    L.append(f"{'policy':6s} {'mode':5s} {'case':4s} {'vicThr%':>8s} {'attThr%':>8s} "
             f"{'vicBLER':>8s} {'(tru)':>6s} {'attBLER':>8s} {'attOff':>7s} {'vicOff':>7s} "
             f"{'(tru)':>6s} {'reversed':>8s}")
    for k, v in res['two_user'].items():
        p, m, c = k.split('|')
        L.append(f"{p:6s} {m:5s} {c:4s} {v['victim_thr_change_pct']:8.1f} "
                 f"{v['attacker_thr_change_pct']:8.1f} {P(v['victim_bler'])}% "
                 f"{P(v['victim_bler_truthful'])[1:]}% {P(v['attacker_bler'])}% "
                 f"{v['attacker_offset_db']:7.2f} {v['victim_offset_db']:7.2f} "
                 f"{v['victim_offset_truthful_db']:6.2f} {P(v['order_reversed_frac'])}%")
    hdr = (f"{'harmed':>6s} {'helped':>6s} {'exp@10':>6s} {'exp@100':>7s} {'exp@T':>6s} "
           f"{'maxLoss%':>8s} {'p90max%':>7s} {'top1%':>6s} {'coSch%':>6s} {'cndLoss%':>8s} "
           f"{'legTot%':>7s} {'attGain%':>8s} {'att>0%':>6s} {'BLERinc':>7s} {'attOff':>6s}")

    def row(v):
        e = v['exposed_by_T']
        return (f"{v['harmed_users']:6.2f} {v['helped_users']:6.2f} {e['10']:6.2f} "
                f"{e['100']:7.2f} {e[str(T_MEAS)]:6.2f} {100*v['max_loss']:8.1f} "
                f"{100*v['max_loss_p90']:7.1f} {100*v['top1_share_of_loss']:6.1f} "
                f"{100*v['co_sched_frac_mean']:6.1f} {100*v['cond_loss']:8.1f} "
                f"{100*v['legit_total_change']:7.2f} {100*v['attacker_gain']:8.1f} "
                f"{100*v['attacker_gain_pos_frac']:6.0f} {100*v['bler_inc_max']:7.2f} "
                f"{v['offset_attacker_db']:6.2f}")
    L.append('\nB1. Exposure: one attacker under-reporting by 6 dB, FTPA. harmed/helped = '
             'legitimate users whose throughput changes by >= 5%; exp@T = distinct legitimate '
             'users co-scheduled with the attacker within T slots; top1 = share of the total '
             'legitimate loss borne by the most affected user; cndLoss = legitimate throughput '
             'loss in the slots shared with the attacker.')
    L.append(f"{'mode':5s} {'sched':7s} {'N':>3s} "+hdr)
    for k, v in res['exposure'].items():
        m, s, n = k.split('|')
        L.append(f"{m:5s} {s:7s} {n:>3s} "+row(v))
    L.append('\nB2. Attacker gain vs. bias (N = 16)')
    L.append(f"{'policy':6s} {'mode':5s} {'sched':7s} {'bias':>4s} "+hdr)
    for k, v in res['bias'].items():
        p, m, s, b = k.split('|')
        L.append(f"{p:6s} {m:5s} {s:7s} {b:>4s} "+row(v))
    L.append('\nB3. Collusion: k attackers each under-reporting by 6 dB (OLLA, FTPA)')
    L.append(f"{'sched':7s} {'N':>3s} {'k':>2s} "+hdr)
    for k, v in res['collusion'].items():
        s, n, kk = k.split('|')
        L.append(f"{s:7s} {n:>3s} {kk:>2s} "+row(v))
    L.append('\nB4. Targeting a chosen victim (N = 16, OLLA, FTPA). None = uninformed '
             '-6 dB bias; mean = knows the long-term ranks only; oracle = knows all current reports.')
    L.append(f"{'sched':7s} {'strategy':8s} {'pairedV%':>8s} {'vicLoss%':>8s} "+hdr)
    for k, v in res['targeting'].items():
        s, tg = k.split('|')
        L.append(f"{s:7s} {tg:8s} {P(v['paired_with_victim'])} {100*v['victim_loss']:8.1f} "+row(v))
    L.append('\nB5. Time-correlated fading (Gauss-Markov coefficient corr per slot; one attacker, '
             '-6 dB, OLLA, FTPA). corr = 0.999 is about 3 km/h at 3.5 GHz with 1 ms slots.')
    L.append(f"{'sched':7s} {'N':>3s} {'corr':>5s} "+hdr)
    for k, v in res['correlated'].items():
        s, n, c = k.split('|')
        L.append(f"{s:7s} {n:>3s} {c:>5s} "+row(v))
    return '\n'.join(L)


if __name__ == '__main__':
    sys.exit(main())
