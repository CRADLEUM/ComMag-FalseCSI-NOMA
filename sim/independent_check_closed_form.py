#!/usr/bin/env python3
"""Independent check of the two-user simulator (Table III, Sec. IV-A).

Written from the model as stated in the manuscript (setup paragraph of Sec. IV)
and in the workshop paper [15] (Eqs. (1)-(4), Prop. 1, Cor. 1, Prop. 2), without
importing or reading six_case_study.py. Two parts:

 Part 1 (closed form / one-dimensional quadrature, no random numbers):
   truthful-user outage under fixed target rates, conditioned, as in Table III,
   on the near user being the stronger (g_n >= g_f).
   - fixed shares: exact expressions (Exp-distributed gains);
   - FTPA: shares depend only on the reported gain ratio r, so the outage is a
     1-D integral over r of a closed-form inner integral over g_f;
   - order reversal (1C, 2C): the first-decoded (strong user's) stream has an
     SINR below a_D/a_S at every transmit power (Cor. 1 of [15]); if
     log2(1 + a_D/a_S) < 2.5 bit/s/Hz both users fail in every realization;
   - QoS-aware cap (Prop. 2 of [15]): truthful outage <= outage of the
     report-independent fixed-split OMA fallback.
 Part 2 (fresh Monte Carlo, own random numbers): rates selected from exact
   reports; Table III's FTPA columns and the 'cannot fail' property.

Usage: python3 independent_check_closed_form.py
Output: printed table (saved as results_independent_check.txt); compare with Table III and results_six_case_precision.txt
(10^7 samples; the original 2e5-sample run is up to 0.02 pp off by Monte Carlo error).
"""
import numpy as np
from scipy.integrate import quad

# --- model as stated in the manuscript and [15] -----------------------------
D_N, D_F, ETA = 30.0, 90.0, 3.0            # m, m, path-loss exponent
SNR_FAR_DB = 25.0                          # average SNR at the far user
RHO = 10**(SNR_FAR_DB/10) * D_F**ETA       # rho * d_f^-eta = 25 dB
LAM_N, LAM_F = D_N**ETA, D_F**ETA          # g_k ~ Exp(rate lambda_k)
C = LAM_N + LAM_F
P_NEAR_STRONGER = LAM_F / C                # P(g_n >= g_f)
EPS = 0.01                                 # residual SIC factor
A_S_FIXED = 0.25                           # fixed shares: SIC role gets 0.25
MU, AD_MIN, AD_MAX = 0.6, 0.55, 0.95       # FTPA decay factor and D-share limits
R_N, R_F = 2.5, 0.5                        # fixed targets (near, far)
TH_N, TH_F = 2**R_N - 1, 2**R_F - 1

def tD(theta, aS, aD):
    """Gain needed to decode a D stream of threshold theta (inf if impossible)."""
    den = RHO * (aD - theta*aS)
    return theta/den if den > 0 else np.inf

def tS(theta_own, theta_other, aS, aD):
    """Gain the SIC-role user needs: decode the D stream, then its own."""
    den = RHO * (aS - theta_own*EPS*aD)
    own = theta_own/den if den > 0 else np.inf
    return max(tD(theta_other, aS, aD), own)

def ftpa_aD(ratio_hat):
    """D-role share for reported ratio ghat_S/ghat_D >= 1 (FTPA, clipped)."""
    return float(np.clip(1.0/(1.0 + ratio_hat**(-MU)), AD_MIN, AD_MAX))

# --- Part 1: closed forms ----------------------------------------------------
def fixed_shares_truthful():
    aS, aD = A_S_FIXED, 1 - A_S_FIXED
    t1 = tD(TH_F, aS, aD)                     # far user in D role
    t2 = tS(TH_N, TH_F, aS, aD)               # near user in S role
    out_f = 1 - np.exp(-C*t1)
    out_n = ((1 - np.exp(-LAM_N*t2)) - LAM_N/C*(1 - np.exp(-C*t2))) / P_NEAR_STRONGER
    return out_n, out_f

def inner(k, tau):
    """int_0^tau lam_n lam_f y exp(-k y) dy (closed form)."""
    if not np.isfinite(tau):
        return LAM_N*LAM_F/k**2
    return LAM_N*LAM_F/k**2 * (1 - (1 + k*tau)*np.exp(-k*tau))

def ftpa_outage(report_ratio):
    """Outage of (near, far) under FTPA, roles kept (near in S), as a function
    of the reported-ratio rule r -> rhat. Integrates over r = g_n/g_f >= 1."""
    def far_integrand(r):
        aD = ftpa_aD(report_ratio(r)); aS = 1 - aD
        return inner(LAM_N*r + LAM_F, tD(TH_F, aS, aD))
    def near_integrand(r):
        aD = ftpa_aD(report_ratio(r)); aS = 1 - aD
        return inner(LAM_N*r + LAM_F, tS(TH_N, TH_F, aS, aD)/r)
    pts = [1.0, 1.5, 2, 4, 10, 30, 100]
    f = sum(quad(far_integrand, a, b, limit=200)[0] for a, b in zip(pts[:-1], pts[1:]))
    f += quad(far_integrand, pts[-1], np.inf, limit=200)[0]
    n = sum(quad(near_integrand, a, b, limit=200)[0] for a, b in zip(pts[:-1], pts[1:]))
    n += quad(near_integrand, pts[-1], np.inf, limit=200)[0]
    return n/P_NEAR_STRONGER, f/P_NEAR_STRONGER

def reversal_floor(aD, aS):
    """Max rate the first-decoded stream can carry at any power."""
    return np.log2(1 + aD/aS)

def oma_fixed_split():
    """Report-independent OMA: near fraction phi minimizes the larger outage
    (0.005 grid, as in [15]); returns phi and conditional outages."""
    def outs(phi, conditional):
        tn = (2**(R_N/phi) - 1)/RHO
        tf = (2**(R_F/(1 - phi)) - 1)/RHO
        if conditional:
            on = ((1 - np.exp(-LAM_N*tn)) - LAM_N/C*(1 - np.exp(-C*tn))) / P_NEAR_STRONGER
            of = 1 - np.exp(-C*tf)
        else:
            on, of = 1 - np.exp(-LAM_N*tn), 1 - np.exp(-LAM_F*tf)
        return on, of
    grid = np.round(np.arange(0.005, 1.0, 0.005), 3)
    res = {}
    for cond in (False, True):
        phi = min(grid, key=lambda p: max(outs(p, cond)))
        res[cond] = (phi, outs(phi, True))
    return res

# --- Part 2: fresh Monte Carlo, rates from exact reports ---------------------
def mc_rates_from_reports(n=400_000, seed=20261216):
    rng = np.random.default_rng(seed)
    g = np.column_stack((rng.exponential(1/LAM_N, n), rng.exponential(1/LAM_F, n)))
    g = g[g[:, 0] >= g[:, 1]]                       # keep near-stronger (Table III)
    gn, gf = g[:, 0], g[:, 1]
    def rep(case):
        rn, rf = gn.copy(), gf.copy()
        if case == '1A': rn = np.sqrt(gn*gf)                 # dB midpoint
        if case == '1B': rn = np.minimum(gn, gf*10**(0.5/10))  # 0.5 dB short of tie, never above own gain
        if case == '1C': rn = gf*10**(-3/10)                 # 3 dB past partner
        if case == '2A': rf = np.sqrt(gn*gf)
        if case == '2B': rf = np.maximum(gf, gn*10**(-0.5/10))  # never below own gain
        if case == '2C': rf = gn*10**(3/10)
        return rn, rf
    def run(case, policy):
        rn, rf = rep(case)
        near_s = rn >= rf
        hs, hd = np.where(near_s, rn, rf), np.where(near_s, rf, rn)
        if policy == 'fixed':
            aS = np.full_like(hs, A_S_FIXED)
        else:
            aD = np.clip(1/(1 + (hs/hd)**(-MU)), AD_MIN, AD_MAX); aS = 1 - aD
        aD = 1 - aS
        cap = lambda x: np.log2(1 + aD*RHO*x/(aS*RHO*x + 1))
        R_S = np.log2(1 + aS*RHO*hs/(EPS*aD*RHO*hs + 1))
        R_D = np.minimum(cap(hd), cap(hs))
        gs, gd = np.where(near_s, gn, gf), np.where(near_s, gf, gn)
        tol = 1e-9
        ok_d = cap(gd) >= R_D - tol
        ok_s = (cap(gs) >= R_D - tol) & (np.log2(1 + aS*RHO*gs/(EPS*aD*RHO*gs + 1)) >= R_S - tol)
        ok_n, ok_f = np.where(near_s, ok_s, ok_d), np.where(near_s, ok_d, ok_s)
        thr_n = np.where(near_s, R_S, R_D)*ok_n
        thr_f = np.where(near_s, R_D, R_S)*ok_f
        share_n = np.where(near_s, aS, aD)
        return dict(thr=(thr_n.mean(), thr_f.mean()), fail=(1-ok_n.mean(), 1-ok_f.mean()),
                    share=(share_n.mean(), 1-share_n.mean()), aS=aS, near_s=near_s)
    out = {}
    for policy in ('fixed', 'ftpa'):
        base = run('T', policy)
        out[(policy, 'T')] = base
        for case in ('1A', '1B', '1C', '2A', '2B', '2C'):
            r = run(case, policy)
            att, vic = (0, 1) if case[0] == '1' else (1, 0)
            r['dAtt'] = 100*(r['thr'][att]/base['thr'][att] - 1)
            r['dVic'] = 100*(r['thr'][vic]/base['thr'][vic] - 1)
            r['dSum'] = 100*(sum(r['thr'])/sum(base['thr']) - 1)
            r['split_changed'] = 100*np.mean(np.abs(r['aS'] - base['aS']) > 1e-9)
            r['swap'] = 100*np.mean(r['near_s'] != base['near_s'])
            r['vic_fail'], r['att_fail'] = 100*r['fail'][vic], 100*r['fail'][att]
            r['vic_share'] = r['share'][vic]
            out[(policy, case)] = r
    return out, len(g)

if __name__ == '__main__':
    print(f'P(near stronger) = {100*P_NEAR_STRONGER:.1f}%  (manuscript: 96%)')
    print('\nPart 1. Fixed target rates, truthful-user outage (%), closed form')
    on, of = fixed_shares_truthful()
    print(f'  truthful, fixed shares : weak {100*of:.3f}  strong {100*on:.3f}   (Table III: 0.21 / 0.01)')
    on, of = ftpa_outage(lambda r: r)
    print(f'  truthful, FTPA         : weak {100*of:.3f}  strong {100*on:.3f}   (Table III: 0.15 / 0.11)')
    _, of = ftpa_outage(lambda r: np.sqrt(r))
    print(f'  1A, FTPA, weak victim  : {100*of:.3f}                    (Table III: 0.15)')
    _, of = ftpa_outage(lambda r: min(r, 10**(0.05)))
    print(f'  1B, FTPA, weak victim  : {100*of:.3f}                    (Table III: 0.37)')
    print('  1A/1B/2A/2B fixed shares: no role or share change -> truthful values (Table III: 0.21 / 0.01)')
    fx = reversal_floor(1 - A_S_FIXED, A_S_FIXED)
    aD_rev = ftpa_aD(10**0.3)
    ft = reversal_floor(aD_rev, 1 - aD_rev)
    print(f'  reversal (1C, 2C): first-decoded stream carries at most {fx:.2f} bit/s/Hz (fixed shares),'
          f' {ft:.2f} (FTPA, D share {aD_rev:.3f}) < 2.5 -> 100% outage for both (Table III: 100 / 100)')
    oma = oma_fixed_split()
    for cond, (phi, (on, of)) in oma.items():
        lab = 'conditional' if cond else 'all realizations'
        print(f'  fixed-split OMA, phi from {lab:16s}: phi = {phi:.3f}, weak outage {100*of:.3f}, strong {100*on:.3f}')
    print('  QoS-aware cap (Prop. 2 of [15]): truthful outage <= fixed-OMA outage   (Table III max: 0.34)')

    print('\nPart 2. Rates from exact reports, fresh Monte Carlo')
    out, n = mc_rates_from_reports()
    print(f'  {n} near-stronger realizations')
    t = out[('ftpa', 'T')]
    print(f"  truthful FTPA shares weak {t['share'][1]:.3f} strong {t['share'][0]:.3f}; "
          f"sum rate {sum(t['thr']):.3f} bit/s/Hz   (Table III: 0.85 / 0.15; 6.73)")
    print('  policy case  swap%  split%  vicShare  vicFail%  attFail%   dAtt%   dSum%   dVic%')
    for (pol, case), r in out.items():
        if case == 'T':
            continue
        print(f"  {pol:6s} {case}  {r['swap']:6.1f} {r['split_changed']:6.1f}  {r['vic_share']:8.3f}"
              f"  {r['vic_fail']:8.3f}  {r['att_fail']:8.2f} {r['dAtt']:+7.1f} {r['dSum']:+7.1f} {r['dVic']:+7.1f}")
    print('  Table III (FTPA): split 98/99/100/98/99/100; share 0.73/0.55/0.40/0.27/0.45/0.60;')
    print('                    attacker fail 0/0/0/100/99.6/100; dAtt +27/+35/-67/-100/-100/-100;')
    print('                    dSum +1/-6/-8/-24/-7/-80; truthful failures 0 in every case')
