"""How often does the 2C attacker decode its partner's stream? (Section V)

In case 2C the weak attacker over-reports past the strong user and is given the
SIC role, which by design decodes the partner's stream first (SIC stage 1).
This is an instrumented copy of multiuser_study.two_user (same model, seed and
parameters; it reproduces that function's throughput changes exactly) that
also counts the slots in which the attacker's SIC stage 1 succeeds.
Modes: 'ideal' (exact reports, rates from reports), 'la' (1 dB report error,
fixed 10%-BLER back-off), 'olla' (per-user OLLA).

Usage: python3 eaves_2c.py [dir containing multiuser_study.py]  (default: this dir)
Output (copied to results_eaves_2c.txt): one line per policy and mode.
Used in Section V (confidentiality) and the conclusion.
"""
import os, sys, numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
import multiuser_study as M

def run(policy, mode, case='2C', d=4000, seed=M.SEED):
    rng = np.random.default_rng(seed)
    sigma = 0. if mode == 'ideal' else M.SIGMA_DB
    off0 = 0. if mode == 'ideal' else M.BACKOFF_DB
    off = [np.full((d, 2), off0), np.full((d, 2), off0)]
    ia, iv = (0, 1) if case[0] == '1' else (1, 0)
    thr = [np.zeros((d, 2)), np.zeros((d, 2))]
    n_role = n_cross = n_own = n_active = 0
    vic_fail = 0
    for t in range(M.WARMUP + M.T_MEAS):
        g = rng.exponential(size=(d, 2)) / M.DIST2**M.ETA
        base = g * M.undb(rng.normal(0., sigma, size=(d, 2)))
        _, rep = M.case_report(g, case)
        gh_a = base.copy()
        active = g[:, 0] >= g[:, 1]
        gh_a[:, ia] = np.where(active, rep, base[:, ia])
        for k, gh in enumerate((base, gh_a)):
            R, ok = M.two_user_slot(gh, off[k], g, policy)
            if k == 1 and t >= M.WARMUP:
                # recompute the SIC stage for the attack arm
                near_s = gh[:, 0] >= gh[:, 1]
                att_sic = (near_s if ia == 0 else ~near_s) & active
                sel = lambda x: (np.where(near_s, x[:, 0], x[:, 1]), np.where(near_s, x[:, 1], x[:, 0]))
                (hs, hd), (os_, od), (gs, gd) = sel(gh), sel(off[k]), sel(g)
                a = M.ftpa_alpha_s(hs, hd) if policy == 'ftpa' else np.full_like(hs, M.ALPHA_FIXED)
                ad = 1 - a
                xs = hs * M.undb(os_) * M.RHO; xd = hd * M.undb(od) * M.RHO
                r_d = np.minimum(np.log2(1 + ad*xd/(a*xd + 1)), np.log2(1 + ad*xs/(a*xs + 1)))
                ys = gs * M.RHO
                cross = np.log2(1 + ad*ys/(a*ys + 1)) >= r_d - M.TOL
                n_active += active.sum(); n_role += att_sic.sum()
                n_cross += (cross & att_sic).sum()
                n_own += (ok[:, ia] & att_sic).sum()
                vic_fail += (~ok[:, iv] & active).sum()
            if mode == 'olla':
                off[k] = np.clip(np.where(ok, off[k] + M.STEP_UP, off[k] - M.STEP_DOWN), *M.OFFSET_LIM)
            if t >= M.WARMUP:
                thr[k] += R * ok
    ch = lambda i: 100 * (thr[1][:, i].sum() / thr[0][:, i].sum() - 1)
    return dict(policy=policy, mode=mode, attacker_holds_SIC_pct=100*n_role/n_active,
                attacker_decodes_partner_pct=100*n_cross/max(n_role, 1),
                attacker_own_ok_pct=100*n_own/max(n_role, 1),
                victim_fail_pct_active=100*vic_fail/n_active,
                victim_change_pct=ch(iv), attacker_change_pct=ch(ia))

for policy in ('fixed', 'ftpa'):
    for mode in ('ideal', 'la', 'olla'):
        r = run(policy, mode)
        print(' '.join(f'{k}={v:.2f}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items()), flush=True)
