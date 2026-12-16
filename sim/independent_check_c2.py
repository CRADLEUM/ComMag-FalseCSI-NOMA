# Independent check of the multi-user model (multiuser_study.py, C2): re-derives two headline numbers
# with separate code (run: python3 -I independent_check_c2.py).
# Independent re-derivation (no imports from multiuser_study.py).
import numpy as np
L2 = np.log2
rho = 10**2.5*90**3; eps = .01; bt = .1; dn = .5; up = dn*bt/(1-bt); bo = -1.2816

def sinr(ad, a, y, mode):        # mode 'cross'/'d': ad*y/(a*y+1); 's': a*y/(eps*ad*y+1)
    return ad*y/(a*y+1) if mode != 's' else a*y/(eps*ad*y+1)

def pair(h1, h2, o1, o2, g1, g2, ftpa):
    s1 = h1 >= h2                                  # user1 is SIC role
    hs, hd = np.where(s1, h1, h2), np.where(s1, h2, h1)
    os_, od = np.where(s1, o1, o2), np.where(s1, o2, o1)
    gs, gd = np.where(s1, g1, g2), np.where(s1, g2, g1)
    if ftpa:
        a = 1-np.clip(1/(1+(hd/hs)**.6), .55, .95)
    else:
        a = np.full(hs.shape, .25)
    ad = 1-a
    xs, xd = hs*10**(os_/10)*rho, hd*10**(od/10)*rho
    Rd = np.minimum(L2(1+sinr(ad, a, xd, 'd')), L2(1+sinr(ad, a, xs, 'cross')))
    Rs = L2(1+sinr(ad, a, xs, 's'))
    oks = (L2(1+sinr(ad, a, gs*rho, 'cross')) >= Rd-1e-9) & (L2(1+sinr(ad, a, gs*rho, 's')) >= Rs-1e-9)
    okd = L2(1+sinr(ad, a, gd*rho, 'd')) >= Rd-1e-9
    r1 = np.where(s1, Rs*oks, Rd*okd); r2 = np.where(s1, Rd*okd, Rs*oks)
    k1 = np.where(s1, oks, okd); k2 = np.where(s1, okd, oks)
    return r1, r2, k1, k2

# --- two-user 2C with OLLA, fixed shares and FTPA
for ftpa in (False, True):
    rng = np.random.default_rng(777); D = 3000
    O = {k: np.full((D, 2), bo) for k in ('t', 'a')}
    th = {k: np.zeros((D, 2)) for k in ('t', 'a')}
    for t in range(2500):
        g = rng.exponential(size=(D, 2))/np.array([30., 90.])**3
        rep = g*10**(rng.normal(0, 1, (D, 2))/10)
        ra = rep.copy()
        ra[:, 1] = np.where(g[:, 0] >= g[:, 1], g[:, 0]*10**.3, rep[:, 1])
        for k, r in (('t', rep), ('a', ra)):
            r1, r2, k1, k2 = pair(r[:, 0], r[:, 1], O[k][:, 0], O[k][:, 1], g[:, 0], g[:, 1], ftpa)
            ok = np.column_stack((k1, k2))
            O[k] = np.clip(O[k]+np.where(ok, up, -dn), -30, 30)
            if t >= 500:
                th[k] += np.column_stack((r1, r2))
    c = 100*(th['a'].sum(0)/th['t'].sum(0)-1)
    print('2C OLLA', 'FTPA' if ftpa else 'fixed', 'victim(near) %+.1f%%  attacker(far) %+.1f%%' % (c[0], c[1]))

# --- multi-user: one attacker -12 dB, FTPA, OLLA, per-slot re-pairing, N = 16
rng = np.random.default_rng(4242); D, N = 100, 16
lam = np.sqrt(rng.uniform(400, 22500, (D, N)))**-3.
att = rng.integers(0, N, D); isA = np.zeros((D, N), bool); isA[np.arange(D), att] = True
O = {k: np.full((D, N), bo) for k in ('t', 'a')}; th = {k: np.zeros((D, N)) for k in ('t', 'a')}
for t in range(2500):
    g = lam*rng.exponential(size=(D, N)); rep = g*10**(rng.normal(0, 1, (D, N))/10)
    for k, r in (('t', rep), ('a', np.where(isA, rep*10**-1.2, rep))):
        o = np.argsort(-r, 1); A, B = o[:, :N//2], o[:, ::-1][:, :N//2]
        tk = lambda x, i: np.take_along_axis(x, i, 1)
        r1, r2, k1, k2 = pair(tk(r, A), tk(r, B), tk(O[k], A), tk(O[k], B), tk(g, A), tk(g, B), True)
        rr = np.zeros((D, N)); ok = np.zeros((D, N), bool)
        np.put_along_axis(rr, A, r1, 1); np.put_along_axis(rr, B, r2, 1)
        np.put_along_axis(ok, A, k1, 1); np.put_along_axis(ok, B, k2, 1)
        O[k] = np.clip(O[k]+np.where(ok, up, -dn), -30, 30)
        if t >= 500:
            th[k] += rr
gain = (th['a']*isA).sum(1)/(th['t']*isA).sum(1)-1
loss = np.where(isA, -np.inf, 1-th['a']/th['t']).max(1)
print('multi-user FTPA -12 dB OLLA re-pairing: attacker gain %+.1f%% (SE %.1f), worst user loss %.1f%%'
      % (100*gain.mean(), 100*gain.std(ddof=1)/10, 100*loss.mean()))
