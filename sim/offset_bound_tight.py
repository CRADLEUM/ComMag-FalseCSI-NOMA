#!/usr/bin/env python3
"""OLLA offset bounds of a few dB (Sec. V; the +-3 dB results are supplementary).

Extends offset_bound_sens.py (+-30 and +-12 dB) to +-6 and +-3 dB:
 (1) two-user case 2C with OLLA: share of the attacker's SIC-role slots in
     which it meets its partner's rate (eaves_2c.py, same model and seed);
 (2) 16 users, OLLA: attacker gain for the Fig. 3(c) policy-bias pairs
     (FTPA -12 dB, fixed shares +6 dB) and for smaller biases that fit a
     tight bound (fixed shares +3 dB, FTPA -6 dB), under per-slot re-pairing,
     static pairing and proportional-fair scheduling.
Same simulator (multiuser_study.py) and seeds as results_multiuser.txt.
Usage: python3 offset_bound_tight.py   (about 2 minutes)
Output: results_offset_bound_tight.txt next to this file.
"""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import multiuser_study as mu

# eaves_2c.run without its module-level loop
_src = (HERE/'eaves_2c.py').read_text().split("for policy in ('fixed', 'ftpa'):")[0]
_ns = {'__file__': str(HERE/'eaves_2c.py')}
_argv, sys.argv = sys.argv, [str(HERE/'eaves_2c.py'), str(HERE)]
exec(compile(_src, 'eaves_2c', 'exec'), _ns)
sys.argv = _argv

L = ['OLLA offset-bound sensitivity at +-30/12/6/3 dB (two-user 2C) and +-6/3 dB (16 users).', '',
     '(1) Two-user case 2C with OLLA: attacker meets partner rate (% of its SIC-role slots);',
     '    throughput change vs. truthful twin (%).',
     'bound  policy  decodesPartner%  attacker%  partner%']
for lim in (30.0, 12.0, 6.0, 3.0):
    mu.OFFSET_LIM = (-lim, lim)
    _ns['M'].OFFSET_LIM = (-lim, lim)
    for pol in ('fixed', 'ftpa'):
        r = _ns['run'](pol, 'olla')
        L.append(f"+-{lim:<4.0f} {pol:6s} {r['attacker_decodes_partner_pct']:15.1f}"
                 f" {r['attacker_change_pct']:+10.1f} {r['victim_change_pct']:+9.1f}")
        print(L[-1], flush=True)

L += ['', '(2) 16 users, OLLA, 100 drops x 2000 slots: attacker gain vs. truthful twin (mean, SE),',
      '    worst-hit truthful user loss, attacker OLLA offset.',
      'bound  policy  bias  sched    attGain%   (SE)  worstHit%  attOff dB']
for lim in (6.0, 3.0):
    mu.OFFSET_LIM = (-lim, lim)
    for pol, bias in (('ftpa', -12.0), ('fixed', 6.0), ('fixed', 3.0), ('ftpa', -6.0)):
        for sc in ('repair', 'static', 'pf'):
            r = mu.run(16, sc, 'olla', pol, bias_db=bias)
            L.append(f"+-{lim:<4.0f} {pol:6s} {bias:+5.0f}  {sc:7s} {100*r['attacker_gain']:+8.1f}"
                     f"  ({100*r['attacker_gain_se']:.1f}) {100*r['max_loss']:9.1f}"
                     f" {r['offset_attacker_db']:+9.2f}")
            print(L[-1], flush=True)
mu.OFFSET_LIM = (-30.0, 30.0)
(HERE/'results_offset_bound_tight.txt').write_text('\n'.join(L) + '\n')
