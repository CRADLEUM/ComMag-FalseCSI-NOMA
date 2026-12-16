#!/usr/bin/env python3
"""OLLA offset-bound sensitivity of the NOMA attacker gains (Sec. IV-C, Fig. 3c).

Reruns the two policy-bias pairs of Fig. 3(c), FTPA with a 12 dB under-report
and fixed shares with a 6 dB over-report, for 16 users under per-slot
re-pairing, static pairing and proportional-fair scheduling, with the OLLA
offsets bounded to +-30 dB (the paper's setting) and to +-12 dB.
Same simulator (multiuser_study.py) and seeds as results_multiuser.txt.
Output: results_offset_bound_sens.json / .txt next to this file.
"""
from pathlib import Path
import json
import multiuser_study as mu

HERE = Path(__file__).resolve().parent
CASES = [('ftpa', -12.0), ('fixed', 6.0)]
SCHEDS = ['repair', 'static', 'pf']
BOUNDS = [30.0, 12.0]

rows = []
for lim in BOUNDS:
    mu.OFFSET_LIM = (-lim, lim)
    for pol, bias in CASES:
        for sc in SCHEDS:
            r = mu.run(16, sc, 'olla', pol, bias_db=bias)
            rows.append(dict(bound_db=lim, policy=pol, bias_db=bias, sched=sc,
                             attacker_gain_pct=100*r['attacker_gain'],
                             attacker_gain_se_pct=100*r['attacker_gain_se'],
                             gain_positive_frac=r['attacker_gain_pos_frac'],
                             worst_hit_loss_pct=100*r['max_loss'],
                             attacker_offset_db=r['offset_attacker_db']))
mu.OFFSET_LIM = (-30.0, 30.0)

(HERE/'results_offset_bound_sens.json').write_text(json.dumps(rows, indent=1))
lines = ['OLLA offset-bound sensitivity: N = 16, OLLA, 100 drops x 2000 slots, paper seeds.',
         'attGain = attacker throughput change vs. truthful twin (mean over drops, SE);',
         'drops>0 = share of drops with a positive gain; attOff = attacker OLLA offset.',
         'bound   policy  bias  sched    attGain%   (SE)  drops>0  worstHit%  attOff dB']
for r in rows:
    lines.append(f"+-{r['bound_db']:<5.0f} {r['policy']:6s} {r['bias_db']:+5.0f}  {r['sched']:7s}"
                 f" {r['attacker_gain_pct']:+8.1f}  ({r['attacker_gain_se_pct']:.1f})"
                 f" {100*r['gain_positive_frac']:6.0f}% {r['worst_hit_loss_pct']:9.1f}"
                 f" {r['attacker_offset_db']:+9.2f}")
(HERE/'results_offset_bound_sens.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
