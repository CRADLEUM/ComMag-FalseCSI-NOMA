#!/usr/bin/env python3
"""Six-case study rerun with 10^7 channel samples (Table III, fixed-target column).

The original run (six_case_study.py, N = 2e5, results_six_case.txt) has a Monte
Carlo standard error of about 0.01 percentage points on outages near 0.2%, so
its second decimal is not reliable. This driver reruns the same simulator with
N = 1e7 and seed 3; its outages agree with the closed forms in
independent_check_closed_form.py to within 0.002 percentage points.
Usage: python3 six_case_precision.py   (about 6 minutes)
Output: results_six_case_precision.txt next to this file.
"""
from pathlib import Path
import six_case_study as s

N, SEED = 10_000_000, 3
HERE = Path(__file__).resolve().parent
res = s.evaluate('low', n=N, seed=SEED)
R = res['results']
cases = ['T', '1A', '1B', '1C', '2A', '2B', '2C']
L = [f"Six-case study, 'low' point, N = {N}, seed = {SEED}; near-stronger fraction "
     f"{100*res['valid_fraction']:.2f}%, OMA near fraction {res['oma_near_fraction']}.",
     '', 'Fixed target rates: outage %, near / far, and QoS-aware OMA-fallback %',
     'case   fixed            ftpa             qos              oma              oma_adapt         qos_fb%']
for c in cases:
    row = [f"{100*R[f'fixed|{p}|{c}']['outage'][0]:7.4f}/{100*R[f'fixed|{p}|{c}']['outage'][1]:8.4f}"
           for p in ('fixed', 'ftpa', 'qos', 'oma', 'oma_adapt')]
    L.append(f'{c:4s} ' + '  '.join(row) + f"  {100*R[f'fixed|qos|{c}']['fallback']:7.3f}")
L += ['', 'Rates from reports: throughput change vs. truthful (%), attacker / victim / sum; victim share (FTPA)']
for p in ('fixed', 'ftpa', 'qos'):
    for c in cases[1:]:
        r = R[f'adaptive|{p}|{c}']
        sh = r['share_mean_noma'][1 if r['victim'] == 'far' else 0] if r['share_mean_noma'][0] is not None else float('nan')
        L.append(f"{p:6s} {c}  att {r['attacker_thr_change_pct']:+7.1f}  vic {r['victim_thr_change_pct']:+7.1f}"
                 f"  sum {r['sum_thr_change_pct']:+6.1f}  vicShare {sh:.3f}  swap {100*r['role_swap']:5.1f}"
                 f"  changed {100*r['decision_changed']:5.1f}  vicOut {100*r['victim_outage']:.3f}"
                 f"  attOut {100*r['attacker_outage']:.2f}")
t = R['adaptive|ftpa|1A']
L.append(f"truthful FTPA sum throughput {t['sum_throughput']/(1+t['sum_thr_change_pct']/100):.3f} bit/s/Hz")
(HERE/'results_six_case_precision.txt').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
