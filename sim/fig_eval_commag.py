#!/usr/bin/env python3
"""Evaluation figure of the article (Fig. 3); setup notes are in its caption.

One double-column figure with three panels:
(a) Two-user case study: the truthful
    user's throughput change in the six cases, rates selected from the reports,
    for fixed shares, FTPA and the QoS-aware allocator (low-rate point).
    Matched OMA: no change in any case.
(b) Multi-user scheduling: the
    worst-hit truthful user's throughput loss vs. the number of users, one
    attacker under-reporting by 6 dB, FTPA with OLLA.
(c) Link adaptation and matched OMA:
    the attacker's throughput change without and with OLLA, OMA vs. NOMA
    (16 users, per-slot re-pairing). Drawn by fig4d_oma_contrast.draw().
Inputs: results_six_case.json, results_multiuser.json, results_oma_olla.json.
Output: fig3_eval_commag.pdf / .png next to this file.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import fig4d_oma_contrast as d          # sets the shared rcParams as well

HERE = Path(__file__).resolve().parent
C1 = json.loads((HERE/'results_six_case.json').read_text())['points']['low']['results']
C2 = json.loads((HERE/'results_multiuser.json').read_text())['exposure']
CASES = ['1A', '1B', '1C', '2A', '2B', '2C']
NS = [4, 8, 16, 32, 64]
TEXT, TEXT2, GRID = d.TEXT, d.TEXT2, d.GRID
MINUS = '\N{MINUS SIGN}'
# Fig. 3 / Fig. 4 colors kept (validated: slots 1-3 all-pairs, 4-6 adjacent).
POL = [('fixed', 'Fixed shares', '#257de0'), ('ftpa', 'FTPA', '#f47230'),
       ('qos', 'QoS-aware + OMA fallback', '#00b894')]
SCHED = [('static', 'static pairing', '#f2a600', 'o'),
         ('repair', 'per-slot re-pairing', '#ee7fac', 's'),
         ('pf', 'proportional fair', '#008a17', 'D')]


def style(ax):
    ax.grid(axis='y', color=GRID, linewidth=.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


# 2026-12-13: shorter figure; legend notes moved to the LaTeX caption,
# panel (b) keeps only its direct labels, legends (a) and (c) share one row.
fig = plt.figure(figsize=(7.0, 1.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.25], wspace=.5)
axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))

# ---- (a) two-user: truthful user's throughput change, six cases
style(axa)
w = .27
for j, (pol, lab, col) in enumerate(POL):
    v = [C1[f'adaptive|{pol}|{c}']['victim_thr_change_pct'] for c in CASES]
    axa.bar(np.arange(6) + (j-1)*w, v, width=w*.9, color=col, linewidth=0, zorder=3)
axa.axhline(0, color='#999999', linewidth=.6, zorder=2)
axa.axvline(2.5, color='#cccccc', linewidth=.6, zorder=1)
axa.set_xticks(range(6))
axa.set_xticklabels(CASES)
axa.tick_params(axis='x', length=0)
axa.set_xlim(-.6, 5.6)
axa.set_ylim(-95, 128)
axa.set_yticks([-50, 0, 50, 100])
axa.set_yticklabels([f'{t:+d}'.replace('-', MINUS) if t else '0' for t in (-50, 0, 50, 100)])
axa.set_ylabel("Truthful user's\nthroughput change (%)")
axa.set_title('(a) Two users', loc='left', color=TEXT)
axa.text(1, 126, 'under-report', ha='center', va='top', fontsize=6.5,
         color=TEXT2)
axa.text(4, 126, 'over-report', ha='center', va='top', fontsize=6.5,
         color=TEXT2)
for c, pol, dy in (('1B', 'ftpa', -4), ('2C', 'ftpa', -4)):
    v = C1[f'adaptive|{pol}|{c}']['victim_thr_change_pct']
    i = CASES.index(c)
    axa.annotate(f'{v:+.0f}%'.replace('-', MINUS), xy=(i, v), xytext=(0, dy),
                 textcoords='offset points', ha='center', va='top', fontsize=6.5,
                 color=TEXT)

# ---- (b) multi-user: worst-hit truthful user vs N
style(axb)
axb.grid(axis='x', color=GRID, linewidth=.5)
for key, lab, col, mk in SCHED:
    y = [100*C2[f'olla|{key}|{n}']['max_loss'] for n in NS]
    se = [196*C2[f'olla|{key}|{n}'].get('max_loss_se', 0.) for n in NS]
    axb.errorbar(NS, y, yerr=se, color=col, linewidth=0, elinewidth=.8, capsize=1.5,
                 zorder=2)
    axb.plot(NS, y, color=col, marker=mk, markersize=4.2, linewidth=1.5,
             markeredgecolor='white', markeredgewidth=.6, zorder=3)
axb.set_xscale('log', base=2)
axb.set_xticks(NS)
axb.set_xticklabels([str(n) for n in NS])
axb.minorticks_off()
axb.set_xlim(3.4, 75)
axb.set_ylim(0, 12.5)
axb.set_yticks([0, 4, 8, 12])
axb.set_xlabel('Number of users')
axb.set_ylabel('Worst-hit user\'s\nthroughput loss (%)')
axb.set_title('(b) Many users', loc='left', color=TEXT)
for key, n, dx, dy, ha, va in (('static', 22.6, 0, 6, 'center', 'bottom'),
                               ('repair', 8, 4, 3, 'left', 'bottom'),
                               ('pf', 8, 0, -5, 'center', 'top')):
    y = 100*C2[f'olla|{key}|{int(n) if n == int(n) else 16}']['max_loss']
    lab = {'static': 'static', 'repair': 're-pairing', 'pf': 'PF'}[key]
    if key == 'static':
        axb.text(n, 11.4, lab, ha='center', va='bottom', fontsize=7, color=TEXT)
    else:
        axb.annotate(lab, xy=(n, y), xytext=(dx, dy), textcoords='offset points',
                     ha=ha, va=va, fontsize=7, color=TEXT)

# ---- (c) OLLA: OMA vs NOMA
d.draw(axc, rows=d.ROWS[:2], label='(c)')
axc.set_title('(c) Link adaptation (OLLA)', loc='left', color=TEXT, x=-.3)
axc.set_ylim(axc.get_ylim()[0], 2.0)    # headroom for the key
axc.set_xticks([-100, -50, 0])
axc.set_xticklabels([MINUS + '100', MINUS + '50', '0'])
axc.set_xlabel("Attacker's throughput change (%)")

# ---- legends: one row; the setup notes are in the LaTeX caption
hp = [Patch(color=c, label=l) for _, l, c in
      [(k, 'QoS-aware' if k == 'qos' else l, c) for k, l, c in POL]]
fig.legend(handles=hp, loc='upper center', bbox_to_anchor=(.2, -.02), ncol=3,
           frameon=False, handlelength=1.0, handletextpad=.4, columnspacing=1.0,
           fontsize=7)
ho = [Line2D([], [], marker='o', color=TEXT2, markerfacecolor='white', linestyle='none',
             markersize=4.5, label='without OLLA'),
      Line2D([], [], marker='o', color=TEXT2, linestyle='none', markersize=4.5,
             label='with OLLA')]
axc.legend(handles=ho, loc='upper right', bbox_to_anchor=(1.04, 1.0), ncol=2,
           frameon=True, facecolor='white', edgecolor='none', framealpha=1.,
           handletextpad=.2, columnspacing=.8, fontsize=7, borderaxespad=0.)
for ext in ('pdf', 'png'):
    fig.savefig(HERE/f'fig3_eval_commag.{ext}', dpi=300)
print('wrote', HERE/'fig3_eval_commag.pdf')
