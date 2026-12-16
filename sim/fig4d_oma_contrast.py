#!/usr/bin/env python3
"""OLLA cancels the lie in OMA, not in NOMA (panel (c) of Fig. 3 with --commag).

For the two lies that pay in NOMA with OLLA (FTPA, 12 dB under-report; fixed
shares, 6 dB over-report), the attacker's throughput change against its
truthful twin, without OLLA (hollow marker) and with OLLA (filled marker), for
  OMA                          matched OMA, half of the resource block each,
  NOMA                         as in multiuser_study.py (C2),
  NOMA, corrected allocation   OLLA offsets applied to the gains before
                               pairing, SIC role and power split.
N = 16, per-slot re-pairing, 100 drops; whiskers are +-1.96 standard errors.
Run oma_olla_study.py first. Output: fig4d_oma_contrast.pdf and .png here.
With --commag: the version in the article, without the
corrected-allocation rows, labelled (c):
fig4d_oma_contrast_commag.pdf and .png.
Requires NumPy and Matplotlib.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys

HERE = Path(__file__).resolve().parent
RUNS = json.loads((HERE/'results_oma_olla.json').read_text())['runs']
SCHED = 'repair'
# Colors follow Fig. 4(c): power policy blue/orange (validated pair, slots 1-2:
# CVD dE 26.6, normal 35.2; orange < 3:1 contrast -> every row direct-labeled).
# OMA has no power policy: neutral gray reference.
TEXT, TEXT2, GRID, OMA_C = '#191919', '#666666', '#e6e6e6', '#8a8a8a'
MINUS = '\N{MINUS SIGN}'
# (block title, policy, bias, policy color); OMA does not depend on the policy,
# so its runs are stored under 'ftpa' only.
BLOCKS = [('FTPA, 12 dB under-report', 'ftpa', -12, '#f47230'),
          ('Fixed shares, 6 dB over-report', 'fixed', 6, '#257de0')]
ROWS = [('oma', 'OMA', 'o'), ('noma', 'NOMA', 'o'),
        ('noma_corr', 'NOMA, corrected\nallocation', 'D')]

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Liberation Serif', 'Tinos', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8,
    'axes.titlesize': 8.5, 'legend.fontsize': 7.5, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'axes.edgecolor': '#999999', 'axes.linewidth': .6,
    'xtick.color': TEXT2, 'ytick.color': TEXT, 'axes.labelcolor': TEXT,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'axes.unicode_minus': True,
    'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def get(access, pol, mode, bias):
    key = f"{access}|{'ftpa' if access == 'oma' else pol}|{mode}|{SCHED}|{bias:+d}"
    r = RUNS[key]
    return 100*r['attacker_gain'], 100*1.96*r['attacker_gain_se']


def pct(v):
    s = f'{v:+.0f}%' if round(v) else '0%'
    return s.replace('-', MINUS)


def draw(ax, rows=ROWS, label='(d)'):
    ax.grid(axis='x', color=GRID, linewidth=.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.axvline(0, color='#999999', linewidth=.7, zorder=1)
    y, ticks, labels = 0., [], []
    for title, pol, bias, pcol in BLOCKS:
        ax.text(-112, y + .62, title, ha='left', va='bottom', fontsize=7.5,
                color=TEXT, fontweight='bold', zorder=5,
                bbox=dict(facecolor='white', edgecolor='none', pad=.6))
        for access, lab, mk in rows:
            col = OMA_C if access == 'oma' else pcol
            (x0, e0), (x1, e1) = get(access, pol, 'la', bias), get(access, pol, 'olla', bias)
            ax.annotate('', xy=(x1, y), xytext=(x0, y), zorder=2,
                        arrowprops=dict(arrowstyle='-|>', color=col, linewidth=1.1,
                                        shrinkA=3.5, shrinkB=3.5, mutation_scale=7))
            for x, e, face in ((x0, e0, 'white'), (x1, e1, col)):
                if e > .3:
                    ax.plot([x-e, x+e], [y, y], color=col, linewidth=.8, zorder=3)
                ax.plot(x, y, marker=mk, markersize=5 if mk == 'o' else 4.4,
                        markerfacecolor=face, markeredgecolor=col,
                        markeredgewidth=1.1, linestyle='none', zorder=4)
            # offset in points, so the label clears the marker at any figure size
            ax.annotate(pct(x1), xy=(x1 + max(e1, 0), y), xytext=(5, 0),
                        textcoords='offset points', ha='left', va='center',
                        fontsize=7, color=TEXT)
            ticks.append(y)
            labels.append(lab)
            y -= 1.
        y -= .75
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7, linespacing=.95)
    ax.set_ylim(ticks[-1] - .65, 1.45)
    ax.set_xlim(-112, 32)
    ax.set_xticks([-100, -75, -50, -25, 0, 25])
    ax.set_xticklabels([f'{v:+d}'.replace('-', MINUS) if v else '0'
                        for v in (-100, -75, -50, -25, 0, 25)])
    ax.set_xlabel("Attacker's throughput change vs. truthful twin (%)")
    ax.set_title(f'{label} OLLA cancels the lie in OMA, not in NOMA', loc='left',
                 color=TEXT, x=-.36)


if __name__ == '__main__':
    commag = '--commag' in sys.argv
    fig, ax = plt.subplots(figsize=(3.45, 1.95 if commag else 2.5))
    if commag:
        draw(ax, rows=ROWS[:2], label='(c)')
        fig.subplots_adjust(bottom=.27)
    else:
        draw(ax)
    hs = [Line2D([], [], marker='o', color=TEXT2, markerfacecolor='white', linestyle='none',
                 markersize=5, label='without OLLA'),
          Line2D([], [], marker='o', color=TEXT2, linestyle='none', markersize=5,
                 label='with OLLA')]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(.42, .0), ncol=2,
               frameon=False, handletextpad=.3, columnspacing=1.2,
               title='$N$ = 16, per-slot re-pairing; whiskers: 95% CI', title_fontsize=7)
    stem = 'fig4d_oma_contrast' + ('_commag' if commag else '')
    for ext in ('pdf', 'png'):
        fig.savefig(HERE/f'{stem}.{ext}', dpi=300)
    print('wrote', HERE/f'{stem}.pdf')
