"""Revised theory figure (four panels: hydrogen-like, Gaussian, QM9 oracle V_NE and N). usage: python figs3.py"""
import json, numpy as np
from figs import *

def fig_theory():
    t = json.load(open(f'{WORK}/results/theory.json')); rows = S(); a = np.array(t['a']); gb = np.array(t['gb'])
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.1), gridspec_kw=dict(wspace=0.5))
    cn, cv = C['uni'], C['margr']
    # (a) hydrogen-like density
    x = np.geomspace(0.05, 0.9, 50)
    ax[0].plot(a, t['exactN'], color=cn); ax[0].plot(a, t['exactV'], color=cv)
    ax[0].plot(x, t['cN'] * (x / np.pi) ** 4, color=cn, ls=':', lw=0.9); ax[0].plot(x, t['cV'] * (x / np.pi) ** 2, color=cv, ls=':', lw=0.9)
    ax[0].plot(a, t['dirN'], ls='none', marker='o', mfc='white', mec=cn, ms=3.4); ax[0].plot(a, t['dirV'], ls='none', marker='o', mfc='white', mec=cv, ms=3.4)
    ax[0].text(0.22, 4e-7, r'$2.64\,(Zh/\pi)^4$', color=cn, fontsize=6.3); ax[0].text(0.15, 3e-4, r'$4.07\,(Zh/\pi)^2$', color=cv, fontsize=6.3)
    for res in (2, 8, 64): ax[0].axvline(5.7 / res, color='#b5b5b0', lw=0.4, zorder=0)
    ax[0].set(xscale='log', yscale='log', xlabel=r'$Zh$', ylabel='RMS relative error', xlim=(0.05, 4.5), ylim=(1e-7, 6)); ax[0].set_title('hydrogen-like $1s$', fontsize=7.5, loc='center')
    # (b) Gaussian density
    xg = np.geomspace(0.25, 1.4, 60)
    ax[1].plot(gb, np.maximum(t['gexactN'], 1e-30), color=cn, label='electron count'); ax[1].plot(gb, t['gexactV'], color=cv, label=r'$V_{\rm NE}$')
    ax[1].plot(xg, t['gcV'] * xg ** 2, color=cv, ls=':', lw=0.9)
    mk = np.array(t['gdirN']) > 3e-15
    ax[1].plot(gb[mk], np.array(t['gdirN'])[mk], ls='none', marker='o', mfc='white', mec=cn, ms=3.4); ax[1].plot(gb, t['gdirV'], ls='none', marker='o', mfc='white', mec=cv, ms=3.4)
    ax[1].text(0.6, 4e-3, r'$0.206\,\alpha h^2$', color=cv, fontsize=6.3); ax[1].text(0.95, 2e-10, r'$\sqrt{6}\,e^{-\pi^2/\alpha h^2}$', color=cn, fontsize=6.3)
    ax[1].set(xscale='log', yscale='log', xlabel=r'$\sqrt{\alpha}\,h$', xlim=(0.22, 3.3), ylim=(1e-14, 6)); ax[1].set_title('Gaussian', fontsize=7.5, loc='center')
    ax[1].set_xticks([0.3, 1, 3]); ax[1].set_xticklabels(['0.3', '1', '3']); ax[1].minorticks_off()
    fig.legend(handles=[Line2D([], [], color=cn, label='electron count'), Line2D([], [], color=cv, label=r'$V_{\rm NE}$'), Line2D([], [], color='k', label='closed form'),
                        Line2D([], [], color='k', ls=':', lw=0.9, label='leading term'), Line2D([], [], ls='none', marker='o', mfc='white', mec='k', ms=3.4, label='direct lattice sums')],
               loc='upper left', bbox_to_anchor=(0.07, 1.13), ncol=5, columnspacing=1.0, handlelength=1.5, fontsize=6.5)
    # (c, d) QM9 oracle runs
    for i, (k, yl) in enumerate((('VNE', r'$|\Delta V_{\rm NE}|$ / hartree'), ('N', r'$|\Delta N|$ / electrons'))):
        axx = ax[i + 2]; res = np.array([2, 4, 8, 16])
        for tags, col, mk_, name in ((['oracleU2', 'oracleU4', 'oracleU8', 'oracleU16'], C['uni'], MK['uni'], 'lattice sum'), (['oraclePARQ2', 'oraclePARQ4', 'oraclePARQ8'], C['parq'], MK['parq'], 'PARQ')):
            med, lo, hi, xs = [], [], [], []
            for rr, tg in zip(res, tags):
                v = np.array([abs(r['m'][tg][k]) for r in rows if tg in r['m']])
                if len(v): xs.append(rr); med.append(np.median(v)); lo.append(np.percentile(v, 10)); hi.append(np.percentile(v, 90))
            axx.fill_between(xs, lo, hi, color=col, alpha=0.18, lw=0); axx.plot(xs, med, color=col, marker=mk_, ms=4, label=name)
        axx.set(xscale='log', yscale='log', xlabel='points per bohr', ylabel=yl); axx.set_xticks(res); axx.set_xticklabels(res); axx.minorticks_off(); axx.grid(True, axis='y')
        axx.set_title('QM9, exact samples', fontsize=7.5, loc='center')
    ax[2].legend(loc='lower left', fontsize=6.3, handlelength=1.4)
    for q, s in zip(ax, 'abcd'): q.text(-0.3, 1.04, s, transform=q.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right')
    save(fig, 'fig_theory')

if __name__ == '__main__':
    fig_theory(); print('saved theory')
