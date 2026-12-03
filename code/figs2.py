"""Timing figure and TOC graphic. usage: python figs2.py [time] [toc]"""
import sys, os, json, numpy as np
from figs import *
import matplotlib.image as mpimg

def fig_time():
    T = json.load(open(f'{WORK}/results/timing_qm9.json')); B = json.load(open(f'{WORK}/results/timing_big.json')) if os.path.exists(f'{WORK}/results/timing_big.json') else {}
    allT = list(T.values()) + list(B.values()); nat = np.array([t['nat'] for t in allT])
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw=dict(wspace=0.38, width_ratios=[1.45, 1]))
    series = (('U4', 'uniform lattice, 4 points per bohr', C['uni'], MK['uni'], True), ('M2_0.01', 'MARGR, two levels', C['margr'], MK['margr'], True),
              ('ML4', 'MARGR, four levels', C['margr'], MK['margr'], False), ('PARQ_G2', 'PARQ', C['parq'], MK['parq'], True))
    xs = np.array([nat.min(), nat.max()])
    for k, name, col, mk, fill in series:
        y = 1e3 * np.array([t[k] for t in allT]); p = np.polyfit(nat, y, 1)
        ax[0].scatter(nat, y, s=9, marker=mk, facecolor=col if fill else 'white', edgecolor=col, lw=0.7, label=name, alpha=0.85)
        pass
    ax[0].set(xlabel='number of atoms', ylabel='wall-clock time per molecule / ms', yscale='log'); ax[0].grid(True, axis='y')
    ax[0].legend(loc='lower center', bbox_to_anchor=(0.42, 1.0), ncol=2, columnspacing=1.0, handletextpad=0.3, fontsize=6.8)
    tv = list(T.values()); parts = {k: np.mean([t['PARQ_G2_parts'][k] for t in tv]) for k in tv[0]['PARQ_G2_parts']}; tot = sum(parts.values())
    groups = (('features and network', parts['features'] + parts['network']), ('spline coefficients', parts['spline']), ('atom-centered grid', parts['grid']),
              ('promolecule and spline\nat grid points', parts['reconstruct']), ('property sums', parts['properties']))
    y = np.arange(len(groups))[::-1]; v = [100 * g[1] / tot for g in groups]
    ax[1].barh(y, v, height=0.55, color=C['parq'], edgecolor='white', lw=0.8)
    for yy, vv in zip(y, v): ax[1].text(vv + 1.5, yy, f'{vv:.0f}%', va='center', fontsize=7)
    ax[1].set_yticks(y); ax[1].set_yticklabels([g[0] for g in groups]); ax[1].set(xlabel='share of PARQ time / %', xlim=(0, max(v) * 1.25)); ax[1].tick_params(axis='y', length=0)
    lab(ax[0], 'a'); ax[1].text(-0.62, 1.04, 'b', transform=ax[1].transAxes, fontsize=9, fontweight='bold', va='bottom')
    save(fig, 'fig_time')

def fig_toc():
    rows = S(); fig = plt.figure(figsize=(3.25, 1.75))
    axm = fig.add_axes([0.0, 0.0, 0.47, 1.0]); im = mpimg.imread(f'{WORK}/results/tpe3d/reference.png'); hh, ww = im.shape[:2]
    axm.imshow(im[int(0.1 * hh):int(0.9 * hh), int(0.08 * ww):int(0.92 * ww)]); axm.axis('off')
    ax = fig.add_axes([0.63, 0.24, 0.35, 0.56]); res = [2, 4, 8]
    lat = [mae(rows, f'oracleU{r}', 'VNE')[0] for r in res]; pq = [mae(rows, f'oraclePARQ{r}', 'VNE')[0] for r in res]
    ax.plot(res, lat, color=C['uni'], marker=MK['uni'], ms=4); ax.plot(res, pq, color=C['parq'], marker=MK['parq'], ms=4)
    ax.set(xscale='log', yscale='log'); ax.set_xticks(res); ax.set_xticklabels(res); ax.minorticks_off(); ax.tick_params(labelsize=6)
    ax.set_xlabel('lattice points per bohr', fontsize=6.5, labelpad=1); ax.set_ylabel('error of $V_{\\rm NE}$ / hartree', fontsize=6.5, labelpad=1)
    ax.text(2.1, lat[0] * 0.16, 'lattice sum', color=C['uni'], fontsize=6.5); ax.text(2.6, pq[0] * 1.5, 'PARQ', color=C['parq'], fontsize=6.5, fontweight='bold')
    fig.text(0.72, 0.9, 'exact density, QM9', fontsize=6.5, ha='center')
    fig.savefig(os.path.join(OUT, 'toc.pdf')); fig.savefig(os.path.join(OUT, 'toc.png'), dpi=300); plt.close(fig)

if __name__ == '__main__':
    for n in (sys.argv[1:] or ['time', 'toc']): globals()['fig_' + n](); print('saved', n)
