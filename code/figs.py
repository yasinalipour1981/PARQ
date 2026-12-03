"""Figures for the manuscript (vector PDF + PNG preview). usage: python figs.py [fig names]"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(WORK, 'manuscript', 'figures'); os.makedirs(OUT, exist_ok=True)
C = dict(parq='#2a78d6', margr='#eb6834', uni='#1baf7a', pro='#6b6b6b', ref='#111111', alt='#eda100')
MK = dict(parq='o', margr='s', uni='^', pro='D')
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 8, 'axes.labelsize': 8,
    'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'lines.linewidth': 1.2, 'lines.markersize': 4.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'grid.color': '#d9d9d6', 'grid.linewidth': 0.5, 'legend.frameon': False,
    'pdf.fonttype': 42, 'savefig.dpi': 600, 'mathtext.default': 'regular', 'axes.titlelocation': 'left'})
W1, W2 = 3.33, 7.0
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight', pad_inches=0.02); fig.savefig(os.path.join(OUT, name + '.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
def lab(ax, s): ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='right')
def S(setname='qm9'): return json.load(open(f'{WORK}/results/summary_{setname}.json'))
def mae(rows, tag, k):
    v = [abs(r['m'][tag][k]) for r in rows if tag in r['m']]; return (np.mean(v), len(v)) if v else (np.nan, 0)
def cost(rows, tag): return np.mean([r['m'][tag]['cost'] for r in rows if tag in r['m']])

def fig_theory():
    t = json.load(open(f'{WORK}/results/theory.json')); rows = S(); a = np.array(t['a'])
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(wspace=0.4))
    x = np.geomspace(0.05, 4.5, 200)
    for key, ex, col, name, p, c0 in (('N', 'exactN', C['uni'], 'electron count', 4, t['cN']), ('V', 'exactV', C['margr'], r'$V_{\rm NE}$', 2, t['cV'])):
        ax[0].plot(a, t[ex], color=col); ax[0].plot(x[x < 0.9], (4.066 if key == 'V' else c0) * (x[x < 0.9] / np.pi) ** p, color=col, ls=':', lw=0.9)
        ax[0].plot(a, t['dir' + key], ls='none', marker='o', mfc='white', mec=col, ms=3.8)
    ax[0].text(0.3, 6e-7, r'$2.64\,(Zh/\pi)^4$', color=C['uni'], fontsize=7); ax[0].text(0.055, 3.5e-2, r'$4.07\,(Zh/\pi)^2$', color=C['margr'], fontsize=7)
    ax[0].text(0.62, 1.2e-4, 'electron\ncount', color=C['uni'], fontsize=7); ax[0].text(0.2, 0.2, r'$V_{\rm NE}$', color=C['margr'], fontsize=7)
    for Zeff, el in ((5.7, 'C'),):
        for res in (2, 8, 64):
            ax[0].axvline(Zeff / res, color='#b5b5b0', lw=0.4, zorder=0)
    pass
    ax[0].set(xscale='log', yscale='log', xlabel=r'$Zh$', ylabel='RMS relative error', xlim=(0.05, 4.5), ylim=(1e-7, 4))
    ax[0].legend(handles=[Line2D([], [], color='k', label='closed form'), Line2D([], [], color='k', ls=':', lw=0.9, label='leading term'),
                          Line2D([], [], ls='none', marker='o', mfc='white', mec='k', ms=3.8, label='direct lattice sums')], loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.6, ncol=2, columnspacing=0.8, fontsize=6.5)
    for i, (k, yl) in enumerate((('VNE', r'$|\Delta V_{\rm NE}|$ / hartree'), ('N', r'$|\Delta N|$ / electrons'))):
        axx = ax[i + 1]; res = np.array([2, 4, 8, 16])
        for grp, tags, col, mk, name in (('uni', ['oracleU2', 'oracleU4', 'oracleU8', 'oracleU16'], C['uni'], MK['uni'], 'lattice sum'),
                                         ('parq', ['oraclePARQ2', 'oraclePARQ4', 'oraclePARQ8'], C['parq'], MK['parq'], 'PARQ')):
            med, lo, hi, xs = [], [], [], []
            for rr, tg in zip(res, tags):
                v = np.array([abs(r['m'][tg][k]) for r in rows if tg in r['m']])
                if len(v): xs.append(rr); med.append(np.median(v)); lo.append(np.percentile(v, 10)); hi.append(np.percentile(v, 90))
            axx.fill_between(xs, lo, hi, color=col, alpha=0.18, lw=0); axx.plot(xs, med, color=col, marker=mk, label=name)
        axx.set(xscale='log', yscale='log', xlabel='points per bohr', ylabel=yl); axx.set_xticks(res); axx.set_xticklabels(res); axx.minorticks_off()
        axx.grid(True, axis='y'); axx.legend(loc='lower left' if i == 0 else 'upper right')
    for q, s in zip(ax, 'abc'): lab(q, s)
    save(fig, 'fig_theory')

def fig_pareto():
    rows = S(); from matplotlib.ticker import NullFormatter
    for r_ in rows:                                    # dipole errors in debye, as in Table 2
        for e_ in r_['m'].values(): e_['mu'] = 2.541746 * e_['mu']
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.15), gridspec_kw=dict(wspace=0.36))
    props = (('VNE', r'$V_{\rm NE}$ / hartree'), ('N', '$N$ / electrons'), ('Exc', r'$E_{\rm xc}^{\rm LDA}$ / hartree'), ('mu', 'dipole / D'))
    m2 = [t for t in rows[0]['m'] if t.startswith('M2_')]
    for axx, (k, yl) in zip(ax, props):
        axx.scatter([cost(rows, t) for t in m2], [mae(rows, t, k)[0] for t in m2], s=9, marker=MK['margr'], color=C['margr'], alpha=0.55, lw=0, label='MARGR, 2 levels')
        ml = [t for t in ('ML3', 'ML4') if not np.isnan(mae(rows, t, k)[0])]
        axx.scatter([cost(rows, t) for t in ml], [mae(rows, t, k)[0] for t in ml], s=22, marker=MK['margr'], facecolor='white', edgecolor=C['margr'], lw=1.0, label='MARGR, 3 and 4 levels')
        u = [t for t in ('U2', 'U4', 'U8', 'U16') if not np.isnan(mae(rows, t, k)[0])]
        axx.plot([cost(rows, t) for t in u], [mae(rows, t, k)[0] for t in u], color=C['uni'], marker=MK['uni'], lw=0.9, label='uniform lattice')
        p = ['PARQ2', 'PARQ4', 'PARQ8']
        axx.plot([cost(rows, t) for t in p], [mae(rows, t, k)[0] for t in p], color=C['parq'], marker=MK['parq'], lw=0.9, label='PARQ')
        pn = [t for t in ('PARQN', 'PARQN4', 'PARQN8') if not np.isnan(mae(rows, t, k)[0])]
        if pn: axx.plot([cost(rows, {'PARQN': 'PARQ2', 'PARQN4': 'PARQ4', 'PARQN8': 'PARQ8'}[t]) for t in pn], [mae(rows, t, k)[0] for t in pn], color=C['parq'], marker='*', ms=8, mec='white', mew=0.4, lw=0.9, ls=':', zorder=5, label='PARQ-N')
        if not np.isnan(mae(rows, 'proN', k)[0]): axx.axhline(mae(rows, 'proN', k)[0], color=C['pro'], ls=':', lw=0.9, label='promolecule, charge target')
        axx.axhline(mae(rows, 'promolecule', k)[0], color=C['pro'], ls='--', lw=0.8, label='promolecule only')
        axx.set(xscale='log', yscale='log', xlabel='network evaluations'); axx.set_title(yl, fontsize=8, loc='center'); axx.grid(True, axis='y'); axx.yaxis.set_minor_formatter(NullFormatter())
        for t, dx in (('U2', 1.15), ('U16', 0.45)):
            if t in u: axx.annotate(t[1:], (cost(rows, t), mae(rows, t, k)[0]), xytext=(3, 3), textcoords='offset points', fontsize=6, color='#52514e')
        axx.annotate('2', (cost(rows, 'PARQ2'), mae(rows, 'PARQ2', k)[0]), xytext=(-7, -8), textcoords='offset points', fontsize=6, color='#52514e')
        axx.annotate('8', (cost(rows, 'PARQ8'), mae(rows, 'PARQ8', k)[0]), xytext=(3, -8), textcoords='offset points', fontsize=6, color='#52514e')
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.24), columnspacing=1.1, handletextpad=0.4); ax[0].set_ylabel('mean absolute error')
    for q, s in zip(ax, 'abcd'): lab(q, s)
    save(fig, 'fig_pareto')

def fig_sweep():
    rows = S(); g = [0.02, 0.06, 0.10, 0.14, 0.18]
    def grid(k, f=np.mean, ab=False):
        return np.array([[f([abs(r['m'][f'M2_{a}_{b}'][k]) if ab else r['m'][f'M2_{a}_{b}'][k] for r in rows]) for b in (0.02, 0.06, 0.1, 0.14, 0.18)] for a in (0.02, 0.06, 0.1, 0.14, 0.18)])
    panels = [(grid('frac'), 'refined fraction $r$', '{:.3f}'), (grid('ratio'), 'network evaluations\nrelative to one-shot', '{:.3f}'),
              (grid('urea') * 1e4, 'density MAE vs one-shot\n/ $10^{-4}$ a.u.', '{:.2f}'), (grid('VNE', ab=True), '$V_{\\rm NE}$ MAE vs reference\n/ hartree', '{:.1f}')]
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.0), gridspec_kw=dict(wspace=0.28))
    for i, (axx, (M, title, fmt)) in enumerate(zip(ax, panels)):
        im = axx.imshow(M, cmap='Blues', origin='lower', vmin=M.min() - 0.25 * (M.max() - M.min()), vmax=M.max() + 0.15 * (M.max() - M.min()))
        for a in range(5):
            for b in range(5):
                axx.text(b, a, fmt.format(M[a, b]), ha='center', va='center', fontsize=5.6, color='white' if im.norm(M[a, b]) > 0.6 else '#111111')
        axx.set_xticks(range(5)); axx.set_xticklabels(g, fontsize=6); axx.set_yticks(range(5)); axx.set_yticklabels(g if i == 0 else [], fontsize=6)
        axx.set_xlabel('gradient threshold'); axx.set_title(title, fontsize=7, loc='center'); axx.tick_params(length=0)
        for sp in axx.spines.values(): sp.set_visible(False)
        lab(axx, 'abcd'[i])
    ax[0].set_ylabel('density threshold')
    save(fig, 'fig_sweep')

def fig_scatter():
    rows = S(); fig, ax = plt.subplots(2, 3, figsize=(W2, 4.3), gridspec_kw=dict(wspace=0.38, hspace=0.42))
    cols = (('VNE', r'$V_{\rm NE}$ / hartree', -1), ('Exc', r'$E_{\rm xc}^{\rm LDA}$ / hartree', -1), ('Vol', r'$V_{\rm vdW}$ / bohr$^3$', 1))
    for i, (tag, name, col, mk) in enumerate((('M2_0.01_0.01', 'MARGR, two levels', C['margr'], MK['margr']), ('PARQN' if all('PARQN' in r['m'] for r in rows) else 'PARQ2', 'PARQ-N', C['parq'], MK['parq']))):
        for j, (k, xl, sg) in enumerate(cols):
            x = np.array([r['ref'][k] for r in rows]) * sg; y = x + np.array([r['m'][tag][k] for r in rows]) * sg
            a = ax[i, j]; lo, hi = min(x.min(), y.min()), max(x.max(), y.max()); pad = 0.04 * (hi - lo)
            a.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color='#8a8a85', lw=0.7, zorder=0)
            a.scatter(x, y, s=10, marker=mk, facecolor=col, edgecolor='white', lw=0.3, alpha=0.9)
            rm = 100 * np.mean(np.abs((y - x) / x)); a.text(0.05, 0.93, f'rMAE {rm:.2f}%', transform=a.transAxes, fontsize=7, va='top')
            a.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad), xlabel=('−' if sg < 0 else '') + 'reference ' + xl, ylabel=('−' if sg < 0 else '') + 'predicted ' + xl.split(' /')[0]); a.set_aspect('equal')
            if j == 0: a.set_title(name, fontsize=8, color=col, fontweight='bold')
            lab(a, 'abcdef'[3 * i + j])
    save(fig, 'fig_scatter')


def fig_concept():
    import torch
    from core import read_wfn, wfn_density, Promolecule, Lattice, CubeFeatures, LatticeField, cubes_to_array, becke_grid, GED, DEV, F64
    w = read_wfn(f'{GED}/training_wfns/qm9/dsgdb9nsd_000140_sp.wfn'); Z, R = w['Z'], w['R']; rho = wfn_density(w); pro = Promolecule(Z, R); lat = Lattice(R)
    c = lat.all_cubes(0); P0 = lat.points(0, c); Pt = torch.as_tensor(P0.reshape(-1, 3), device=DEV)
    ex = rho(Pt).view(-1, 8, 8, 8); pv = pro(Pt).view(-1, 8, 8, 8); Aex = cubes_to_array(lat, 0, c, ex); Ad = cubes_to_array(lat, 0, c, ex - pv)
    f = LatticeField(Ad, lat.start, 0.5); fdir = LatticeField(Aex, lat.start, 0.5)
    a = 4                                                     # nitrogen atom; lattice row nearest to it, along x
    jk = np.round((R[a, 1:] - lat.start[1:]) / 0.5).astype(int); yz = lat.start[1:] + 0.5 * jk
    x = np.linspace(R[a, 0] - 2.6, R[a, 0] + 2.6, 2001); line = np.stack([x, np.full_like(x, yz[0]), np.full_like(x, yz[1])], 1)
    r_ex = rho(line).cpu().numpy(); r_pro = pro(line).cpu().numpy(); d_sp = f(line).cpu().numpy(); r_dir = fdir(line).cpu().numpy()
    xi = lat.start[0] + 0.5 * np.arange(Aex.shape[0]); m = (xi > x[0]) & (xi < x[-1]); si = Aex[m, jk[0], jk[1]]; sd = Ad[m, jk[0], jk[1]]
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(wspace=0.36, width_ratios=[1, 1, 0.95]))
    xr = x - R[a, 0]
    ax[0].plot(xr, r_ex, color=C['ref'], label='reference density'); ax[0].plot(xr, np.maximum(r_dir, 1e-4), color=C['uni'], lw=1.0, label='spline through the samples')
    ax[0].plot(xi[m] - R[a, 0], si, ls='none', marker='o', mfc='white', mec=C['uni'], label='lattice samples, 2 per bohr')
    ax[0].set(yscale='log', xlabel='distance along lattice row / bohr', ylabel=r'$\rho$ / a.u.', ylim=(3e-2, 3e2)); ax[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.4, fontsize=6.3)
    ax[1].plot(xr, r_ex - r_pro, color=C['ref'], label=r'reference residual'); ax[1].plot(xr, d_sp, color=C['parq'], lw=1.0, label='spline through the samples')
    ax[1].plot(xi[m] - R[a, 0], sd, ls='none', marker='o', mfc='white', mec=C['parq'], label='residual samples')
    ax[1].axhline(0, color='#b5b5b0', lw=0.5, zorder=0)
    ax[1].set(xlabel='distance along lattice row / bohr', ylabel=r'$\rho-\rho_{\rm pro}$ / a.u.'); ax[1].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.4, fontsize=6.3)
    # panel c: points of the two quadratures in the plane of the lattice layer through the atom
    Pb, Wb = becke_grid(w, 1e-8, (50, 194)); zc = yz[1]; sel = np.abs(Pb[:, 2] - zc) < 0.08
    gx = lat.start[0] + 0.5 * np.arange(Aex.shape[0]); gy = lat.start[1] + 0.5 * np.arange(Aex.shape[1]); GX, GY = np.meshgrid(gx, gy, indexing='ij')
    ax[2].scatter(GX, GY, s=5, marker='s', color=C['uni'], lw=0, label='lattice (network output)')
    ax[2].scatter(Pb[sel, 0], Pb[sel, 1], s=1.2, color=C['parq'], lw=0, label='atom-centered quadrature')
    near = np.abs(R[:, 2] - zc) < 1.2; ax[2].scatter(R[near, 0], R[near, 1], s=14, marker='+', color=C['ref'], lw=0.8)
    cx, cy = R[a, 0], R[a, 1]; ax[2].set(xlim=(cx - 3.2, cx + 3.2), ylim=(cy - 3.2, cy + 3.2), xlabel='x / bohr', ylabel='y / bohr'); ax[2].set_aspect('equal')
    ax[2].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=6.3, markerscale=2.2, handletextpad=0.2)
    for q, s in zip(ax, 'abc'): lab(q, s)
    save(fig, 'fig_concept')

def fig_tpe():
    import matplotlib.image as mpimg
    from matplotlib.colors import LinearSegmentedColormap
    d = np.load(f'{WORK}/results/tpe_slice.npz'); t = json.load(open(f'{WORK}/results/tpe.json')); a = d['a']
    st = json.load(open(f'{WORK}/results/tpe3d/stats.json')); CL = st['clim']
    fig = plt.figure(figsize=(W2, 4.75)); gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.88], hspace=0.22, wspace=0.03, left=0.02, right=0.98, top=0.95, bottom=0.09)
    names = (('reference', 'Reference'), ('lattice2', 'Lattice, 2 points per bohr'), ('margr', 'MARGR, two levels'), ('parq', 'PARQ'))
    for k, (key, title) in enumerate(names):
        ax = fig.add_subplot(gs[0, k]); im = mpimg.imread(f'{WORK}/results/tpe3d/{key}.png'); hh, ww = im.shape[:2]
        ax.imshow(im[int(0.09 * hh):int(0.9 * hh), int(0.06 * ww):int(0.94 * ww)]); ax.axis('off'); ax.set_title(title, fontsize=8, loc='center', pad=2)
        ax.text(0.02, 0.98, 'abcd'[k], transform=ax.transAxes, fontsize=9, fontweight='bold', va='top')
        if key in st['stats']: ax.text(0.5, -0.03, f"RMS {st['stats'][key]['rms']:.3f} bohr", transform=ax.transAxes, ha='center', va='top', fontsize=7)
    cmap = LinearSegmentedColormap.from_list('div', ['#1d4e9e', '#7fa6dc', '#dcdcd8', '#e59a8f', '#b3261e'])
    sub = gs[1, :].subgridspec(1, 3, width_ratios=[0.9, 1.0, 1.25], wspace=0.42)
    cax = fig.add_axes([0.075, 0.30, 0.012, 0.15]); cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-CL, CL), cmap=cmap), cax=cax, ticks=[-CL, 0, CL])
    cb.ax.tick_params(labelsize=6.5, length=2); cb.ax.yaxis.set_ticks_position('left'); cb.outline.set_linewidth(0.4)
    fig.text(0.125, 0.375, 'distance of the surface' + chr(10) + 'from the reference' + chr(10) + 'surface / bohr' + chr(10) + '(positive: outside)', fontsize=6.8, va='center')
    ax1 = fig.add_subplot(sub[0, 1]); ax2 = fig.add_subplot(sub[0, 2])
    dev = np.abs(d['MARGR'] - d['ref']) * (np.abs(d['ref'] - 0.1) < 0.03); i0, j0 = np.unravel_index(np.argmax(dev), dev.shape); cx, cy = a[i0], a[j0]
    ax1.contourf(a, a, np.log10(np.maximum(d['ref'], 1e-4)).T, levels=np.linspace(-3.5, 0.5, 9), cmap='Greys', alpha=0.3)
    for k, col in (('ref', C['ref']), ('MARGR', C['margr']), ('PARQ', C['parq'])):
        ax1.contour(a, a, d[k].T, levels=[0.1], colors=[col], linewidths=1.4 if k == 'ref' else 1.1)
    ax1.set(xlim=(cx - 1.6, cx + 1.6), ylim=(cy - 1.6, cy + 1.6), xlabel='in-plane coordinate / bohr', ylabel='in-plane coordinate / bohr'); ax1.set_aspect('equal')
    ax1.legend(handles=[Line2D([], [], color=C['ref'], label='reference'), Line2D([], [], color=C['margr'], label='MARGR'), Line2D([], [], color=C['parq'], label='PARQ')],
               loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=0.9, handlelength=1.3, fontsize=6.8)
    ax1.text(-0.3, 1.12, 'e', transform=ax1.transAxes, fontsize=9, fontweight='bold')
    meth = [('U2', 'Lattice, 2', C['uni']), ('U4', 'Lattice, 4', C['uni']), ('MARGR', 'MARGR', C['margr']), ('PARQ', 'PARQ', C['parq'])]
    y = np.arange(len(meth))[::-1]
    for iso, off, mk, fill in (('0.1', 0.17, 'o', True), ('0.002', -0.17, 's', False)):
        for (k, name, col), yy in zip(meth, y):
            v = t['iso'][iso][k]; ax2.plot([v['rms'], v['max']], [yy + off] * 2, color=col, lw=0.8)
            ax2.plot(v['rms'], yy + off, marker=mk, color=col, mfc=col if fill else 'white', ms=5); ax2.plot(v['max'], yy + off, marker='|', color=col, ms=6)
    ax2.set_yticks(y); ax2.set_yticklabels([m[1] for m in meth]); ax2.set(xscale='log', xlabel='isosurface displacement / bohr', ylim=(-0.6, 3.6), xlim=(0.02, 1.0)); ax2.grid(True, axis='x')
    ax2.legend(handles=[Line2D([], [], ls='none', marker='o', color='#52514e', label='0.1 au, RMS'), Line2D([], [], ls='none', marker='s', mfc='white', color='#52514e', label='0.002 au, RMS'),
                        Line2D([], [], ls='none', marker='|', color='#52514e', label='maximum')], loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=6.8, columnspacing=0.8, handletextpad=0.2)
    ax2.text(-0.33, 1.12, 'f', transform=ax2.transAxes, fontsize=9, fontweight='bold')
    save(fig, 'fig_tpe')

if __name__ == '__main__':
    names = sys.argv[1:] or ['concept', 'theory', 'sweep', 'pareto', 'scatter', 'tpe']
    for n in names: globals()['fig_' + n](); print('saved', n)
