"""Generate manuscript/numbers.tex, table_main.tex and table_budget.tex from results; every number and every
data-dependent sentence of the manuscript comes from here."""
import json, os, re, glob, numpy as np
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); MS = os.path.join(WORK, 'manuscript'); BS = chr(92); os.makedirs(MS, exist_ok=True)
rows = json.load(open(f'{WORK}/results/summary_qm9.json')); D2 = 2.541746; rng = np.random.default_rng(0)
def has(tag, rr=None): return [r for r in (rr or rows) if tag in r['m']]
def vals(tag, k, rr=None, ab=True):
    v = np.array([r['m'][tag][k] for r in has(tag, rr) if r['m'][tag].get(k) is not None], float); return np.abs(v) if ab else v
def mae(tag, k, rr=None): v = vals(tag, k, rr); return v.mean() if len(v) else np.nan
def rel(tag, k, rr=None):
    v = [abs(r['m'][tag][k] / r['ref'][k]) for r in has(tag, rr)]; return 100 * np.mean(v) if v else np.nan
def cost(tag, rr=None): v = [r['m'][tag]['cost'] for r in has(tag, rr)]; return np.mean(v) if v else np.nan
def f(x, sig=2):
    if x is None or (isinstance(x, float) and np.isnan(x)): return '??'
    if x == 0: return '0'
    d = sig - 1 - int(np.floor(np.log10(abs(x)))); return f'{round(x, d):.{max(d, 0)}f}'
def f3(x): return f(x, 3 if abs(x) >= 100 else 2)
def fi(x): return f'{int(round(x))}'
def fac(x): return f(x) if x < 10 else fi(x)
def paired(t1, t2, k, rr=None):
    """wins of t1 over t2 (smaller |error|), paired mean difference of |errors| (t1 - t2) with 95% bootstrap interval."""
    rr = [r for r in (rr or rows) if t1 in r['m'] and t2 in r['m']]; a = np.array([abs(r['m'][t1][k]) for r in rr]); b = np.array([abs(r['m'][t2][k]) for r in rr]); d = a - b
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return int((a < b).sum()), len(d), d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
sub = has('U16'); N = {}; M2 = 'M2_0.01_0.01'
# ---- oracle (integration error)
for q, res in dict(a='2', b='4', c='8', d='16').items():
    rr = sub if res == '16' else rows
    N['oVU' + q] = f3(mae('oracleU' + res, 'VNE', rr)); N['oVU' + q + 'rel'] = f(rel('oracleU' + res, 'VNE', rr)); N['oNU' + q] = f(mae('oracleU' + res, 'N', rr))
_l = [mae('oracleU2', 'VNE'), mae('oracleU4', 'VNE'), mae('oracleU8', 'VNE'), mae('oracleU16', 'VNE', sub)]; N['oVUmin'] = f(min(_l)); N['oVUmax'] = f(max(_l), 3)
N['fracWorse'] = fi(100 * np.mean([abs(r['m']['oracleU4']['VNE']) > abs(r['m']['oracleU2']['VNE']) for r in rows]))
for k, key in (('N', 'N'), ('VNE', 'V')):
    for q, (r1, r2, rr) in dict(a=('2', '4', rows), b=('4', '8', rows), c=('8', '16', sub)).items():
        N['ord' + key + q] = '%.1f' % np.log2(mae('oracleU' + r1, k, rr) / mae('oracleU' + r2, k, rr))
N['oVUcsub'] = f(mae('oracleU8', 'VNE', sub)); N['oNUcsub'] = f(mae('oracleU8', 'N', sub))   # 8 points per bohr on the molecules that also have 16
for q, tag in zip('abc', ('oracleML2', 'oracleML3', 'oracleML4')): N['oVM' + q] = f3(mae(tag, 'VNE', sub if tag.endswith('4') else rows))
for q, res in zip('abc', '248'):
    N['oVP' + q] = f(mae('oraclePARQ' + res, 'VNE')); N['oNP' + q] = f(mae('oraclePARQ' + res, 'N')); N['mVP' + q] = f(mae('PARQ' + res, 'VNE')); N['mNP' + q] = f(mae('PARQ' + res, 'N'))
N['oVParel'] = f(rel('oraclePARQ2', 'VNE')); N['oEPa'] = f(mae('oraclePARQ2', 'Exc')); N['oWPa'] = f(mae('oraclePARQ2', 'Vol')); N['oWParel'] = f(rel('oraclePARQ2', 'Vol'))
N['oWUa'] = f(mae('oracleU2', 'Vol')); N['oWMa'] = f(mae('oracleML2', 'Vol'))
N['oVgain'] = fi(mae('oracleU2', 'VNE') / mae('oraclePARQ2', 'VNE')); N['oNgain'] = fi(mae('oracleU2', 'N') / mae('oraclePARQ2', 'N'))
N['oVPcat'] = f(mae('oraclePARQ2catmull', 'VNE')); N['oVPlin'] = f(mae('oraclePARQ2linear', 'VNE')); N['oVdir'] = f(mae('oraclePARQ2direct', 'VNE'), 3)
# ---- network density
PR = (('V', 'VNE', 1), ('N', 'N', 1), ('E', 'Exc', 1), ('D', 'mu', D2), ('W', 'Vol', 1))
for key, k, sc in PR:
    N[f'm{key}Pa'] = f(sc * mae('PARQ2', k)); N[f'm{key}Ma'] = f3(sc * mae(M2, k)); N[f'm{key}pro'] = f3(sc * mae('promolecule', k)); N[f'sub{key}Pa'] = f(sc * mae('PARQ2', k, sub))
    if key != 'W': N[f'g{key}two'] = fac(mae(M2, k) / mae('PARQ2', k))
N['mVMb'] = f(mae('ML3', 'VNE')); N['mVMc'] = f(mae('ML4', 'VNE', sub))
N['cPa'] = fi(cost('PARQ2')); N['cMa'] = fi(cost(M2)); N['cMb'] = fi(cost('ML3')); N['cMc'] = fi(cost('ML4', sub)); N['subcPa'] = fi(cost('PARQ2', sub))
m2 = [t for t in rows[0]['m'] if t.startswith('M2_')]; cc = [cost(t) for t in m2]; N['cMamin'] = fi(min(cc)); N['cMamax'] = fi(max(cc))
N['gCtwo'] = f(cost('PARQ2') / cost(M2)); N['gCfour'] = '1/' + fi(cost('ML4', sub) / cost('PARQ2', sub))
g5 = [f'M2_{a}_{b}' for a in (0.02, 0.06, 0.1, 0.14, 0.18) for b in (0.02, 0.06, 0.1, 0.14, 0.18)]
fr = [np.mean(vals(t, 'frac')) for t in g5]; ra = [np.mean(vals(t, 'ratio')) for t in g5]; vv = [mae(t, 'VNE') for t in g5]
N['swFmin'] = f(100 * min(fr)) + BS + '%'; N['swFmax'] = f(100 * max(fr)) + BS + '%'; N['swRmin'] = f(100 * min(ra)) + BS + '%'; N['swRmax'] = f(100 * max(ra)) + BS + '%'
N['swVmin'] = fi(min(vv)); N['swVmax'] = fi(max(vv))
sci = lambda x, e: '$%.1f' % (x * 10 ** e) + BS + 'times10^{-%d}$' % e
N['dPa'] = sci(mae('PARQ2', 'mae4'), 4); N['dOPa'] = sci(mae('oraclePARQ2', 'mae4'), 5); N['dUb'] = sci(np.mean([r['mae4_U4'] for r in rows]), 4); N['dMa'] = sci(mae(M2, 'mae4'), 4)
N['xPa'] = f(mae('PARQ2', 'dExPBE')); N['xOPa'] = f(mae('oraclePARQ2', 'dExPBE'))
sg = lambda x: ('$+$' if x >= 0 else '$-$') + '%.2f' % abs(x)
N['mNprosigned'] = sg(vals('promolecule', 'N', ab=False).mean()); N['mNPasigned'] = sg(vals('PARQ2', 'N', ab=False).mean())
N['refNfrac'] = '%.1f' % (100 * np.mean([r['ref']['N'] / r['nelec'] for r in rows]))
r140 = [r for r in rows if '000140' in r['name']][0]; N['reproVlat'] = '%.1f' % abs(r140['ref']['VNE'] + r140['m']['U4']['VNE'])
eV = lambda res: 4.066 * (5.7 / res / np.pi) ** 2
N['thC'] = f(100 * eV(8)) + BS + '%'; N['thCfine'] = f(100 * eV(64)) + BS + '%'; N['thCabs'] = f(eV(8) * 2 * 6 * 5.7); N['thCfineabs'] = f(eV(64) * 2 * 6 * 5.7)
N['rVPa'] = f(rel('PARQ2', 'VNE')); N['rEPa'] = f(rel('PARQ2', 'Exc')); N['rWPa'] = f(rel('PARQ2', 'Vol'))
# ---- per-molecule error budget (eq 9): total, integration (oracle run), model (network run minus oracle run)
def budget(tag, otag, k, rr=None):
    rr = [r for r in (rr or rows) if tag in r['m'] and otag in r['m']]; t = np.array([r['m'][tag][k] for r in rr]); o = np.array([r['m'][otag][k] for r in rr])
    return np.abs(t).mean(), np.abs(o).mean(), np.abs(t - o).mean()
B = [('Lattice, 2 points per bohr', 'U2', 'oracleU2'), ('Lattice, 4', 'U4', 'oracleU4'), ('Lattice, 8', 'U8', 'oracleU8'), ('MARGR, 2 levels (0.01)', M2, 'oracle' + M2),
     ('MARGR, 3 levels', 'ML3', 'oracleML3'), ('PARQ, 2', 'PARQ2', 'oraclePARQ2'), ('PARQ, 4', 'PARQ4', 'oraclePARQ4'), ('PARQ, 8', 'PARQ8', 'oraclePARQ8')]
L = [BS + 'begin{tabular}{lrrrrrr}', BS + 'toprule', ' & ' + BS + 'multicolumn{3}{c}{$V_{' + BS + 'mathrm{NE}}$} & ' + BS + 'multicolumn{3}{c}{$E_{' + BS + 'mathrm{xc}}^{' + BS + 'mathrm{LDA}}$} ' + BS * 2,
     'Scheme & Total & Integration & Model & Total & Integration & Model ' + BS * 2, BS + 'midrule']
for lab_, t, o in B:
    bv, be = budget(t, o, 'VNE'), budget(t, o, 'Exc'); L.append(f"{lab_} & {f3(bv[0])} & {f3(bv[1])} & {f3(bv[2])} & {f(be[0])} & {f(be[1])} & {f(be[2])} " + BS * 2)
L += [BS + 'bottomrule', BS + 'end{tabular}']; open(os.path.join(MS, 'table_budget.tex'), 'w').write('\n'.join(L))
bp = budget('PARQ2', 'oraclePARQ2', 'VNE'); N['bVmod'] = f(bp[2]); N['bVint'] = f(bp[1]); N['modelratio'] = fac(bp[2] / bp[1])
bu = budget('U8', 'oracleU8', 'VNE'); N['bVintUc'] = f(bu[1]); N['bVmodUc'] = f(bu[2])
# ---- charge-constrained PARQ (PARQ-N) and the controls requested in review
for key, k, sc in PR:
    N[f'm{key}Pn'] = f(sc * mae('PARQN', k)); N[f'sub{key}Pn'] = f(sc * mae('PARQN', k, sub)); N[f'm{key}Mc'] = f(sc * mae('ML4', k, sub))
    if key != 'W': N[f'g{key}pro'] = fac(mae('promolecule', k) / mae('PARQN', k))
N['xPn'] = f(mae('PARQN', 'dExPBE')); lam = vals('PARQN', 'lam', ab=False); N['lamN'] = '%.2f' % lam.mean(); N['lamNsd'] = '%.2f' % lam.std()
N['mWUc'] = f(mae('U8', 'Vol')); N['mWUd'] = f(mae('U16', 'Vol', sub))
N['mVPnall'] = f(mae('PARQNall', 'VNE')); N['mWPnall'] = f(mae('PARQNall', 'Vol')); N['mVPndep'] = f(mae('PARQNdep', 'VNE')); N['mWPndep'] = f(mae('PARQNdep', 'Vol'))
both = [r for r in rows if 'PARQN' in r['m'] and 'PARQ2' in r['m']]; dW = np.array([r['m']['PARQN']['Vol'] - r['m']['PARQ2']['Vol'] for r in both]); N['dWpair'] = f(np.abs(dW).mean())
for q, other, rr in (('c', 'ML4', sub), ('a', M2, rows)):
    for key, k, sc in PR: w_, n_, *_ = paired('PARQN', other, k, rr); N[f'win{key}{q}'] = str(w_)
w_, n_, dm, lo, hi = paired('PARQN', 'ML4', 'Vol', sub)
sgn = lambda x: f(x) if x >= 0 else '$-$' + f(-x)
N['volcisentence'] = ('For the volume the paired mean difference of the absolute errors is %s bohr$^3$ in favor of PARQ-N, with a 95' + BS + '%% bootstrap interval from %s to %s bohr$^3$, so on 20 molecules this difference is %s.') % (
    sgn(-dm), sgn(-hi), sgn(-lo), 'significant' if hi < 0 else 'not significant')
stat = [r['stat']['stat2'] for r in rows if 'stat' in r and 'stat2' in r['stat']]
if not stat: N['negdensitysentence'] = ''
elif min(s['min_parq'] for s in stat) >= 0: N['negdensitysentence'] = 'The reconstructed density is non-negative at all quadrature points of all molecules, with and without the constraint.'
else:
    _a, _b = sgn(min(s['min_parq'] for s in stat)), sgn(min(s['min_parqn'] for s in stat)); _c, _d = sgn(np.mean([s['neg_parq'] for s in stat])), sgn(np.mean([s['neg_parqn'] for s in stat]))
    N['negdensitysentence'] = (('The reconstructed density is negative at %s' + BS + '%% of the quadrature points on average, where the spline undershoots. ') % f(100 * np.mean([s['frac_neg'] for s in stat]))) + (
        ('Its minimum over all molecules is %s au and its negative part integrates to %s electrons per molecule on average, with and without the constraint.' % (_a, _c)) if (_a, _c) == (_b, _d) else
        ('Its minimum over all molecules is %s au without the constraint and %s au with it, and the negative part integrates to %s and %s electrons per molecule on average in the two cases.' % (_a, _b, _c, _d)))
if has('proN'):
    for key, k, sc in PR: N[f'm{key}proN'] = f3(sc * mae('proN', k))
    rr = [r for r in rows if 'proN' in r['m'] and 'PARQN' in r['m']]
    g = {key: mae('proN', k, rr) / mae('PARQN', k, rr) for key, k, sc in PR}
    N['proNsentence'] = ('The promolecule scaled to $N_{' + BS + 'mathrm{t}}$, with no network, gives %s hartree in $V_{' + BS + 'mathrm{NE}}$, %s hartree in $E_{' + BS + 'mathrm{xc}}^{' + BS + 'mathrm{LDA}}$, and %s bohr$^3$ in the volume (Table~' + BS + 'ref{tab:main}), '
        'with the same error of the count as PARQ-N. PARQ-N is more accurate by factors of %s, %s, and %s in these three properties, so these improvements come from the spatial information of the network and not from the target. '
        'Uniform scaling is a poor use of the target, because it also removes density from the cores, but it is the simplest control that needs no network.') % (
        N['mVproN'], N['mEproN'], N['mWproN'], fac(g['V']), fac(g['E']), fac(g['W']))
    N['mDPaz'] = f(D2 * mae('PARQ2', 'mu0')); N['mDPnz'] = f(D2 * mae('PARQN', 'mu0'))
    N['conclcontrol'] = ('A promolecule scaled to the same target, with no network, is less accurate by factors of %s and %s in these two energies, so the gain is the contribution of the network.' % (fac(g['V']), fac(g['E'])))
if has('PARQN4') and has('PARQN8'):
    rr = [r for r in rows if all(t in r['m'] for t in ('PARQN', 'PARQN4', 'PARQN8'))]
    for q, t in (('b', 'PARQN4'), ('c', 'PARQN8')):
        for key, k, sc in PR: N[f'm{key}Pn{q}'] = f(sc * mae(t, k, rr))
    best = {key: min(('PARQN', 'PARQN4', 'PARQN8'), key=lambda t: mae(t, k, rr)) for key, k, sc in PR if key != 'N'}
    name = {'PARQN': '2', 'PARQN4': '4', 'PARQN8': '8'}; bl = [name[best[q]] for q in 'VEDW']
    bestsent = ('After the correction of the count the network for %s points per bohr is thus the best of the three for all four properties.' % bl[0]) if len(set(bl)) == 1 else (
        ('After the correction of the count the best network is the one for %s points per bohr for $V_{' + BS + 'mathrm{NE}}$, %s for $E_{' + BS + 'mathrm{xc}}^{' + BS + 'mathrm{LDA}}$, %s for the dipole moment, and %s for the volume.') % tuple(bl))
    N['parqnressentence'] = ('The constraint was also applied to the networks for 4 and 8 points per bohr (Table~' + BS + 'ref{tab:main}, %d molecules). They give %s and %s hartree in $V_{' + BS + 'mathrm{NE}}$, %s and %s hartree in $E_{' + BS + 'mathrm{xc}}^{' + BS + 'mathrm{LDA}}$, %s and %s D, and %s and %s bohr$^3$, '
        'against %s, %s, %s, and %s for 2 points per bohr on the same molecules. %s') % (
        len(rr), N['mVPnb'], N['mVPnc'], N['mEPnb'], N['mEPnc'], N['mDPnb'], N['mDPnc'], N['mWPnb'], N['mWPnc'], f(mae('PARQN', 'VNE', rr)), f(mae('PARQN', 'Exc', rr)), f(D2 * mae('PARQN', 'mu', rr)), f(mae('PARQN', 'Vol', rr)),
        bestsent)
# ---- other sets (charge constraint): errors with the dipole about the centre of nuclear charge
def set_table(setname):
    p, q = f'{WORK}/results/ncons_{setname}.json', f'{WORK}/results/rev_{setname}.json'
    if not os.path.exists(p): return None
    d = json.load(open(p)); rv = json.load(open(q)) if os.path.exists(q) else {}; out = {}
    def e(a, r, Rc):
        ref = r['ref']; dmu = np.array(a['dipole']) - np.array(ref['dipole']) + np.array(Rc) * (a['N'] - ref['N'])
        return [abs(a['N'] - ref['N']), abs(a['VNE'] - ref['VNE']), abs(a['Ex_LDA'] + a['Ec_VWN5'] - ref['Ex_LDA'] - ref['Ec_VWN5']), D2 * np.linalg.norm(dmu),
                abs(a['Vol'] - ref['Vol']) if a.get('Vol') is not None and ref.get('Vol') is not None else np.nan]
    names = [n for n in d if n in rv] if rv else list(d)
    for k in ('promolecule', 'parq', 'all', 'acc', 'dep'):
        v = [e(d[n][k], d[n], rv[n]['Rc'] if rv else 0.0) for n in names if k in d[n]]; out[k] = np.nanmean(np.array(v, float), 0) if v else np.full(5, np.nan)
    if rv: out['proN'] = np.nanmean(np.array([e(rv[n]['pro_scaled'], d[n], rv[n]['Rc']) for n in names], float), 0)
    out['n'] = len(names); out['nat'] = (min(d[n]['nat'] for n in names), max(d[n]['nat'] for n in names)); return out
A = set_table('asbase'); Tn = set_table('training')
if A is not None and 'proN' in A:
    N['asn'] = str(A['n']); N['asVp'] = f(A['parq'][1]); N['asVn'] = f(A['acc'][1]); N['asEp'] = f(A['parq'][2]); N['asEn'] = f(A['acc'][2])
    N['asbaseparagraph'] = ('The same constraint, with the same value of $c$, was then applied without any change to %d larger molecules of the ASBase collection (%d to %d atoms), none of which was used for any choice made here. '
        'There PARQ-N gives %s hartree for $V_{' + BS + 'mathrm{NE}}$, %s hartree for $E_{' + BS + 'mathrm{xc}}^{' + BS + 'mathrm{LDA}}$, and %s D for the dipole moment, against %s, %s, and %s for unconstrained PARQ, %s, %s, and %s for the promolecule, and %s, %s, and %s for the promolecule scaled to the same target. '
        'The count is %s electrons from the reference for both constrained results. %s') % (
        A['n'], A['nat'][0], A['nat'][1], f(A['acc'][1]), f(A['acc'][2]), f(A['acc'][3]), f(A['parq'][1]), f(A['parq'][2]), f(A['parq'][3]), f(A['promolecule'][1]), f(A['promolecule'][2]), f(A['promolecule'][3]),
        f(A['proN'][1]), f(A['proN'][2]), f(A['proN'][3]), f(A['acc'][0]),
        ('The constraint thus carries over to larger molecules for both energies. For the dipole moment the network result is %s than the promolecule on this set, which we attribute to the outer region of these extended molecules that the constraint leaves largely untouched.' % ('less accurate' if A['acc'][3] > A['promolecule'][3] else 'more accurate')))
if Tn is not None:
    for q, key in (('p', 'parq'), ('a', 'all'), ('n', 'acc'), ('d', 'dep')): N['trV' + q] = f(Tn[key][1]); N['trW' + q] = f(Tn[key][4]); N['trN' + q] = f(Tn[key][0])
# ---- pre-submission checks (run_smooth.py): kink-free constraint, and the two budget terms of PARQ-N
sp = f'{WORK}/results/smooth_qm9.json'
if os.path.exists(sp):
    S = json.load(open(sp)); dn = json.load(open(f'{WORK}/results/ncons_qm9.json')); rvq = json.load(open(f'{WORK}/results/rev_qm9.json')); nm = [n for n in S if n in dn and n in rvq]
    def ev(a, n):       # signed errors of N, VNE, Exc, PBE exchange, volume; dipole error norm in D about the centre of nuclear charge
        ref = dn[n]['ref']; dmu = np.array(a['dipole']) - np.array(ref['dipole']) + np.array(rvq[n]['Rc']) * (a['N'] - ref['N'])
        return [a['N'] - ref['N'], a['VNE'] - ref['VNE'], a['Ex_LDA'] + a['Ec_VWN5'] - ref['Ex_LDA'] - ref['Ec_VWN5'], a['Ex_PBE'] - ref['Ex_PBE'], a['Vol'] - ref['Vol'], D2 * np.linalg.norm(dmu)]
    E = {k: np.array([ev(S[n][k], n) for n in nm]) for k in ('smooth0.001', 'smooth0.01', 'oracle_acc')}; E['acc'] = np.array([ev(dn[n]['acc'], n) for n in nm])
    for q, k in (('a', 'smooth0.001'), ('b', 'smooth0.01')):
        for j, key in enumerate('NVEXWD'): N[f'sm{key}{q}'] = f(np.abs(E[k][:, j]).mean())
    for j, key in ((1, 'V'), (2, 'E')):
        N[f'bn{key}int'] = f(np.abs(E['oracle_acc'][:, j]).mean()); N[f'bn{key}mod'] = f(np.abs(E['acc'][:, j] - E['oracle_acc'][:, j]).mean()); N[f'bn{key}tot'] = f(np.abs(E['acc'][:, j]).mean())
    N['nsmooth'] = str(len(nm)); N['bnWint'] = f(np.abs(E['oracle_acc'][:, 4]).mean()); N['bnLam'] = '%.2f' % np.mean([abs(S[n]['oracle_acc']['lam'] - 1) for n in nm])
    print('smooth check: n =', len(nm), {k: np.round(np.abs(v).mean(0), 4).tolist() for k, v in E.items()}, 'model', [N['bnVmod'], N['bnEmod']])
    # rows for PARQ-N in the budget table: 2 points per bohr from run_smooth.py, 4 and 8 from run_oracle_n.py (network runs from run_rev.py)
    brow = [('PARQ-N, 2', E['acc'][:, 1:3], E['oracle_acc'][:, 1:3])]; on = f'{WORK}/results/oraclen_qm9.json'
    if os.path.exists(on):
        O = json.load(open(on)); nm2 = [n for n in nm if n in O and 'parqn4' in rvq[n] and 'parqn8' in rvq[n]]
        def e2(a, n): ref = dn[n]['ref']; return [a['VNE'] - ref['VNE'], a['Ex_LDA'] + a['Ec_VWN5'] - ref['Ex_LDA'] - ref['Ec_VWN5']]
        for q, rs in (('b', '4'), ('c', '8')):
            net = np.array([e2(rvq[n]['parqn' + rs], n) for n in nm2]); orc = np.array([e2(O[n][rs], n) for n in nm2]); brow.append(('PARQ-N, ' + rs, net, orc))
            for j, key in enumerate('VE'): N[f'bn{key}int{q}'] = f(np.abs(orc[:, j]).mean()); N[f'bn{key}mod{q}'] = f(np.abs(net[:, j] - orc[:, j]).mean()); N[f'bn{key}tot{q}'] = f(np.abs(net[:, j]).mean())
        o2 = np.array([e2(O[n]['2'], n) for n in nm2]); print('oracle PARQ-N check (2 pts/bohr, two scripts):', np.abs(o2).mean(0), np.abs(E['oracle_acc'][:len(nm2), 1:3]).mean(0), 'n =', len(nm2))
    tb = open(os.path.join(MS, 'table_budget.tex')).read().split('\n'); ib = tb.index(BS + 'bottomrule'); A_ = lambda x: np.abs(x).mean(0)
    tb[ib:ib] = ['%s & %s & %s & %s & %s & %s & %s ' % (lab_, f3(A_(net)[0]), f3(A_(orc)[0]), f3(A_(net - orc)[0]), f(A_(net)[1]), f(A_(orc)[1]), f(A_(net - orc)[1])) + BS * 2 for lab_, net, orc in brow]
    open(os.path.join(MS, 'table_budget.tex'), 'w').write('\n'.join(tb))
vc = f'{WORK}/results/volcost.json'
if os.path.exists(vc):
    VC = list(json.load(open(vc)).values()); N['volPts'] = fi(np.mean([v['points'] for v in VC]) / 1e6); N['volPro'] = fi(100 * sum(v['t_pro'] for v in VC) / sum(v['t_pro'] + v['t_spline'] for v in VC))
# ---- timings
tq = f'{WORK}/results/timing_qm9.json'
if os.path.exists(tq):
    T = json.load(open(tq)); tv = list(T.values()); ms = lambda k: 1e3 * np.mean([t[k] for t in tv if k in t])
    N['tUa'] = fi(ms('U2')); N['tUb'] = fi(ms('U4')); N['tMa'] = fi(ms('M2_0.01')); N['tMc'] = fi(ms('ML4')); N['tPa'] = fi(ms('PARQ_G2')); N['tPvol'] = fi(ms('PARQ_G2_volume_time'))
    rs = [t for t in tv if 'refstyle_M2' in t]; N['tRef'] = f(np.mean([t['refstyle_M2'] for t in rs])); N['tRefcube'] = f(1e3 * np.mean([t['refstyle_percube'] for t in rs]))
    parts = {k: np.mean([t['PARQ_G2_parts'][k] for t in tv]) for k in tv[0]['PARQ_G2_parts']}; tot = sum(parts.values())
    N['tPgrid'] = fi(100 * parts['grid'] / tot); N['tPrec'] = fi(100 * parts['reconstruct'] / tot); N['tPspl'] = fi(100 * parts['spline'] / tot); N['tPprop'] = fi(100 * parts['properties'] / tot); N['tPnet'] = fi(100 * (parts['network'] + parts['features']) / tot)
    N['gridV'] = f(np.max([abs(t['PARQ_G2_props']['VNE'] - t['PARQ_G4_props']['VNE']) for t in tv]), 1)
    N['tPaOne'] = fi(ms('PARQ_G1')); N['gridVone'] = f(np.max([abs(t['PARQ_G1_props']['VNE'] - t['PARQ_G4_props']['VNE']) for t in tv]), 1)
    N['nbG'] = fi(np.mean([t['PARQ_G2_props']['nbecke'] for t in tv]) / 1000)
    tb = f'{WORK}/results/timing_big.json'; allT = tv + (list(json.load(open(tb)).values()) if os.path.exists(tb) else []); nat = np.array([t['nat'] for t in allT])
    for key, tag in (('tPatom', 'PARQ_G2'), ('tMcatom', 'ML4')): N[key] = f(1e3 * np.polyfit(nat, [t[tag] for t in allT], 1)[0])
used0 = set(re.findall(BS * 2 + '([A-Za-z]+)[{][}]', open(os.path.join(MS, 'main.tex'), encoding='utf-8').read()))
for k in used0 - set(N): N[k] = '??'
open(os.path.join(MS, 'numbers.tex'), 'w').write(''.join(BS + 'newcommand{' + BS + k + '}{' + v + '}\n' for k, v in N.items()))
# ---- main table
def row(label, tag, star=False, note=''):
    rr = sub if star else rows
    if not has(tag, rr): return None
    c = cost(tag, rr); n_ = len(has(tag, rr))
    return f"{label}{'*' if star else ''}{note} & {'0' if c == 0 else fi(c)} & {f(mae(tag,'N',rr))} & {f3(mae(tag,'VNE',rr))} & {f(mae(tag,'Exc',rr))} & {f(D2*mae(tag,'mu',rr))} & {f3(mae(tag,'Vol',rr))} " + BS * 2
hd = lambda s: BS + 'multicolumn{7}{l}{' + BS + 'emph{' + s + '}} ' + BS * 2
L = [BS + 'begin{tabular}{lrrrrrr}', BS + 'toprule', 'Scheme & Evaluations & $N$ & $V_{' + BS + 'mathrm{NE}}$ & $E_{' + BS + 'mathrm{xc}}^{' + BS + 'mathrm{LDA}}$ & Dipole & Volume ' + BS * 2,
     ' & & (e) & ($E_{' + BS + 'mathrm{h}}$) & ($E_{' + BS + 'mathrm{h}}$) & (D) & (bohr$^3$) ' + BS * 2, BS + 'midrule', hd('Exact samples of the reference density (integration error)')]
for lab_, tag, st in (('Lattice, 2 points per bohr', 'oracleU2', 0), ('Lattice, 4', 'oracleU4', 0), ('Lattice, 8', 'oracleU8', 0), ('Lattice, 16', 'oracleU16', 1), ('MARGR, 2 levels', 'oracleML2', 0),
                      ('MARGR, 3 levels', 'oracleML3', 0), ('MARGR, 4 levels', 'oracleML4', 1), ('PARQ, 2', 'oraclePARQ2', 0), ('PARQ, 4', 'oraclePARQ4', 0), ('PARQ, 8', 'oraclePARQ8', 0)):
    r_ = row(lab_, tag, bool(st)); L += [r_] if r_ else []
L += [BS + 'midrule', hd('GED-CRN density (total error)')]
for lab_, tag, st in (('Lattice, 2', 'U2', 0), ('Lattice, 4', 'U4', 0), ('Lattice, 8', 'U8', 0), ('Lattice, 16', 'U16', 1), ('MARGR, 2 levels (0.1)', 'M2_0.1_0.1', 0), ('MARGR, 2 levels (0.01)', M2, 0),
                      ('MARGR, 3 levels', 'ML3', 0), ('MARGR, 4 levels', 'ML4', 1), ('PARQ, 2', 'PARQ2', 0), ('PARQ, 4', 'PARQ4', 0), ('PARQ, 8', 'PARQ8', 0)):
    r_ = row(lab_, tag, bool(st)); L += [r_] if r_ else []
L += [BS + 'midrule', hd('With the charge target $N_{' + BS + 'mathrm{t}}$ imposed$^b$')]
for lab_, tag in (('Promolecule, no network', 'promolecule'),):
    pass
r_ = row('Promolecule scaled to $N_{' + BS + 'mathrm{t}}$, no network', 'proN'); L += [r_] if r_ else []
for lab_, tag in (('PARQ-N, 2', 'PARQN'), ('PARQ-N, 4', 'PARQN4'), ('PARQ-N, 8', 'PARQN8')):
    r_ = row(lab_, tag); L += [r_] if r_ else []
L.insert(L.index(hd('GED-CRN density (total error)')) + 1, row('Promolecule, no network', 'promolecule'))
L += [BS + 'bottomrule', BS + 'end{tabular}']; open(os.path.join(MS, 'table_main.tex'), 'w').write('\n'.join(L))
print(len(rows), 'molecules,', len(sub), 'deep; placeholders:', sorted(k for k, v in N.items() if v == '??'))
print('n with controls:', len(has('proN')), len(has('PARQN4')), len(has('PARQN8')))
for k in ('proNsentence', 'parqnressentence', 'volcisentence', 'negdensitysentence', 'asbaseparagraph'): print(k, ':', N.get(k, '')[:400])
