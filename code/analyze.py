"""Post-processing: assemble uniform, MARGR and PARQ results from checkpoints -> results/summary_<set>.json"""
import sys, os, glob, json, itertools, numpy as np
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ['N', 'VNE', 'Ex_LDA', 'Ec_VWN5', 'mux', 'muy', 'muz', 'Vol']
PROPS = ['N', 'VNE', 'Exc', 'mu', 'Vol']

def children_idx(n_parent, sel):
    """flat indices (C order) of the 8 children of parent cubes 'sel' (flat indices) on the (2n)^3 cube grid."""
    i, j, k = np.unravel_index(sel, n_parent); out = []
    for a, b, c in itertools.product((0, 1), repeat=3):
        out.append(np.ravel_multi_index((2 * i + a, 2 * j + b, 2 * k + c), tuple(2 * np.array(n_parent))))
    return np.concatenate(out) if len(sel) else np.zeros(0, int)

def margr(z, n0, thr, src='cml'):
    """thr = [(t_rho, t_grad), ...] one pair per refinable level; number of levels = len(thr)+1.
    Returns summed contributions, cubes evaluated per level, refined fraction per level, leaf sets."""
    active = np.arange(int(np.prod(n0))); n = np.array(n0); tot = np.zeros(8); evals = []; frac = []; leaves = []
    for l in range(len(thr) + 1):
        evals.append(len(active)); c = z[f'{src}{l}'][active]
        if l == len(thr): tot += c.sum(0); leaves.append(active); break
        st = z[f'st{l}'][active]; ref = (st[:, 0] > thr[l][0]) & (st[:, 1] > thr[l][1])
        tot += c[~ref].sum(0); leaves.append(active[~ref]); frac.append(ref.mean() if len(ref) else 0.0)
        active = children_idx(tuple(n), active[ref]); n = 2 * n
    return tot, evals, frac, leaves

def props(c, munuc):
    mu = np.array(munuc) + c[4:7]
    return dict(N=c[0], VNE=c[1], Exc=c[2] + c[3], muvec=mu, Vol=c[7])

def err(p, ref, Rc=0.0):
    """Dipole error is taken about the centre of nuclear charge Rc: a different electron count then adds Rc*dN to the
    difference of the dipole vectors computed about the file origin."""
    dmu = np.array(p['muvec']) - np.array(ref['muvec']) + np.asarray(Rc) * (p['N'] - ref['N'])
    return dict(N=p['N'] - ref['N'], VNE=p['VNE'] - ref['VNE'], Exc=p['Exc'] - ref['Exc'], mu=float(np.linalg.norm(dmu)), Vol=p['Vol'] - ref['Vol'],
                mu0=float(np.linalg.norm(np.array(p['muvec']) - np.array(ref['muvec']))))

def from_becke(d):
    return dict(N=d['N'], VNE=d['VNE'], Exc=d['Ex_LDA'] + d['Ec_VWN5'], muvec=np.array(d['dipole']), Vol=d.get('Vol', np.nan), ExPBE=d.get('Ex_PBE', np.nan))

GRID5 = [0.02, 0.06, 0.10, 0.14, 0.18]
def main(setname):
    rows = []; ncf = f'{WORK}/results/ncons_{setname}.json'; NC = json.load(open(ncf)) if os.path.exists(ncf) else {}
    rvf = f'{WORK}/results/rev_{setname}.json'; RV = json.load(open(rvf)) if os.path.exists(rvf) else {}
    for jf in sorted(glob.glob(f'{WORK}/results/{setname}/*.json')):
        r = json.load(open(jf)); z = np.load(jf[:-5] + '.npz'); ref = from_becke(r['ref']); n0 = r['n0']; nl = sum(f'cml{l}' in z for l in range(5))
        o = dict(name=r['name'], nat=r['nat'], nelec=r['nelec'], n0=int(np.prod(n0)), nbecke=r['nbecke'], time=r['time'],
                 ref={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ref.items()}, m={})
        Rc = np.array(r['munuc']) / r['nelec']
        def add(tag, p, cost, extra=None):
            e = err(p, ref, Rc); e['cost'] = cost
            if extra: e.update(extra)
            o['m'][tag] = e
        o['m']['promolecule'] = dict(err(from_becke(r['promol']), ref, Rc), cost=0)
        if RV and r['name'] in RV:                       # controls requested in review (run_rev.py)
            q = RV[r['name']]; add('proN', from_becke(dict(q['pro_scaled'], Ex_PBE=np.nan)), 0)
            for rs in ('4', '8'):
                if 'parqn' + rs in q: add('PARQN' + rs, from_becke(dict(q['parqn' + rs], Ex_PBE=np.nan)), int(np.prod(n0)) * 8 ** (int(np.log2(int(rs))) - 1), dict(lam=q['stat' + rs]['lam']))
            o['stat'] = {k: q[k] for k in q if k.startswith('stat')}
        for l in range(nl):
            res = 2 ** (l + 1); ncub = len(z[f'cml{l}'])
            add(f'U{res}', props(z[f'cml{l}'].sum(0), r['munuc']), ncub)
            add(f'oracleU{res}', props(z[f'cex{l}'].sum(0), r['munuc']), ncub)
        for rs in ('2', '4', '8'):
            ncub = int(np.prod(n0)) * 8 ** (int(np.log2(int(rs))) - 1)
            for grp, tag in (('parq', 'PARQ'), ('oracle_parq', 'oraclePARQ')):
                if rs not in r[grp]: continue
                d = r[grp][rs]; add(f'{tag}{rs}', from_becke(d), ncub, dict(mae4=d.get('mae4'), dExPBE=d['Ex_PBE'] - r['ref']['Ex_PBE']))
                for kind in ('catmull', 'linear', 'direct'):
                    if rs + kind in r[grp]: add(f'{tag}{rs}{kind}', from_becke(r[grp][rs + kind]), ncub)
        if NC and r['name'] in NC:                       # charge-constrained PARQ (run_ncons.py)
            q = NC[r['name']]
            for key, tag in (('acc', 'PARQN'), ('all', 'PARQNall'), ('dep', 'PARQNdep')):
                add(tag, from_becke(q[key]), int(np.prod(n0)), dict(dExPBE=q[key]['Ex_PBE'] - r['ref']['Ex_PBE'], lam=q['lam'][key]))
        # two-level MARGR on the 5x5 threshold grid plus the two settings of Fig. 6 of the MARGR paper
        cfgs = [(a, b) for a in GRID5 for b in GRID5] + [(0.1, 0.1), (0.01, 0.01), (0.1, 0.01)]
        for a, b in cfgs:
            c, ev, fr, lv = margr(z, n0, [(a, b)]); unref = lv[0]; n0c = int(np.prod(n0))
            refd = np.setdiff1d(np.arange(n0c), unref)
            urea = z['up_vs_ml0'][unref].sum() / n0c
            mae_ref = (z['up_vs_ex0'][unref].sum() + z['ml_vs_ex0'][refd].sum()) / n0c
            add(f'M2_{a}_{b}', props(c, r['munuc']), sum(ev), dict(frac=fr[0], urea=urea, mae4=mae_ref, ratio=sum(ev) / (8 * n0c)))
            if (a, b) in ((0.1, 0.1), (0.01, 0.01)):     # oracle run on the SAME refinement tree (decisions from the network density)
                add(f'oracleM2_{a}_{b}', props(margr(z, n0, [(a, b)], 'cex')[0], r['munuc']), sum(ev))
        o['mae4_U2up'] = float(z['up_vs_ex0'].mean()); o['mae4_U4'] = float(z['ml_vs_ex0'].mean())
        # multi-level MARGR with the level thresholds of the reference code (0.02, 0.04, 0.08)
        for nlv in (2, 3, 4):
            if nlv <= nl:
                th = [(t, t) for t in (0.02, 0.04, 0.08)[:nlv - 1]]
                c, ev, fr, lv = margr(z, n0, th); add(f'ML{nlv}', props(c, r['munuc']), sum(ev), dict(frac=fr, ratio=sum(ev) / (len(z[f'cml{nlv-1}']))))
                c, ev, fr, lv = margr(z, n0, th, 'cex'); add(f'oracleML{nlv}', props(c, r['munuc']), sum(ev))
        rows.append(o)
    json.dump(rows, open(f'{WORK}/results/summary_{setname}.json', 'w'), default=float)
    return rows

def table(rows, tags, keys=PROPS):
    print(f"{'method':22s} {'n':>3s} " + ' '.join(f'{k:>10s}' for k in keys) + '   cost(cubes)  [MAE; rel.% for VNE,Exc,Vol]')
    for t in tags:
        rr = [r for r in rows if t in r['m']]
        if not rr: continue
        ma = {k: np.mean([abs(r['m'][t][k]) for r in rr]) for k in keys}
        rel = {k: 100 * np.mean([abs(r['m'][t][k] / r['ref'][k]) for r in rr]) for k in ('VNE', 'Exc', 'Vol')}
        print(f'{t:22s} {len(rr):3d} ' + ' '.join(f'{ma[k]:10.4f}' for k in keys) + f"   {np.mean([r['m'][t]['cost'] for r in rr]):9.0f}   " + ' '.join(f'{rel[k]:.3f}%' for k in rel))

if __name__ == '__main__':
    s = sys.argv[1] if len(sys.argv) > 1 else 'qm9'; rows = main(s); print(len(rows), 'molecules')
    table(rows, ['promolecule', 'oracleU2', 'oracleU4', 'oracleU8', 'oracleU16', 'oracleML2', 'oracleML3', 'oracleML4', 'oraclePARQ2', 'oraclePARQ4', 'oraclePARQ8',
                 'oraclePARQ2direct', 'oraclePARQ2linear', 'oraclePARQ2catmull'])
    print()
    table(rows, ['U2', 'U4', 'U8', 'U16', 'M2_0.1_0.1', 'M2_0.01_0.01', 'M2_0.02_0.02', 'M2_0.18_0.18', 'ML2', 'ML3', 'ML4', 'PARQ2', 'PARQ4', 'PARQ8', 'PARQN', 'PARQNall', 'PARQNdep', 'PARQ2direct', 'PARQ2linear'])
    f = lambda t, k: np.mean([r['m'][t][k] for r in rows if t in r['m'] and r['m'][t].get(k) is not None])
    print('\ndensity MAE on the 4 pts/bohr lattice vs reference: U2-upsampled %.3e  U4 %.3e  M2(0.01) %.3e  M2(0.02) %.3e  PARQ2 %.3e  oraclePARQ2 %.3e' % (
        np.mean([r['mae4_U2up'] for r in rows]), np.mean([r['mae4_U4'] for r in rows]), f('M2_0.01_0.01', 'mae4'), f('M2_0.02_0.02', 'mae4'), f('PARQ2', 'mae4'), f('oraclePARQ2', 'mae4')))
    print('M2 refined fraction: (0.01,0.01) %.3f  (0.02,0.02) %.3f  (0.1,0.1) %.3f (0.18,0.18) %.3f' % tuple(f(t, 'frac') for t in ['M2_0.01_0.01', 'M2_0.02_0.02', 'M2_0.1_0.1', 'M2_0.18_0.18']))
    print('PBE exchange MAE: PARQ2 %.4f  oraclePARQ2 %.4f' % (np.mean([abs(r['m']['PARQ2']['dExPBE']) for r in rows]), np.mean([abs(r['m']['oraclePARQ2']['dExPBE']) for r in rows])))
