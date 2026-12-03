"""Production (timed) implementations: one-shot uniform, recursive MARGR, PARQ. No reference data needed."""
import sys, os, glob, json, time, numpy as np, torch
from core import *
from core import _atom
from run_set import cube_contrib, cube_stats

def sync(): torch.cuda.synchronize() if DEV == 'cuda' else None

def becke_grid_atoms(Z, R, radial_precision=1e-12, ang=(110, 590), hardness=3):
    import numgrid
    pts, wts = [], []
    for a in range(len(Z)):
        at = _atom(int(Z[a])); ls = at['lmn'].sum(1)
        amin = {int(l): float(at['alpha'][ls == l].min()) for l in np.unique(ls)}
        xyz, ww = numgrid.atom_grid(amin, float(at['alpha'].max()), radial_precision, ang[0], ang[1],
                                    [int(q) for q in Z], a, [tuple(map(float, q)) for q in R], hardness)
        pts.append(np.asarray(xyz, float).reshape(-1, 3)); wts.append(np.array(ww))
    return np.concatenate(pts), np.concatenate(wts)

def lattice_run(Z, R, thr, feats=None):
    """Recursive MARGR with level thresholds thr=[(t_rho,t_grad),...]; thr=[] with start level -> one-shot.
    Returns summed lattice contributions and number of cubes evaluated."""
    lat = Lattice(R); feats = feats or CubeFeatures(Z, R, Promolecule(Z, R, torch.float32))
    active = lat.all_cubes(0); tot = torch.zeros(8, dtype=F64, device=DEV); n = 0
    for l in range(len(thr) + 1):
        if active is None or len(active) == 0: break
        tot_l, active, k = _level(lat, l, active, feats, Z, R, thr[l] if l < len(thr) else None); tot += tot_l; n += k
    sync(); return tot.cpu().numpy(), n

def _level(lat, l, cubes, feats, Z, R, th):
    tot = torch.zeros(8, dtype=F64, device=DEV); nxt = []; model = gedcrn(lat.res(l)); h = 1 / lat.res(l)
    for i in range(0, len(cubes), 4096):
        c = cubes[i:i + 4096]; pv, lp = feats(lat, l, c); y = predict_cubes(model, pv, lp)
        P = torch.as_tensor(lat.points(l, c).reshape(len(c), 512, 3), dtype=F64, device=DEV)
        con = cube_contrib(P, y.flatten(1), h, Z, R)
        if th is None: tot += con.sum(0)
        else:
            st = cube_stats(y); ref = (st[:, 0] > th[0]) & (st[:, 1] > th[1]); tot += con[~ref].sum(0)
            nxt.append(Lattice.children(c[ref.cpu().numpy()]))
    return tot, (np.concatenate(nxt) if nxt else None), len(cubes)

def oneshot_run(Z, R, l):
    lat = Lattice(R); feats = CubeFeatures(Z, R, Promolecule(Z, R, torch.float32))
    tot, _, k = _level(lat, l, lat.all_cubes(l), feats, Z, R, None); sync(); return tot.cpu().numpy(), k

def parq_run(Z, R, grid=dict(radial_precision=1e-8, ang=(50, 194)), l=0, volume=False, timings=None):
    T = {}; t = time.perf_counter()
    def lap(k):
        nonlocal t; sync(); T[k] = time.perf_counter() - t; t = time.perf_counter()
    pro32 = Promolecule(Z, R, torch.float32); lat = Lattice(R); feats = CubeFeatures(Z, R, pro32); cubes = lat.all_cubes(l)
    pv, lp = feats(lat, l, cubes); lap('features')
    y = predict_cubes(gedcrn(lat.res(l)), pv, lp); lap('network')
    f = LatticeField(cubes_to_array(lat, l, cubes, y - pv), lat.start, 1 / lat.res(l)); lap('spline')
    P, W = becke_grid_atoms(Z, R, **grid); lap('grid')
    Pt = torch.as_tensor(P, dtype=F64, device=DEV); rho = pro32(Pt).double() + f(Pt); lap('reconstruct')
    pr = properties_on_grid(Pt, W, rho, None, Z, R); lap('properties')
    if volume:
        pr['Vol'] = iso_volume(lambda Q: pro32(Q).double() + f(Q), lat.start, lat.start + lat.size); lap('volume')
    pr['ncubes'] = len(cubes); pr['nbecke'] = len(W)
    if timings is not None: timings.update(T)
    return pr

def reference_style_run(Z, R, th, levels=2):
    """Timing emulation of the published scripts: per-cube loop, each cube replicated 128 times, features per cube."""
    lat = Lattice(R); feats = CubeFeatures(Z, R, Promolecule(Z, R, torch.float32)); n = 0
    def one(l, c):
        pv, lp = feats(lat, l, c[None]); return predict_cubes_reference_style(gedcrn(lat.res(l)), pv, lp)[0]
    for c in lat.all_cubes(0):
        y = one(0, c); n += 1
        if th is None or levels == 1: continue
        g = np.gradient(y)
        if y.max() > th[0] and np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2).max() > th[1]:
            for ch in Lattice.children(c[None]): one(1, ch); n += 1
    return n

def timeit(fn, rep=3):
    fn(); ts = []
    for _ in range(rep):
        sync(); t = time.perf_counter(); out = fn(); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), out

if __name__ == '__main__':
    mode = sys.argv[1]
    out = os.path.join(WORK, 'results', f'timing_{mode}.json'); done = json.load(open(out)) if os.path.exists(out) else {}
    if mode == 'qm9':
        names = [l.split('\t')[0] for l in open(f'{GED}/margrg/qm9_adaptive_refinement_results_0.01.tsv').read().splitlines()[1:]]
        files = [f'{GED}/training_wfns/qm9/{n}' for n in names][:int(sys.argv[2]) if len(sys.argv) > 2 else 30]
    else:
        files = sorted(glob.glob(f'{GED}/training_wfns/asbase/*.wfn')) + sorted(glob.glob(f'{GED}/training_wfns/training/*.wfn'))
    GR = {'G1': dict(radial_precision=1e-6, ang=(26, 110)), 'G2': dict(radial_precision=1e-8, ang=(50, 194)),
          'G3': dict(radial_precision=1e-10, ang=(86, 302)), 'G4': dict(radial_precision=1e-12, ang=(110, 590))}
    for f in files:
        name = os.path.basename(f)[:-4]
        if name in done: continue
        try:
            w = read_wfn(f); Z, R = w['Z'], w['R']; r = dict(nat=len(Z), nelec=int(Z.sum()))
            r['U2'] = timeit(lambda: oneshot_run(Z, R, 0))[0]; r['U4'] = timeit(lambda: oneshot_run(Z, R, 1))[0]
            for tag, th in (('M2_0.01', [(0.01, 0.01)]), ('M2_0.02', [(0.02, 0.02)]), ('M2_0.1', [(0.1, 0.1)]), ('ML3', [(0.02, 0.02), (0.04, 0.04)]),
                            ('ML4', [(0.02, 0.02), (0.04, 0.04), (0.08, 0.08)])):
                t, o = timeit(lambda: lattice_run(Z, R, th)); r[tag] = t; r[tag + '_n'] = o[1]
            if mode == 'qm9':
                r['U8'] = timeit(lambda: oneshot_run(Z, R, 2), rep=1)[0]
            for g, kw in GR.items():
                tm = {}; t, pr = timeit(lambda: parq_run(Z, R, kw, timings=tm)); r['PARQ_' + g] = t; r['PARQ_' + g + '_parts'] = tm
                r['PARQ_' + g + '_props'] = {k: pr[k] for k in ('N', 'VNE', 'Ex_LDA', 'Ec_VWN5', 'mu', 'nbecke', 'ncubes')}
            tm = {}; t, pr = timeit(lambda: parq_run(Z, R, GR['G2'], volume=True, timings=tm), rep=1); r['PARQ_G2_volume_time'] = tm['volume']
            if mode == 'qm9' and len(done) < 5:
                t0 = time.perf_counter(); n = reference_style_run(Z, R, (0.01, 0.01)); sync(); r['refstyle_M2'] = time.perf_counter() - t0; r['refstyle_M2_n'] = n
                t0 = time.perf_counter(); lat = Lattice(R); feats = CubeFeatures(Z, R, Promolecule(Z, R, torch.float32))
                for c in lat.all_cubes(1)[:200]:
                    pv, lp = feats(lat, 1, c[None]); predict_cubes_reference_style(gedcrn(4), pv, lp)
                sync(); r['refstyle_percube'] = (time.perf_counter() - t0) / 200
            done[name] = r; json.dump(done, open(out, 'w'))
            print(name, r['nat'], ' '.join(f'{k}={r[k]*1e3:.0f}ms' for k in ('U2', 'U4', 'M2_0.01', 'ML4', 'PARQ_G1', 'PARQ_G2', 'PARQ_G4')), flush=True)
        except Exception as e:
            print('FAILED', name, repr(e)[:200], flush=True); torch.cuda.empty_cache()
