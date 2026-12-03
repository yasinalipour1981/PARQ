"""Benchmark driver with per-molecule checkpoints (resume = rerun the same command).
usage: python run_set.py <set> [--deep N]   set = qm9 | training | asbase | tpe
Writes results/<set>/<name>.npz (per-cube data) and results/<set>/<name>.json (scalars)."""
import sys, os, glob, json, time, numpy as np, torch
from core import *

KEYS = ['N', 'VNE', 'Ex_LDA', 'Ec_VWN5', 'mux', 'muy', 'muz', 'Vol']
BECKE = dict(radial_precision=1e-12, ang=(110, 590))

def cube_contrib(P, v, h, Z, R):
    """Per-cube Riemann-sum contributions. P (k,512,3), v (k,512) -> (k,8) in KEYS order (electronic dipole part)."""
    Zt = torch.as_tensor(Z, dtype=F64, device=DEV); Rt = torch.as_tensor(R, dtype=F64, device=DEV); dV = h ** 3
    kern = (Zt / torch.cdist(P.reshape(-1, 3), Rt)).sum(1).view(v.shape)
    return torch.stack([v.sum(1) * dV, -(v * kern).sum(1) * dV, e_x_lda(v).sum(1) * dV, e_c_vwn5(v).sum(1) * dV,
                        -(v * P[..., 0]).sum(1) * dV, -(v * P[..., 1]).sum(1) * dV, -(v * P[..., 2]).sum(1) * dV,
                        (v > 0.002).double().sum(1) * dV], 1)

def cube_stats(y):
    g = torch.gradient(y, dim=(1, 2, 3)); gm = torch.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
    return torch.stack([y.flatten(1).amax(1), gm.flatten(1).amax(1)], 1)

def level(lat, l, feats, rho32, Z, R, keep):
    cubes = lat.all_cubes(l); h = 1 / lat.res(l); out = dict(cubes=cubes); acc = {k: [] for k in ['cml', 'cex', 'st', 'ml', 'ex', 'pv']}
    model = gedcrn(lat.res(l))
    for i in range(0, len(cubes), 4096):
        c = cubes[i:i + 4096]; P = torch.as_tensor(lat.points(l, c).reshape(len(c), 512, 3), dtype=F64, device=DEV)
        pv, lp = feats(lat, l, c); ml = predict_cubes(model, pv, lp); ex = rho32(P.reshape(-1, 3)).double().view(-1, 8, 8, 8)
        acc['cml'].append(cube_contrib(P, ml.flatten(1), h, Z, R)); acc['cex'].append(cube_contrib(P, ex.flatten(1), h, Z, R))
        acc['st'].append(cube_stats(ml))
        if keep: acc['ml'].append(ml); acc['ex'].append(ex); acc['pv'].append(pv)
    for k, v in acc.items():
        if v: out[k] = torch.cat(v)
    return out

def becke_props(P, W, rho, grad, Z, R):
    pr = properties_on_grid(P, W, rho, grad, Z, R); return pr

def parq(lat, l, cubes, vals, pv, rp, gp, pro32, P, W, Z, R, kind='bspline', subtract=True, vol=True, mae_pts=None, mae_ref=None):
    h = 1 / lat.res(l)
    src = (vals - pv) if subtract else vals
    f = LatticeField(cubes_to_array(lat, l, cubes, src), lat.start, h, kind)
    d, gd = f(P, grad=True)
    pr = becke_props(P, W, (rp + d) if subtract else d, (gp + gd) if subtract else gd, Z, R)
    fn = (lambda Q: pro32(Q).double() + f(Q)) if subtract else (lambda Q: f(Q))
    if vol: pr['Vol'] = iso_volume(fn, lat.start, lat.start + lat.size)
    if mae_pts is not None: pr['mae4'] = float((fn(mae_pts) - mae_ref).abs().mean())
    return pr

def run(path, outdir, deep, nlev0=3, becke=None):
    name = os.path.basename(path)[:-4]; jf = os.path.join(outdir, name + '.json')
    if os.path.exists(jf): return
    t0 = time.time(); w = read_wfn(path); Z, R = w['Z'], w['R']
    rho = wfn_density(w); rho32 = wfn_density(w, torch.float32); pro = Promolecule(Z, R); pro32 = Promolecule(Z, R, torch.float32)
    lat = Lattice(R); feats = CubeFeatures(Z, R, pro32)
    P, W = becke_grid(w, **(becke or BECKE)); r, g = rho(P, grad=True); rp, gp = pro(P, grad=True)
    ref = becke_props(P, W, r, g, Z, R); ref['Vol'] = iso_volume(rho32, lat.start, lat.start + lat.size, depth=5)
    pro_only = becke_props(P, W, rp, gp, Z, R); pro_only['Vol'] = iso_volume(lambda Q: pro32(Q).double(), lat.start, lat.start + lat.size)
    res = dict(name=name, nat=len(Z), Z=Z.tolist(), nelec=int(Z.sum()), box=lat.size.tolist(), n0=lat.n0.tolist(), nbecke=len(W), ref=ref, promol=pro_only,
               munuc=(Z[:, None] * R).sum(0).tolist(), parq={}, oracle_parq={})
    npz = {}; L = {}
    nlev = 4 if deep else nlev0
    for l in range(nlev):
        L[l] = level(lat, l, feats, rho32, Z, R, keep=(l < 3))
        npz[f'cml{l}'] = L[l]['cml'].cpu().numpy(); npz[f'cex{l}'] = L[l]['cex'].cpu().numpy(); npz[f'st{l}'] = L[l]['st'].cpu().numpy()
    # nearest-upsampling (UREA-type) per-parent-cube errors between consecutive levels
    for l in range(min(2, nlev - 1)):
        A = [torch.as_tensor(cubes_to_array(lat, k, L[k]['cubes'], L[k][q]), device=DEV) for k, q in ((l, 'ml'), (l + 1, 'ml'), (l + 1, 'ex'))]
        U = A[0].repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2); n = lat.ncubes(l)
        blk = lambda X: X.view(n[0], 16, n[1], 16, n[2], 16).mean((1, 3, 5)).reshape(-1).cpu().numpy()
        npz[f'up_vs_ml{l}'] = blk((U - A[1]).abs()); npz[f'up_vs_ex{l}'] = blk((U - A[2]).abs()); npz[f'ml_vs_ex{l}'] = blk((A[1] - A[2]).abs())
    # PARQ: ML and oracle, levels 0..2; reconstruction-order and no-subtraction ablations at level 0 and 1
    c1 = L[1]['cubes']; P4 = torch.as_tensor(lat.points(1, c1).reshape(-1, 3), dtype=F64, device=DEV); ex4 = L[1]['ex'].reshape(-1)
    res['mae4_ml'] = {str(lat.res(1)): float((L[1]['ml'].reshape(-1) - ex4).abs().mean())}
    for l in range(min(3, nlev)):
        a = (lat, l, L[l]['cubes']); b = (L[l]['pv'], rp, gp, pro32, P, W, Z, R); rs = str(lat.res(l))
        res['parq'][rs] = parq(*a, L[l]['ml'], *b, mae_pts=P4, mae_ref=ex4)
        res['oracle_parq'][rs] = parq(*a, L[l]['ex'], *b, mae_pts=P4, mae_ref=ex4)
        if l < 2:
            for kind in ('catmull', 'linear'):
                res['parq'][rs + kind] = parq(*a, L[l]['ml'], *b, kind=kind, vol=False)
                res['oracle_parq'][rs + kind] = parq(*a, L[l]['ex'], *b, kind=kind, vol=False)
            res['parq'][rs + 'direct'] = parq(*a, L[l]['ml'], *b, subtract=False, vol=False)
            res['oracle_parq'][rs + 'direct'] = parq(*a, L[l]['ex'], *b, subtract=False, vol=False)
    res['time'] = time.time() - t0
    np.savez_compressed(os.path.join(outdir, name + '.npz'), **npz)
    json.dump(res, open(jf, 'w'))
    print(f"{name} nat={len(Z)} {res['time']:.1f}s  PARQ2 dVNE={res['parq']['2']['VNE']-ref['VNE']:+.3f} dN={res['parq']['2']['N']-ref['N']:+.3f}", flush=True)

if __name__ == '__main__':
    s = sys.argv[1]; deep = int(sys.argv[sys.argv.index('--deep') + 1]) if '--deep' in sys.argv else 0
    nlev0 = int(sys.argv[sys.argv.index('--levels') + 1]) if '--levels' in sys.argv else 3
    bk = dict(radial_precision=1e-10, ang=(86, 302)) if '--lightgrid' in sys.argv else None
    if s == 'qm9':
        names = [l.split('\t')[0] for l in open(f'{GED}/margrg/qm9_adaptive_refinement_results_0.01.tsv').read().splitlines()[1:]]
        files = [f'{GED}/training_wfns/qm9/{n}' for n in names]
    elif s == 'tpe': files = [f'{GED}/training_wfns/tpe_sp.wfn']
    else: files = sorted(glob.glob(f'{GED}/training_wfns/{s}/*.wfn'))
    if '--reverse' in sys.argv: files = files[::-1]
    if '--shuffle' in sys.argv:
        import random; random.Random(7).shuffle(files)
    out = os.path.join(WORK, 'results', s); os.makedirs(out, exist_ok=True)
    for i, f in enumerate(files):
        try: run(f, out, deep=(i < deep), nlev0=nlev0, becke=bk)
        except Exception as e:
            print('FAILED', os.path.basename(f), repr(e)[:200], flush=True)
        torch.cuda.empty_cache()
