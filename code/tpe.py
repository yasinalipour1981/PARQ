"""TPE isosurface fidelity (analogue of Fig. 7 of the MARGR paper): slice contours + isosurface displacement."""
import json, numpy as np, torch
from skimage.measure import marching_cubes
from core import *
from run_set import cube_stats
w = read_wfn(f'{GED}/training_wfns/tpe_sp.wfn'); Z, R = w['Z'], w['R']
rho = wfn_density(w); rho32 = wfn_density(w, torch.float32); pro32 = Promolecule(Z, R, torch.float32)
lat = Lattice(R); feats = CubeFeatures(Z, R, pro32)
c0, c1 = lat.all_cubes(0), lat.all_cubes(1)
pv0, lp0 = feats(lat, 0, c0); y0 = predict_cubes(gedcrn(2), pv0, lp0)
y1 = torch.cat([predict_cubes(gedcrn(4), *feats(lat, 1, c1[i:i + 4096])) for i in range(0, len(c1), 4096)])
A0 = cubes_to_array(lat, 0, c0, y0); A1 = cubes_to_array(lat, 1, c1, y1)
st = cube_stats(y0).cpu().numpy(); refine = (st[:, 0] > 0.01) & (st[:, 1] > 0.01)
M = np.repeat(np.repeat(np.repeat(A0, 2, 0), 2, 1), 2, 2)                      # nearest upsampling of the coarse level
for c in c0[refine]:
    s = 16 * c; M[s[0]:s[0] + 16, s[1]:s[1] + 16, s[2]:s[2] + 16] = A1[s[0]:s[0] + 16, s[1]:s[1] + 16, s[2]:s[2] + 16]
d0 = LatticeField(cubes_to_array(lat, 0, c0, y0 - pv0), lat.start, 0.5)
F = {'U2': LatticeField(A0, lat.start, 0.5, 'linear'), 'U4': LatticeField(A1, lat.start, 0.25, 'linear'),
     'MARGR': LatticeField(M, lat.start, 0.25, 'linear'), 'PARQ': (lambda Q: pro32(Q).double() + d0(Q))}
out = dict(nat=len(Z), refined_fraction=float(refine.mean()), n0=len(c0), iso={})
# reference isosurfaces on a 0.1 bohr grid
lo = R.min(0) - 5.0; hi = R.max(0) + 5.0; h = 0.1; n = np.ceil((hi - lo) / h).astype(int) + 1
ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]
G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
V = torch.cat([rho32(torch.as_tensor(G[i:i + 2_000_000], device=DEV)) for i in range(0, len(G), 2_000_000)]).cpu().numpy().reshape(n)
for iso in (0.1, 0.002):
    verts, faces, _, _ = marching_cubes(V, level=iso, spacing=(h, h, h)); verts = verts + lo
    # polish vertices onto the exact isosurface with two Newton steps along the gradient
    vt = torch.as_tensor(verts, dtype=F64, device=DEV)
    for _ in range(2):
        r, g = rho(vt, grad=True); vt = vt - ((r - iso) / (g * g).sum(1))[:, None] * g
    r, g = rho(vt, grad=True); gn = g.norm(dim=1)
    res = {}
    for k, f in F.items():
        d = ((f(vt) - iso) / gn).cpu().numpy(); res[k] = dict(rms=float(np.sqrt((d ** 2).mean())), p95=float(np.percentile(np.abs(d), 95)), max=float(np.abs(d).max()), mean=float(d.mean()))
    out['iso'][str(iso)] = dict(nverts=len(verts), **res)
    print('iso', iso, len(verts), {k: f"rms {v['rms']:.4f} p95 {v['p95']:.4f} max {v['max']:.3f}" for k, v in res.items()})
# slice through the central C=C plane
C_idx = np.where(Z == 6)[0]; D = np.linalg.norm(R[C_idx][:, None] - R[C_idx][None], axis=2); np.fill_diagonal(D, 9)
nb = [(D[i] < 3.0).sum() for i in range(len(C_idx))]
cand = [(D[i, j], i, j) for i in range(len(C_idx)) for j in range(i) if D[i, j] < 2.7 and nb[i] == 3 and nb[j] == 3]
_, i, j = min(cand); core = [C_idx[i], C_idx[j]] + [C_idx[k] for k in range(len(C_idx)) if (D[i, k] < 3.0 or D[j, k] < 3.0) and k not in (i, j)]
Pc = R[core]; cen = Pc.mean(0); u, s, vt_ = np.linalg.svd(Pc - cen); e1, e2 = vt_[0], vt_[1]
L = 9.0; m = 721; a = np.linspace(-L, L, m); X, Y = np.meshgrid(a, a, indexing='ij')
Q = torch.as_tensor(cen + X[..., None] * e1 + Y[..., None] * e2, dtype=F64, device=DEV).reshape(-1, 3)
sl = {'ref': rho32(Q).cpu().numpy().reshape(m, m)}
for k, f in F.items(): sl[k] = f(Q).cpu().numpy().reshape(m, m)
proj = np.stack([(R - cen) @ e1, (R - cen) @ e2, (R - cen) @ vt_[2]], 1)
np.savez_compressed(f'{WORK}/results/tpe_slice.npz', a=a, atoms=proj, Z=Z, **sl)
json.dump(out, open(f'{WORK}/results/tpe.json', 'w')); print('refined fraction', out['refined_fraction'])
