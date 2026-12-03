import glob, numpy as np, torch
from core import *
files = sorted(glob.glob(f'{GED}/training_wfns/qm9/*.wfn'))[:8]
edges = np.array([0,1e-6,1e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,1,1e3])
for l in (0,1):
    acc = np.zeros((len(edges)-1,6))
    for fpath in files:
        w = read_wfn(fpath); Z,R = w['Z'],w['R']; rho = wfn_density(w,torch.float32); pro = Promolecule(Z,R); lat = Lattice(R); feats = CubeFeatures(Z,R,pro)
        cubes = lat.all_cubes(l); pv,lp = feats(lat,l,cubes); ml = predict_cubes(gedcrn(lat.res(l)),pv,lp).cpu().numpy().ravel()
        ex = rho(torch.as_tensor(lat.points(l,cubes).reshape(-1,3),device=DEV)).double().cpu().numpy(); pr = pv.cpu().numpy().ravel()
        b = np.digitize(ex, edges)-1; dV = 1/lat.res(l)**3
        for i in range(len(edges)-1):
            m = b==i; acc[i] += [m.sum(), ex[m].sum()*dV, ml[m].sum()*dV, pr[m].sum()*dV, (ml[m]==0).sum(), np.abs(ml[m]-ex[m]).sum()*dV]
    print(f'res {lat.res(l)}: rho_ref bin | electrons(ref) | ML-ref | pro-ref | frac ML==0 | L1(ML) [sum over {len(files)} mols, lattice sums]')
    for i in range(len(edges)-1):
        n,e,m,p,z,a = acc[i]; print(f'  {edges[i]:.0e}-{edges[i+1]:.0e}: {e:9.3f} {m-e:+8.3f} {p-e:+8.3f} {z/max(n,1):6.2f} {a:8.3f}')
