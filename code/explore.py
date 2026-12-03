import sys, glob, time, numpy as np, torch
from core import *

def lattice_props(lat, l, cubes, vals, Z, R):
    P = lat.points(l, cubes).reshape(-1, 3); h = 1 / lat.res(l)
    v = vals.reshape(-1); w = np.full(len(v), h ** 3)
    pr = properties_on_grid(P, w, v, None, Z, R); pr['Vol'] = float((v > 0.002).sum()) * h ** 3
    return pr

def recon_props(lat, l, cubes, vals, pro_vals, pro, Z, R, P, W, kind='bspline', pro32=None):
    d = cubes_to_array(lat, l, cubes, (vals - pro_vals))
    f = LatticeField(d, lat.start, 1 / lat.res(l), kind)
    rp, gp = pro(P, grad=True); rd, gd = f(P, grad=True)
    pr = properties_on_grid(P, W, rp + rd, gp + gd, Z, R)
    fn = lambda Q: pro32(Q).double() + f(Q)
    pr['Vol'] = iso_volume(fn, lat.start, lat.start + lat.size)
    return pr

files = sorted(glob.glob(f'{GED}/training_wfns/qm9/*.wfn'))[:int(sys.argv[1]) if len(sys.argv) > 1 else 3]
keys = ['N', 'VNE', 'Ex_LDA', 'Ec_VWN5', 'Ex_PBE', 'mu', 'Vol']
for fpath in files:
    w = read_wfn(fpath); Z, R = w['Z'], w['R']; rho = wfn_density(w); pro = Promolecule(Z, R); rho32 = wfn_density(w, torch.float32); pro32 = Promolecule(Z, R, torch.float32)
    P, W = becke_grid(w, 1e-12, (110, 590)); r, g = rho(P, grad=True)
    ref = properties_on_grid(P, W, r, g, Z, R); ref['Vol'] = iso_volume(rho32, *(lambda L: (L.start, L.start + L.size))(Lattice(R)))
    lat = Lattice(R); feats = CubeFeatures(Z, R, pro)
    print(f"\n{w['name']} nat={len(Z)} box={lat.size} ref:", {k: round(ref[k], 4) for k in keys})
    for l in (0, 1, 2):
        cubes = lat.all_cubes(l); pv, lp = feats(lat, l, cubes)
        Pl = torch.as_tensor(lat.points(l, cubes).reshape(-1, 3), dtype=F64, device=DEV)
        ex = rho32(Pl).double().view(-1, 8, 8, 8)
        ml = predict_cubes(gedcrn(lat.res(l)), pv, lp)
        rows = {'oracle-lattice': lattice_props(lat, l, cubes, ex, Z, R),
                'oracle-recon': recon_props(lat, l, cubes, ex, pv, pro, Z, R, P, W, pro32=pro32),
                'ML-lattice': lattice_props(lat, l, cubes, ml, Z, R),
                'ML-recon': recon_props(lat, l, cubes, ml, pv, pro, Z, R, P, W, pro32=pro32)}
        for name, pr in rows.items():
            print(f"  res{lat.res(l):>2} {name:15s}", ' '.join(f"{k}:{pr.get(k,np.nan)-ref[k]:+.4f}" for k in keys))
