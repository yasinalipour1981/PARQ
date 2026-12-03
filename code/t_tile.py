import glob, numpy as np, torch
from core import *
files = sorted(glob.glob(f'{GED}/training_wfns/qm9/*.wfn'))[:6]
def predict_shifted(lat, l, feats, model, shift):
    """Predict on the level-l lattice with the cube tiling shifted by 'shift' points (0..7) per axis.
    Returns full lattice array (points not covered by shifted tiling -> nan)."""
    n = lat.ncubes(l)*8; res = lat.res(l)
    nc = (n - shift)//8                                    # cubes that fit
    cubes = np.stack(np.meshgrid(*[np.arange(k) for k in nc], indexing='ij'),-1).reshape(-1,3)
    lat2 = Lattice.__new__(Lattice); lat2.__dict__.update(lat.__dict__); lat2.start = lat.start + shift/res
    pv, lp = feats(lat2, l, cubes); y = predict_cubes(model, pv, lp)
    A = np.full(tuple(n), np.nan); Pv = np.full(tuple(n), np.nan)
    for c, x, p in zip(cubes, y.cpu().numpy(), pv.cpu().numpy()):
        s = 8*c + shift
        A[s[0]:s[0]+8, s[1]:s[1]+8, s[2]:s[2]+8] = x; Pv[s[0]:s[0]+8, s[1]:s[1]+8, s[2]:s[2]+8] = p
    return A, Pv
pos_err = np.zeros(8); pos_cnt = np.zeros(8)
for fpath in files:
    w = read_wfn(fpath); Z,R = w['Z'],w['R']; rho = wfn_density(w); pro = Promolecule(Z,R); lat = Lattice(R); feats = CubeFeatures(Z,R,pro)
    P,W = becke_grid(w,1e-12,(110,590)); r,g = rho(P,grad=True); ref = properties_on_grid(P,W,r,g,Z,R); rp = pro(P)
    l=0; cubes = lat.all_cubes(l); n = lat.ncubes(l)*8
    Pl = torch.as_tensor(lat.points(l,cubes).reshape(-1,3),device=DEV)
    ex = cubes_to_array(lat,l,cubes, rho(Pl).view(-1,8,8,8)); pvA = cubes_to_array(lat,l,cubes, pro(Pl).view(-1,8,8,8))
    A0,_ = predict_shifted(lat,l,feats,gedcrn(2),np.array([0,0,0]))
    # error vs position within cube (distance to nearest face, 0..3), weighted abs error
    idx = np.indices(A0.shape)%8; dface = np.minimum(idx, 7-idx).min(0)
    for d in range(4):
        m = (dface==d) & (ex>1e-3); pos_err[d] += np.abs(A0-ex)[m].sum(); pos_cnt[d] += m.sum()
    # tiling average over shifts {0,4}^3
    S = np.zeros(A0.shape); C = np.zeros(A0.shape)
    for sx in (0,4):
        for sy in (0,4):
            for sz in (0,4):
                A,_ = predict_shifted(lat,l,feats,gedcrn(2),np.array([sx,sy,sz])); m = ~np.isnan(A); S[m]+=A[m]; C[m]+=1
    Aavg = S/np.maximum(C,1)
    # center-crop tiling: keep prediction from the tiling where the point is most interior
    out = {}
    for name, arr in (('single',A0),('tile-avg',Aavg)):
        f = LatticeField(arr-pvA, lat.start, 0.5); rr = rp+f(P); pr = properties_on_grid(P,W,rr,None,Z,R)
        out[name] = (pr['N']-ref['N'], pr['VNE']-ref['VNE'], pr['Ex_LDA']-ref['Ex_LDA'], np.abs(arr-ex).mean())
    print(w['name'][9:15], ' | '.join(f"{k}: dN {v[0]:+.3f} dVNE {v[1]:+.2f} dEx {v[2]:+.3f} MAE {v[3]:.2e}" for k,v in out.items()))
print('mean |err| by distance-to-face 0..3:', pos_err/pos_cnt)
