import sys, numpy as np, torch
from core import *
name = sys.argv[1]
w = read_wfn(f'{GED}/training_wfns/qm9/{name}'); Z,R = w['Z'],w['R']; rho = wfn_density(w); pro = Promolecule(Z,R); pro32 = Promolecule(Z,R,torch.float32)
lat = Lattice(R); feats = CubeFeatures(Z,R,pro32)
P,W = becke_grid(w,1e-12,(110,590)); r,g = rho(P,grad=True); ref = properties_on_grid(P,W,r,g,Z,R); rp = pro(P)
keys = ['N','VNE','Ex_LDA','Ec_VWN5','mu']
for l in (0,3):
    cubes = lat.all_cubes(l); n = lat.ncubes(l)*8; A = np.zeros(tuple(n), dtype=np.float32)
    for i in range(0, len(cubes), 4096):
        c = cubes[i:i+4096]; pv,lp = feats(lat,l,c); d = (predict_cubes(gedcrn(lat.res(l)),pv,lp) - pv).cpu().numpy()
        for cc,x in zip(c,d): A[8*cc[0]:8*cc[0]+8, 8*cc[1]:8*cc[1]+8, 8*cc[2]:8*cc[2]+8] = x
    f = LatticeField(A, lat.start, 1/lat.res(l)); pr = properties_on_grid(P,W,rp+f(P),None,Z,R)
    print(name[9:15], f'PARQ{lat.res(l):<2}', ' '.join(f'{k}:{pr[k]-ref[k]:+.4f}' for k in keys), flush=True)
    del f, A; torch.cuda.empty_cache()
