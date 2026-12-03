import sys, glob, numpy as np, torch
from core import *
files = sorted(glob.glob(f'{GED}/training_wfns/qm9/*.wfn'))[:3]
edges = torch.tensor([0,0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0,5.0,99.],dtype=F64,device=DEV)
for fpath in files:
    w = read_wfn(fpath); Z,R = w['Z'],w['R']; rho = wfn_density(w); pro = Promolecule(Z,R); lat = Lattice(R); feats = CubeFeatures(Z,R,pro)
    P,W = becke_grid(w,1e-12,(110,590)); Pt=torch.as_tensor(P,device=DEV); Wt=torch.as_tensor(W,device=DEV)
    r = rho(P); rp = pro(P); D = torch.cdist(Pt, torch.as_tensor(R,device=DEV)); dmin = D.min(1).values
    kern = (torch.as_tensor(Z,dtype=F64,device=DEV)/D).sum(1)
    print('\n',w['name'],'true delta=rho-pro: N',round(float((Wt*(r-rp)).sum()),4))
    for l in (0,1,2):
        cubes = lat.all_cubes(l); pv,lp = feats(lat,l,cubes)
        ml = predict_cubes(gedcrn(lat.res(l)),pv,lp)
        ex = rho(torch.as_tensor(lat.points(l,cubes).reshape(-1,3),device=DEV)).view(-1,8,8,8)
        for name,vals in (('oracle',ex),('ML',ml)):
            f = LatticeField(cubes_to_array(lat,l,cubes,vals-pv), lat.start, 1/lat.res(l))
            e = rp + f(P) - r
            b = torch.bucketize(dmin, edges)-1
            dN = [float((Wt*e)[b==i].sum()) for i in range(len(edges)-1)]
            dV = [float(-(Wt*e*kern)[b==i].sum()) for i in range(len(edges)-1)]
            print(f' res{lat.res(l)} {name:6s} dN  ', ' '.join(f'{x:+.3f}' for x in dN))
            print(f' res{lat.res(l)} {name:6s} dVNE', ' '.join(f'{x:+.3f}' for x in dV))
print('bins', edges.tolist())
