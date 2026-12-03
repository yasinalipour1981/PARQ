import glob, numpy as np, torch
from core import *
names = [l.split('\t')[0] for l in open(f'{GED}/margrg/qm9_adaptive_refinement_results_0.01.tsv').read().splitlines()[1:]][20:32]
kinds = ['mae_sgd','mae_adam','grad_sgd','grad_adam']; keys = ['N','VNE','Ex_LDA','mu']
E = {}
for nm in names:
    w = read_wfn(f'{GED}/training_wfns/qm9/{nm}'); Z,R = w['Z'],w['R']; rho = wfn_density(w); pro = Promolecule(Z,R); lat = Lattice(R); feats = CubeFeatures(Z,R,Promolecule(Z,R,torch.float32))
    P,W = becke_grid(w,1e-10,(86,302)); r = rho(P); ref = properties_on_grid(P,W,r,None,Z,R); rp = pro(P)
    E.setdefault('promolecule',[]).append([properties_on_grid(P,W,rp,None,Z,R)[k]-ref[k] for k in keys])
    for l in (0,1):
        cubes = lat.all_cubes(l); pv,lp = feats(lat,l,cubes); ds = []
        for kd in kinds:
            d = LatticeField(cubes_to_array(lat,l,cubes,predict_cubes(gedcrn(lat.res(l),kd),pv,lp)-pv), lat.start, 1/lat.res(l))(P); ds.append(d)
            E.setdefault(f'res{lat.res(l)} {kd}',[]).append([properties_on_grid(P,W,rp+d,None,Z,R)[k]-ref[k] for k in keys])
        E.setdefault(f'res{lat.res(l)} ensemble4',[]).append([properties_on_grid(P,W,rp+sum(ds)/4,None,Z,R)[k]-ref[k] for k in keys])
        if l == 0: d2 = sum(ds)/4
    E.setdefault('res2+4 ensemble8',[]).append([properties_on_grid(P,W,rp+(d2+sum(ds)/4)/2,None,Z,R)[k]-ref[k] for k in keys])
print(f'{len(names)} molecules; MAE (mean signed) for', keys)
for k,v in E.items():
    v = np.array(v); print(f'{k:20s}', ' '.join(f'{np.abs(v[:,i]).mean():8.3f} ({v[:,i].mean():+7.3f})' for i in range(len(keys))))
