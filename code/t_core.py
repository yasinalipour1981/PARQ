import time, numpy as np, torch
from core import *
w = read_wfn(f'{GED}/training_wfns/qm9/dsgdb9nsd_000140_sp.wfn')
print(w['name'], w['Z'], w['C'].shape, 'Nocc', w['occ'].sum())
rho = wfn_density(w)
for ang in [(110,590)]:
    t=time.time(); P,W = becke_grid(w, 1e-12, ang); r,g = rho(P, grad=True); torch.cuda.synchronize()
    pr = properties_on_grid(P, W, r, g, w['Z'], w['R']); print(ang, len(W), f'{time.time()-t:.2f}s', {k:(round(v,6) if isinstance(v,float) else v) for k,v in pr.items() if k!='dipole'})
pro = Promolecule(w['Z'], w['R']); rp = pro(P)
print('promol N', float((torch.as_tensor(W,device=DEV)*rp).sum()))
for z in [1,6,7,8,9]:
    a=Promolecule([z],[[0,0,0]]); print(ELEM[z], 'atom N', round(float((torch.as_tensor(W,device=DEV)*a(P-w['R'][0])).sum()),5))
# VWN5 check
for rs in [1.0,2.0,5.0]:
    d = torch.tensor([3/(4*np.pi*rs**3)],dtype=F64,device=DEV); print('rs',rs,'eps_c',float(e_c_vwn5(d)/d))
# model equality and timing
lat = Lattice(w['R']); feats = CubeFeatures(w['Z'], w['R'], pro); cubes = lat.all_cubes(0)
t=time.time(); pr2, lp2 = feats(lat, 0, cubes); torch.cuda.synchronize(); tf=time.time()-t
m = gedcrn(2); t=time.time(); y = predict_cubes(m, pr2, lp2); torch.cuda.synchronize(); tb=time.time()-t
t=time.time(); y2 = predict_cubes_reference_style(m, pr2, lp2); tr=time.time()-t
print('cubes', len(cubes), 'feat %.4fs batched %.4fs ref-style %.3fs (%.4f s/cube)'%(tf,tb,tr,tr/len(cubes)), 'maxdiff', np.abs(y.cpu().numpy()-y2).max())
