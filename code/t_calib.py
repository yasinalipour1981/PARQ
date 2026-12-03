import glob, numpy as np, torch
from core import *
# PBE exchange check on H atom (spin scaling): Ex[n_up,0] = 0.5*Ex_unpol[2 n_up]; expected LDA -0.2680, PBE -0.3059
r = torch.linspace(1e-6, 40, 400001, dtype=F64, device=DEV); n = torch.exp(-2*r)/np.pi; dn = -2*n
g = torch.zeros(len(r),3,dtype=F64,device=DEV); g[:,0] = 2*dn
wr = 4*np.pi*r*r*(r[1]-r[0])
print('H atom Ex LDA %.4f PBE %.4f'%(0.5*float((wr*e_x_lda(2*n)).sum()), 0.5*float((wr*e_x_pbe(2*n,g)).sum())))
def stats(fpath, l=0):
    w = read_wfn(fpath); Z,R = w['Z'],w['R']; rho = wfn_density(w); pro = Promolecule(Z,R); lat = Lattice(R); feats = CubeFeatures(Z,R,pro)
    P,W = becke_grid(w,1e-10,(86,302)); Wt = torch.as_tensor(W,device=DEV); r = rho(P); rp = pro(P)
    cubes = lat.all_cubes(l); pv,lp = feats(lat,l,cubes); ml = predict_cubes(gedcrn(lat.res(l)),pv,lp)
    d = LatticeField(cubes_to_array(lat,l,cubes,ml-pv), lat.start, 1/lat.res(l))(P); dt = r-rp
    ref = properties_on_grid(P,W,r,None,Z,R)
    return w, P, W, rp, d, dt, ref, float((Wt*d*dt).sum()), float((Wt*d*d).sum())
tr = sorted(glob.glob(f'{GED}/training_wfns/training/*.wfn'))
num=den=0; lam_i=[]
for f in tr:
    try:
        w,P,W,rp,d,dt,ref,a,b = stats(f); num+=a; den+=b; lam_i.append(a/b)
    except Exception as e: print('skip', f[-20:], str(e)[:60])
lam = num/den; print('training molecules', len(lam_i), 'lambda pooled %.4f'%lam, 'per-mol mean %.4f sd %.4f min %.3f max %.3f'%(np.mean(lam_i),np.std(lam_i),min(lam_i),max(lam_i)))
E = {k:[] for k in ['N','VNE','Ex_LDA','mu']}; Ec = {k:[] for k in E}
for f in sorted(glob.glob(f'{GED}/training_wfns/qm9/*.wfn'))[:25]:
    w,P,W,rp,d,dt,ref,a,b = stats(f)
    p1 = properties_on_grid(P,W,rp+d,None,w['Z'],w['R']); p2 = properties_on_grid(P,W,rp+lam*d,None,w['Z'],w['R'])
    for k in E: E[k].append(abs(p1[k]-ref[k])); Ec[k].append(abs(p2[k]-ref[k]))
print('QM9 (25 mols) MAE  uncalibrated:', {k:round(float(np.mean(v)),4) for k,v in E.items()})
print('QM9 (25 mols) MAE  calibrated  :', {k:round(float(np.mean(v)),4) for k,v in Ec.items()})
