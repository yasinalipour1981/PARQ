"""Test: charge-constrained PARQ. Scale the learned residual so that the density integrates to c*N_elec,
with c taken from the training molecules only (0.98483)."""
import glob, json, os, numpy as np, torch
from core import *
C_TRAIN = 0.98483
D2 = 2.541746
files = sorted(glob.glob(f'{WORK}/results/qm9/*.json'))
E = {}
def add(tag, pr, ref, vol=None):
    mu = np.linalg.norm(np.array(pr['dipole']) - np.array(ref['dipole']))
    E.setdefault(tag, []).append([pr['N'] - ref['N'], pr['VNE'] - ref['VNE'], pr['Ex_LDA'] + pr['Ec_VWN5'] - ref['Ex_LDA'] - ref['Ec_VWN5'], D2 * mu, (vol - ref['Vol']) if vol is not None else np.nan])
lam_all = []; LP = []; LM = []
for jf in files:
    r = json.load(open(jf)); ref = r['ref']; w = read_wfn(f"{GED}/training_wfns/qm9/{r['name']}.wfn"); Z, R = w['Z'], w['R']
    pro32 = Promolecule(Z, R, torch.float32); lat = Lattice(R); feats = CubeFeatures(Z, R, pro32); cubes = lat.all_cubes(0)
    P, W = becke_grid(w, 1e-10, (86, 302)); Pt = torch.as_tensor(P, dtype=F64, device=DEV); Wt = torch.as_tensor(W, dtype=F64, device=DEV)
    pv, lp = feats(lat, 0, cubes); y = predict_cubes(gedcrn(2), pv, lp)
    f = LatticeField(cubes_to_array(lat, 0, cubes, y - pv), lat.start, 0.5); rp = pro32(Pt).double(); d = f(Pt)
    Npro = float((Wt * rp).sum()); Nd = float((Wt * d).sum()); Nt = C_TRAIN * float(Z.sum())
    lam = (Nt - Npro) / Nd; lam_all.append(lam)
    vol = lambda fn: iso_volume(fn, lat.start, lat.start + lat.size)
    add('promolecule', properties_on_grid(Pt, W, rp, None, Z, R), ref, r['promol']['Vol'])
    add('PARQ', properties_on_grid(Pt, W, rp + d, None, Z, R), ref, r['parq']['2']['Vol'])
    add('PARQ-N: scale residual', properties_on_grid(Pt, W, rp + lam * d, None, Z, R), ref, vol(lambda Q: pro32(Q).double() + lam * f(Q)))
    dp = torch.clamp(d, min=0); dm = torch.clamp(d, max=0); Np = float((Wt * dp).sum()); Nm = float((Wt * dm).sum())
    lp_ = (Nt - Npro - Nm) / Np; lm_ = (Nt - Npro - Np) / Nm; LP.append(lp_); LM.append(lm_)
    add('PARQ-N+: scale accumulation', properties_on_grid(Pt, W, rp + lp_ * dp + dm, None, Z, R), ref, vol(lambda Q: pro32(Q).double() + lp_ * torch.clamp(f(Q), min=0) + torch.clamp(f(Q), max=0)))
    add('scale depletion only', properties_on_grid(Pt, W, rp + dp + lm_ * dm, None, Z, R), ref, vol(lambda Q: pro32(Q).double() + torch.clamp(f(Q), min=0) + lm_ * torch.clamp(f(Q), max=0)))
    mu_ = (Nt - Npro - Nd) / Npro
    add('add mu*rho_pro', properties_on_grid(Pt, W, rp * (1 + mu_) + d, None, Z, R), ref)
    s_ = Nt / (Npro + Nd)
    add('renormalize all', properties_on_grid(Pt, W, s_ * (rp + d), None, Z, R), ref)
    torch.cuda.empty_cache()
print(len(files), 'molecules; lambda mean %.3f sd %.3f min %.3f max %.3f' % (np.mean(lam_all), np.std(lam_all), min(lam_all), max(lam_all)))
print('lambda+ mean %.3f sd %.3f | lambda- mean %.3f sd %.3f' % (np.mean(LP), np.std(LP), np.mean(LM), np.std(LM)))
print(f"{'':24s}   N (e)     VNE (Eh)   Exc (Eh)  dipole (D)  Vol (bohr3)   [MAE]")
for k, v in E.items():
    v = np.abs(np.array(v)); print(f'{k:28s}', ' '.join(f'{x:9.3f}' for x in np.nanmean(v, 0)))
