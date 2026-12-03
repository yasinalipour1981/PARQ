"""Checks added before submission. usage: python run_smooth.py [n_molecules]
(1) Kink-free charge constraint on the 100 QM9 molecules: rho = rho_pro + d + k*s_eps(d), where s_eps is a C1 ramp
    (0 for d <= 0, d^2/(2 eps) for 0 < d < eps, d - eps/2 above) and k is fixed by the target count; eps = 1e-3 and 1e-2 au.
    The sharp constraint of the paper is the limit eps -> 0 (k = lambda - 1).
(2) Oracle PARQ-N: the sharp constraint applied to exact samples of the reference density at the lattice points.
    This is the integration term of PARQ-N in the sense of the error budget.
Writes results/smooth_qm9.json (resumable; exits on a CUDA error so that a shell loop can restart it)."""
import sys, os, json, numpy as np, torch
from core import *
C_TRAIN = 0.98483; EPS = (1e-3, 1e-2)
out = os.path.join(WORK, 'results', 'smooth_qm9.json'); done = json.load(open(out)) if os.path.exists(out) else {}
names = [l.split('\t')[0] for l in open(f'{GED}/margrg/qm9_adaptive_refinement_results_0.01.tsv').read().splitlines()[1:]]
if len(sys.argv) > 1: names = names[:int(sys.argv[1])]
def pack(pr, vol): return dict(N=pr['N'], VNE=pr['VNE'], Ex_LDA=pr['Ex_LDA'], Ec_VWN5=pr['Ec_VWN5'], Ex_PBE=pr.get('Ex_PBE'), dipole=pr['dipole'], Vol=vol)
def ramp(d, e): return torch.where(d >= e, d - e / 2, torch.clamp(d, min=0) ** 2 / (2 * e))
for n in names:
    name = n[:-4]
    if name in done: continue
    try:
        w = read_wfn(f'{GED}/training_wfns/qm9/{n}'); Z, R = w['Z'], w['R']; lat = Lattice(R); pro32 = Promolecule(Z, R, torch.float32); feats = CubeFeatures(Z, R, pro32)
        P, W = becke_grid(w, radial_precision=1e-12, ang=(110, 590)); Pt = torch.as_tensor(P, dtype=F64, device=DEV); Wt = torch.as_tensor(W, dtype=F64, device=DEV)
        box = (lat.start, lat.start + lat.size); p32 = lambda Q: pro32(Q).double()
        cubes = lat.all_cubes(0); pv, lp = feats(lat, 0, cubes); y = predict_cubes(gedcrn(2), pv, lp)
        rp, gp = Promolecule(Z, R)(Pt, grad=True); Npro = float((Wt * rp).sum()); Nt = C_TRAIN * float(Z.sum()); res = dict(nat=len(Z), Nt=Nt, Npro=Npro)
        # (1) smooth constraint on the network residual
        f = LatticeField(cubes_to_array(lat, 0, cubes, y - pv), lat.start, 0.5); d, gd = f(Pt, grad=True); Nd = float((Wt * d).sum())
        for e in EPS:
            s = ramp(d, e); k = (Nt - Npro - Nd) / float((Wt * s).sum()); ds = torch.clamp(d / e, 0, 1)
            pr = properties_on_grid(Pt, W, rp + d + k * s, gp + gd * (1 + k * ds)[:, None], Z, R)
            def fn(Q, k=k, e=e):
                q = f(Q); return p32(Q) + q + k * ramp(q, e)
            res['smooth%g' % e] = dict(pack(pr, iso_volume(fn, *box)), k=k)
        # (2) sharp constraint on exact samples
        Pl = torch.as_tensor(lat.points(0, cubes).reshape(-1, 3), dtype=F64, device=DEV); ex = wfn_density(w, torch.float32)(Pl).double().view(-1, 8, 8, 8)
        fo = LatticeField(cubes_to_array(lat, 0, cubes, ex - pv), lat.start, 0.5); do, gdo = fo(Pt, grad=True)
        dp, dm = torch.clamp(do, min=0), torch.clamp(do, max=0); La = (Nt - Npro - float((Wt * dm).sum())) / float((Wt * dp).sum())
        res['oracle_parq'] = pack(properties_on_grid(Pt, W, rp + do, gp + gdo, Z, R), None)
        def fo_n(Q, La=La):
            q = fo(Q); return p32(Q) + La * torch.clamp(q, min=0) + torch.clamp(q, max=0)
        res['oracle_acc'] = dict(pack(properties_on_grid(Pt, W, rp + La * dp + dm, gp + torch.where((do > 0)[:, None], La * gdo, gdo), Z, R), iso_volume(fo_n, *box)), lam=La)
        done[name] = res; json.dump(done, open(out, 'w')); print(name, len(Z), 'k %.3f %.3f  oracle lam %.4f' % (res['smooth0.001']['k'], res['smooth0.01']['k'], La), flush=True)
    except Exception as ex_:
        print('FAILED', name, repr(ex_)[:200], flush=True)
        if 'CUDA' in repr(ex_): sys.exit(1)
    torch.cuda.empty_cache()
print('qm9', len(done), 'done')
