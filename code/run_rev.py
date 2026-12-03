"""Controls requested in review. usage: python run_rev.py <qm9|asbase|training>
qm9: (1) promolecule scaled to the charge target (no network); (2) PARQ-N with the 4 and 8 pts/bohr networks;
     (3) minimum of the reconstructed density and its negative charge for PARQ and PARQ-N at 2 pts/bohr.
asbase/training: (1) only (light grid, no volume). Writes results/rev_<set>.json (resumable)."""
import sys, os, glob, json, numpy as np, torch
from core import *
C_TRAIN = 0.98483
s = sys.argv[1]; out = os.path.join(WORK, 'results', f'rev_{s}.json'); done = json.load(open(out)) if os.path.exists(out) else {}
if s == 'qm9':
    names = [l.split('\t')[0] for l in open(f'{GED}/margrg/qm9_adaptive_refinement_results_0.01.tsv').read().splitlines()[1:]]
    files = [f'{GED}/training_wfns/qm9/{n}' for n in names]
else: files = sorted(glob.glob(f'{GED}/training_wfns/{s}/*.wfn'))
def pack(pr, vol=None): return dict(N=pr['N'], VNE=pr['VNE'], Ex_LDA=pr['Ex_LDA'], Ec_VWN5=pr['Ec_VWN5'], dipole=pr['dipole'], Vol=vol)
for fpath in files:
    name = os.path.basename(fpath)[:-4]
    if name in done: continue
    try:
        w = read_wfn(fpath); Z, R = w['Z'], w['R']; lat = Lattice(R); pro32 = Promolecule(Z, R, torch.float32); feats = CubeFeatures(Z, R, pro32)
        grid = dict(radial_precision=1e-12, ang=(110, 590)) if s == 'qm9' else dict(radial_precision=1e-8, ang=(50, 194))
        P, W = becke_grid(w, **grid); Pt = torch.as_tensor(P, dtype=F64, device=DEV); Wt = torch.as_tensor(W, dtype=F64, device=DEV)
        rp = pro32(Pt).double(); Npro = float((Wt * rp).sum()); Nt = C_TRAIN * float(Z.sum()); sc = Nt / Npro
        box = (lat.start, lat.start + lat.size); p32 = lambda Q: pro32(Q).double()
        res = dict(nat=len(Z), nelec=int(Z.sum()), Rc=((Z[:, None] * R).sum(0) / Z.sum()).tolist(), Npro=Npro,
                   pro_scaled=pack(properties_on_grid(Pt, W, sc * rp, None, Z, R), iso_volume(lambda Q: sc * p32(Q), *box) if s == 'qm9' else None))
        if s == 'qm9':
            for l in (0, 1, 2):
                cubes = lat.all_cubes(l); n = lat.ncubes(l) * 8; A = np.zeros(tuple(n))
                for i in range(0, len(cubes), 4096):
                    c = cubes[i:i + 4096]; pv, lp = feats(lat, l, c); dd = (predict_cubes(gedcrn(lat.res(l)), pv, lp) - pv).cpu().numpy()
                    for cc, x in zip(c, dd): A[8 * cc[0]:8 * cc[0] + 8, 8 * cc[1]:8 * cc[1] + 8, 8 * cc[2]:8 * cc[2] + 8] = x
                f = LatticeField(A, lat.start, 1 / lat.res(l)); d = f(Pt); dp, dm = torch.clamp(d, min=0), torch.clamp(d, max=0)
                Np, Nm = float((Wt * dp).sum()), float((Wt * dm).sum()); La = (Nt - Npro - Nm) / Np
                rho_u = rp + d; rho_n = rp + La * dp + dm; rs = str(lat.res(l))
                res['stat' + rs] = dict(lam=La, min_parq=float(rho_u.min()), min_parqn=float(rho_n.min()), neg_parq=float((Wt * torch.clamp(rho_u, max=0)).sum()),
                                        neg_parqn=float((Wt * torch.clamp(rho_n, max=0)).sum()), frac_neg=float((rho_u < 0).double().mean()))
                if l > 0:
                    def fn(Q, f=f, La=La):
                        dq = f(Q); return p32(Q) + La * torch.clamp(dq, min=0) + torch.clamp(dq, max=0)
                    res['parqn' + rs] = pack(properties_on_grid(Pt, W, rho_n, None, Z, R), iso_volume(fn, *box))
                del f, A
        done[name] = res; json.dump(done, open(out, 'w')); print(name, len(Z), 'ok', flush=True)
    except Exception as e:
        print('FAILED', name, repr(e)[:160], flush=True)
        if 'CUDA' in repr(e): sys.exit(1)        # context is unusable after a CUDA error; the caller restarts and resumes
    torch.cuda.empty_cache()
print(s, len(done), 'done')
