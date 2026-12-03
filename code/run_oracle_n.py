"""Integration term of PARQ-N at 4 and 8 points per bohr: the sharp charge constraint applied to exact samples of the
reference density (oracle), same grid and promolecule precision as run_rev.py, no volume.
usage: python run_oracle_n.py [n_molecules]  -> results/oraclen_qm9.json (resumable; exits on a CUDA error)."""
import sys, os, json, numpy as np, torch
from core import *
C_TRAIN = 0.98483
out = os.path.join(WORK, 'results', 'oraclen_qm9.json'); done = json.load(open(out)) if os.path.exists(out) else {}
names = [l.split('\t')[0] for l in open(f'{GED}/margrg/qm9_adaptive_refinement_results_0.01.tsv').read().splitlines()[1:]]
if len(sys.argv) > 1: names = names[:int(sys.argv[1])]
for n in names:
    name = n[:-4]
    if name in done: continue
    try:
        w = read_wfn(f'{GED}/training_wfns/qm9/{n}'); Z, R = w['Z'], w['R']; lat = Lattice(R); pro32 = Promolecule(Z, R, torch.float32); rho32 = wfn_density(w, torch.float32)
        P, W = becke_grid(w, radial_precision=1e-12, ang=(110, 590)); Pt = torch.as_tensor(P, dtype=F64, device=DEV); Wt = torch.as_tensor(W, dtype=F64, device=DEV)
        rp = pro32(Pt).double(); Npro = float((Wt * rp).sum()); Nt = C_TRAIN * float(Z.sum()); res = {}
        for l in (0, 1, 2):
            cubes = lat.all_cubes(l); A = np.zeros(tuple(lat.ncubes(l) * 8))
            for i in range(0, len(cubes), 2048):
                c = cubes[i:i + 2048]; Pl = torch.as_tensor(lat.points(l, c).reshape(-1, 3), dtype=F64, device=DEV)
                dd = (rho32(Pl).double() - pro32(Pl).double()).view(-1, 8, 8, 8).cpu().numpy()
                for cc, x in zip(c, dd): A[8 * cc[0]:8 * cc[0] + 8, 8 * cc[1]:8 * cc[1] + 8, 8 * cc[2]:8 * cc[2] + 8] = x
            fo = LatticeField(A, lat.start, 1 / lat.res(l)); do = fo(Pt); dp, dm = torch.clamp(do, min=0), torch.clamp(do, max=0)
            La = (Nt - Npro - float((Wt * dm).sum())) / float((Wt * dp).sum()); pr = properties_on_grid(Pt, W, rp + La * dp + dm, None, Z, R)
            res[str(lat.res(l))] = dict(N=pr['N'], VNE=pr['VNE'], Ex_LDA=pr['Ex_LDA'], Ec_VWN5=pr['Ec_VWN5'], dipole=pr['dipole'], lam=La); del fo, A
        done[name] = res; json.dump(done, open(out, 'w')); print(name, len(Z), ' '.join('%s: lam %.4f' % (k, v['lam']) for k, v in res.items()), flush=True)
    except Exception as ex_:
        print('FAILED', name, repr(ex_)[:200], flush=True)
        if 'CUDA' in repr(ex_): sys.exit(1)
    torch.cuda.empty_cache()
print('qm9', len(done), 'done')
