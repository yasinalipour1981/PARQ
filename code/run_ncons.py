"""Charge-constrained PARQ. usage: python run_ncons.py <qm9|training|asbase> [--novol] [--light]
Residual d = spline(rho_ML - rho_pro) at 2 pts/bohr. Variants (lambda fixed by int rho = c*N_elec, c from the 19 training molecules):
  all : rho_pro + lam*d ;  acc : rho_pro + lam*max(d,0) + min(d,0) ;  dep : rho_pro + max(d,0) + lam*min(d,0)
--light: lighter atom-centered grid, single precision densities, no gradients (for large molecules).
Writes results/ncons_<set>.json (resumable)."""
import sys, os, glob, json, numpy as np, torch
from core import *
C_TRAIN = 0.98483          # mean of sum(occupations)/N_elec over training_wfns/training/*.wfn (code/t_c.py)
s = sys.argv[1]; novol = '--novol' in sys.argv; light = '--light' in sys.argv
out = os.path.join(WORK, 'results', f'ncons_{s}.json'); done = json.load(open(out)) if os.path.exists(out) else {}
if s == 'qm9':
    names = [l.split('\t')[0] for l in open(f'{GED}/margrg/qm9_adaptive_refinement_results_0.01.tsv').read().splitlines()[1:]]
    files = [f'{GED}/training_wfns/qm9/{n}' for n in names]
else: files = sorted(glob.glob(f'{GED}/training_wfns/{s}/*.wfn'))
def pack(pr, vol=None):
    d = {k: pr[k] for k in ('N', 'VNE', 'Ex_LDA', 'Ec_VWN5', 'dipole')}; d['Ex_PBE'] = pr.get('Ex_PBE'); d['Vol'] = vol; return d
for fpath in files:
    name = os.path.basename(fpath)[:-4]
    if name in done: continue
    try:
        w = read_wfn(fpath); Z, R = w['Z'], w['R']; lat = Lattice(R); pro32 = Promolecule(Z, R, torch.float32); feats = CubeFeatures(Z, R, pro32)
        fine = dict(radial_precision=1e-8, ang=(50, 194)) if light else (dict(radial_precision=1e-12, ang=(110, 590)) if s == 'qm9' else dict(radial_precision=1e-10, ang=(86, 302)))
        P, W = becke_grid(w, **fine); Pt = torch.as_tensor(P, dtype=F64, device=DEV); Wt = torch.as_tensor(W, dtype=F64, device=DEV)
        box = (lat.start, lat.start + lat.size); vol = (lambda fn: None) if novol else (lambda fn: iso_volume(fn, *box))
        jq = os.path.join(WORK, 'results', 'qm9', name + '.json'); old = json.load(open(jq)) if (s == 'qm9' and os.path.exists(jq)) else None
        if old: ref = old['ref']
        else:
            rho32 = wfn_density(w, torch.float32)
            if light: ref = properties_on_grid(Pt, W, rho32(Pt).double(), None, Z, R)
            else:
                r, g = wfn_density(w)(Pt, grad=True); ref = properties_on_grid(Pt, W, r, g, Z, R); del r, g
            ref['Vol'] = None if novol else iso_volume(rho32, *box, depth=5); ref.setdefault('Ex_PBE', None)
        cubes = lat.all_cubes(0); pv, lp = feats(lat, 0, cubes); y = predict_cubes(gedcrn(2), pv, lp)
        f = LatticeField(cubes_to_array(lat, 0, cubes, y - pv), lat.start, 0.5)
        if light: rp, gp = pro32(Pt).double(), None; d, gd = f(Pt), None
        else: rp, gp = Promolecule(Z, R)(Pt, grad=True); d, gd = f(Pt, grad=True)
        G = lambda a, b: None if gp is None else gp + torch.where((d > 0)[:, None], a * gd, b * gd)
        dp, dm = torch.clamp(d, min=0), torch.clamp(d, max=0)
        Npro, Np, Nm = float((Wt * rp).sum()), float((Wt * dp).sum()), float((Wt * dm).sum()); Nt = C_TRAIN * float(Z.sum())
        lam = dict(all=(Nt - Npro) / (Np + Nm), acc=(Nt - Npro - Nm) / Np, dep=(Nt - Npro - Np) / Nm)
        fp = lambda Q: torch.clamp(f(Q), min=0); fm = lambda Q: torch.clamp(f(Q), max=0); p32 = lambda Q: pro32(Q).double()
        res = dict(nat=len(Z), nelec=int(Z.sum()), ref={k: ref[k] for k in ('N', 'VNE', 'Ex_LDA', 'Ec_VWN5', 'dipole', 'Ex_PBE', 'Vol')}, lam=lam, Npro=Npro, Nacc=Np, Ndep=Nm,
                   promolecule=pack(properties_on_grid(Pt, W, rp, gp, Z, R), old['promol']['Vol'] if old else vol(p32)),
                   parq=pack(properties_on_grid(Pt, W, rp + d, G(1.0, 1.0), Z, R), old['parq']['2']['Vol'] if old else vol(lambda Q: p32(Q) + f(Q))))
        L, La, Ld = lam['all'], lam['acc'], lam['dep']
        res['acc'] = pack(properties_on_grid(Pt, W, rp + La * dp + dm, G(La, 1.0), Z, R), vol(lambda Q: p32(Q) + La * fp(Q) + fm(Q)))
        if not light:
            res['all'] = pack(properties_on_grid(Pt, W, rp + L * d, G(L, L), Z, R), vol(lambda Q: p32(Q) + L * f(Q)))
            res['dep'] = pack(properties_on_grid(Pt, W, rp + dp + Ld * dm, G(1.0, Ld), Z, R), vol(lambda Q: p32(Q) + fp(Q) + Ld * fm(Q)))
        done[name] = res; json.dump(done, open(out, 'w'))
        print(name, len(Z), {k: round(v, 3) for k, v in lam.items()}, 'dVNE parq %+.2f acc %+.2f' % (res['parq']['VNE'] - ref['VNE'], res['acc']['VNE'] - ref['VNE']), flush=True)
    except Exception as e:
        print('FAILED', name, repr(e)[:160], flush=True)
    torch.cuda.empty_cache()
# summary
D2 = 2.541746
def err(a, ref):
    mu = D2 * np.linalg.norm(np.array(a['dipole']) - np.array(ref['dipole'])); nn = lambda x, y: (x - y) if x is not None and y is not None else np.nan
    return [a['N'] - ref['N'], a['VNE'] - ref['VNE'], a['Ex_LDA'] + a['Ec_VWN5'] - ref['Ex_LDA'] - ref['Ec_VWN5'], mu, nn(a.get('Ex_PBE'), ref.get('Ex_PBE')), nn(a.get('Vol'), ref.get('Vol'))]
print(f"\n{s}: {len(done)} molecules   MAE:   N (e)   VNE (Eh)  Exc (Eh) dipole (D) ExPBE (Eh) Vol (bohr3)")
for k in ('promolecule', 'parq', 'all', 'acc', 'dep'):
    rr = [r for r in done.values() if k in r]
    if rr:
        v = np.abs(np.array([err(r[k], r['ref']) for r in rr], float)); print(f'{k:12s} n={len(rr):3d}', ' '.join(f'{x:9.3f}' for x in np.nanmean(v, 0)))
print('lambda acc mean %.3f sd %.3f' % (np.mean([r['lam']['acc'] for r in done.values()]), np.std([r['lam']['acc'] for r in done.values()])))
