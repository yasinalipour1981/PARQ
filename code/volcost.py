"""Where the time of the isodensity volume goes: number of density evaluations made by iso_volume and the split of the
time between the promolecule and the spline. usage: python volcost.py [n_molecules]  -> results/volcost.json"""
import sys, os, json, time, numpy as np, torch
from core import *
names = [l.split('\t')[0] for l in open(f'{GED}/margrg/qm9_adaptive_refinement_results_0.01.tsv').read().splitlines()[1:]]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 10; out = {}
def sync():
    if str(DEV).startswith('cuda'): torch.cuda.synchronize()
for i, nm in enumerate(names[:n]):
    w = read_wfn(f'{GED}/training_wfns/qm9/{nm}'); Z, R = w['Z'], w['R']; lat = Lattice(R); pro32 = Promolecule(Z, R, torch.float32); feats = CubeFeatures(Z, R, pro32)
    cubes = lat.all_cubes(0); pv, lp = feats(lat, 0, cubes); y = predict_cubes(gedcrn(2), pv, lp); f = LatticeField(cubes_to_array(lat, 0, cubes, y - pv), lat.start, 0.5)
    cnt = [0, 0.0, 0.0]
    def fn(Q):
        sync(); t0 = time.perf_counter(); a = pro32(Q).double(); sync(); t1 = time.perf_counter(); b = f(Q); sync(); t2 = time.perf_counter()
        cnt[0] += Q.shape[0]; cnt[1] += t1 - t0; cnt[2] += t2 - t1; return a + b
    if i == 0: iso_volume(fn, lat.start, lat.start + lat.size)          # warm-up
    cnt[:] = [0, 0.0, 0.0]; sync(); t = time.perf_counter(); v = iso_volume(fn, lat.start, lat.start + lat.size); sync(); tot = time.perf_counter() - t
    out[nm[:-4]] = dict(nat=len(Z), points=cnt[0], t_pro=cnt[1], t_spline=cnt[2], t_total=tot, vol=v)
    print(nm[:-4], len(Z), '%.1f M points  promolecule %.0f ms  spline %.0f ms  total %.0f ms' % (cnt[0] / 1e6, 1e3 * cnt[1], 1e3 * cnt[2], 1e3 * tot), flush=True)
json.dump(out, open(os.path.join(WORK, 'results', 'volcost.json'), 'w'))
