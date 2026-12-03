"""Grid-free check of the reference values: N = Tr(D S) and V_NE = -sum_C Z_C Tr(D V_C) from the Gaussian primitives of the
wfn file (McMurchie-Davidson scheme, numpy, CPU). usage: python analytic.py [n_molecules]"""
import sys, os, json, numpy as np
from scipy.special import gammainc, gamma
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); GED = os.path.join(WORK, 'gedcrn'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def boys(n, x):
    x = np.asarray(x, float); out = np.full(x.shape, 1.0 / (2 * n + 1)); m = x > 1e-10
    out[m] = gammainc(n + 0.5, x[m]) * gamma(n + 0.5) / (2 * x[m] ** (n + 0.5)); s = (~m)
    out[s] = 1.0 / (2 * n + 1) - x[s] / (2 * n + 3)
    return out

def hermite_E(a, b, Q, lmax=3):
    """E[i][j][t] arrays over pairs for one Cartesian direction; Q = A - B."""
    p = a + b; mu = a * b / p; E = {(0, 0, 0): np.exp(-mu * Q * Q)}
    get = lambda i, j, t: E.get((i, j, t), 0.0) if (0 <= t <= i + j) else 0.0
    for i in range(lmax + 1):
        for j in range(lmax + 1):
            if i == 0 and j == 0: continue
            for t in range(i + j + 1):
                if i > 0: E[(i, j, t)] = get(i - 1, j, t - 1) / (2 * p) - (b / p) * Q * get(i - 1, j, t) + (t + 1) * get(i - 1, j, t + 1)
                else: E[(i, j, t)] = get(i, j - 1, t - 1) / (2 * p) + (a / p) * Q * get(i, j - 1, t) + (t + 1) * get(i, j - 1, t + 1)
    return E

def pick(E, la, lb, t, n):
    out = np.zeros(n)
    for i in range(4):
        for j in range(4):
            m = (la == i) & (lb == j)
            if m.any() and (i, j, t) in E: out[m] = np.broadcast_to(E[(i, j, t)], (n,))[m]
    return out

def integrals(w, chunk=20000):
    Z, R = w['Z'].astype(float), w['R']; cen, lmn, al = w['cen'], w['lmn'], w['alpha']; npr = len(al)
    D = (w['C'].T * w['occ']) @ w['C']                                   # primitive density matrix
    I, J = np.meshgrid(np.arange(npr), np.arange(npr), indexing='ij'); I, J = I.ravel(), J.ravel(); Dp = D.ravel()
    Ntot = 0.0; Vtot = 0.0
    for s in range(0, len(I), chunk):
        i, j, d = I[s:s + chunk], J[s:s + chunk], Dp[s:s + chunk]; n = len(i)
        a, b = al[i], al[j]; A, B = R[cen[i]], R[cen[j]]; p = a + b; P = (a[:, None] * A + b[:, None] * B) / p[:, None]
        E = [hermite_E(a, b, A[:, k] - B[:, k]) for k in range(3)]; la, lb = lmn[i], lmn[j]
        S = np.ones(n)
        for k in range(3): S = S * pick(E[k], la[:, k], lb[:, k], 0, n)
        Ntot += float((d * S * (np.pi / p) ** 1.5).sum())
        PC = P[:, None, :] - R[None, :, :]; T = p[:, None] * (PC ** 2).sum(-1)       # (n, nat)
        Rn = {(0, 0, 0, m): (-2 * p[:, None]) ** m * boys(m, T) for m in range(19)}
        def Rt(t, u, v, m):
            if t < 0 or u < 0 or v < 0: return 0.0
            key = (t, u, v, m)
            if key not in Rn:
                if t > 0: val = (t - 1) * Rt(t - 2, u, v, m + 1) + PC[..., 0] * Rt(t - 1, u, v, m + 1)
                elif u > 0: val = (u - 1) * Rt(t, u - 2, v, m + 1) + PC[..., 1] * Rt(t, u - 1, v, m + 1)
                else: val = (v - 1) * Rt(t, u, v - 2, m + 1) + PC[..., 2] * Rt(t, u, v - 1, m + 1)
                Rn[key] = val
            return Rn[key]
        Vp = np.zeros(n)
        for t in range(7):
            Ex = pick(E[0], la[:, 0], lb[:, 0], t, n)
            if not Ex.any(): continue
            for u in range(7):
                Ey = pick(E[1], la[:, 1], lb[:, 1], u, n)
                if not Ey.any(): continue
                for v in range(7):
                    Ez = pick(E[2], la[:, 2], lb[:, 2], v, n)
                    if not Ez.any(): continue
                    Vp += Ex * Ey * Ez * (Rt(t, u, v, 0) * Z[None, :]).sum(1)
        Vtot += float((d * Vp * 2 * np.pi / p).sum())
    return Ntot, -Vtot

if __name__ == '__main__':
    from core import read_wfn
    nm = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    names = [l.split('\t')[0] for l in open(f'{GED}/margrg/qm9_adaptive_refinement_results_0.01.tsv').read().splitlines()[1:]][:nm]
    out = {}
    for n in names:
        w = read_wfn(f'{GED}/training_wfns/qm9/{n}'); N, V = integrals(w); ref = json.load(open(f'{WORK}/results/qm9/{n[:-4]}.json'))['ref']
        out[n[:-4]] = dict(N_analytic=N, VNE_analytic=V, N_grid=ref['N'], VNE_grid=ref['VNE'], sum_occ=float(w['occ'].sum()))
        print(n[9:15], 'N analytic %.6f grid %.6f sum occ %.6f | V_NE analytic %.5f grid %.5f diff %.1e' % (N, ref['N'], w['occ'].sum(), V, ref['VNE'], V - ref['VNE']), flush=True)
    json.dump(out, open(f'{WORK}/results/analytic_check.json', 'w'))
