"""Lattice (Riemann) quadrature of model densities: closed-form RMS errors over random nucleus offsets versus direct
numerical lattice sums. (1) hydrogen-like 1s density (cusp), variable a = Z*h. (2) normalized Gaussian exp(-alpha r^2)
(no cusp), variable b = sqrt(alpha)*h: the count converges exponentially, the nuclear attraction still as h^2."""
import json, numpy as np, torch
from scipy.special import dawsn
from core import DEV, F64, WORK
torch.manual_seed(0)
M = 30; m = np.arange(-M, M + 1); m2 = (m[:, None, None] ** 2 + m[None, :, None] ** 2 + m[None, None, :] ** 2).ravel().astype(float); m2 = m2[m2 > 0]
S8 = float((m2 ** -4.0).sum()); S4 = 16.532316                      # sum |m|^-4 over Z^3 \ 0 (the truncated sum gives %.3f)
def rms_hyd(a): return float(np.sqrt(((1 + np.pi ** 2 * m2 / a ** 2) ** -4).sum())), float(np.sqrt(((1 + np.pi ** 2 * m2 / a ** 2) ** -2).sum()))
def rms_gau(b):
    k = 2 * np.pi * np.sqrt(m2) / b                                # alpha = 1, h = b
    cN = np.exp(-k * k / 4); cV = (4 * np.pi / k) * np.pi ** -1.5 * dawsn(k / 2) / (2 / np.sqrt(np.pi))
    return float(np.sqrt((cN ** 2).sum())), float(np.sqrt((cV ** 2).sum()))
def direct(a, kind, nu=64):
    """h = a; hydrogen-like with Z = 1 or Gaussian with alpha = 1. Direct sums over the lattice for nu random offsets."""
    K = int(np.ceil((13.0 if kind == 'hyd' else 7.0) / a)) + 1; k = torch.arange(-K, K + 1, dtype=F64, device=DEV); eN, eV = [], []
    for _ in range(nu):
        u = torch.rand(3, dtype=F64, device=DEV); ax = [(k - u[i]) * a for i in range(3)]
        r = torch.sqrt(ax[0][:, None, None] ** 2 + ax[1][None, :, None] ** 2 + ax[2][None, None, :] ** 2)
        f = torch.exp(-2 * r) / np.pi if kind == 'hyd' else torch.exp(-r * r) / np.pi ** 1.5; V0 = 1.0 if kind == 'hyd' else 2 / np.sqrt(np.pi)
        eN.append(float(f.sum() * a ** 3 - 1)); eV.append(float((f / r).sum() * a ** 3 / V0 - 1))
    return float(np.sqrt(np.mean(np.square(eN)))), float(np.sqrt(np.mean(np.square(eV))))
out = dict(S8=S8, S4=S4, cN=float(np.sqrt(S8)), cV=float(np.sqrt(S4)), a=[], exactN=[], exactV=[], dirN=[], dirV=[],
           gb=[], gexactN=[], gexactV=[], gdirN=[], gdirV=[], gcV=float(np.sqrt(S4) / (2 * np.pi ** 2)))
print('prefactors: N %.4f (Zh/pi)^4, V %.4f (Zh/pi)^2 ; Gaussian V %.4f alpha h^2' % (out['cN'], out['cV'], out['gcV']))
for a in [0.0625, 0.09375, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
    eN, eV = rms_hyd(a); dN, dV = direct(a, 'hyd', 48 if a < 0.1 else 96)
    for k_, v in zip(['a', 'exactN', 'exactV', 'dirN', 'dirV'], [a, eN, eV, dN, dV]): out[k_].append(v)
    print(f'hyd a={a:<7} N: closed {eN:.3e} direct {dN:.3e} | V: closed {eV:.3e} direct {dV:.3e}')
for b in [0.25, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0]:
    eN, eV = rms_gau(b); dN, dV = direct(b, 'gau', 96)
    for k_, v in zip(['gb', 'gexactN', 'gexactV', 'gdirN', 'gdirV'], [b, eN, eV, dN, dV]): out[k_].append(v)
    print(f'gau b={b:<5} N: closed {eN:.3e} direct {dN:.3e} lead {np.sqrt(6)*np.exp(-np.pi**2/b**2):.3e} | V: closed {eV:.3e} direct {dV:.3e} lead {out["gcV"]*b*b:.3e}')
json.dump(out, open(f'{WORK}/results/theory.json', 'w'))
