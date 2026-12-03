"""Core library: wfn densities on GPU, promolecule, GED-CRN lattice/cubes, B-spline residual
reconstruction, Becke grids, functionals. All lengths in bohr, energies in hartree."""
import os, re, sys, glob, json, time
import numpy as np
import torch
import h5py

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GED = os.path.join(WORK, 'gedcrn')
sys.path.insert(0, GED)  # GED-CRN checkpoints are pickled modules of model.GED_CNN1
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
F64 = torch.float64

TYPE2EXP = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[2,0,0],[0,2,0],[0,0,2],[1,1,0],[1,0,1],[0,1,1],
    [3,0,0],[0,3,0],[0,0,3],[2,1,0],[2,0,1],[0,2,1],[1,2,0],[1,0,2],[0,1,2],[1,1,1]])
NUM = re.compile(r'[-+]?\d*\.\d+[DE][-+]\d\d')
ELEM = {1:'H',5:'B',6:'C',7:'N',8:'O',9:'F',11:'Na',13:'Al',14:'Si',15:'P',16:'S',17:'Cl',29:'Cu',34:'Se',35:'Br'}

# ----------------------------------------------------------------------------- wfn
def read_wfn(path):
    L = open(path).read().splitlines()
    h = L[1].split(); nmo, nprim, nat = int(h[1]), int(h[4]), int(h[6])
    Z, R = [], []
    for s in L[2:2 + nat]:
        nums = re.findall(r'[-+]?\d+\.\d+', s.split(')')[1])
        R.append([float(x) for x in nums[:3]]); Z.append(int(round(float(s.split('CHARGE =')[1]))))
    cen, typ, ex, occ, C = [], [], [], [], []
    for s in L[2 + nat:]:
        if s.startswith('CENTRE'):
            t = s[20:]; cen += [int(t[i:i + 3]) for i in range(0, len(t.rstrip()), 3)]
        elif s.startswith('TYPE'):
            t = s[20:]; typ += [int(t[i:i + 3]) for i in range(0, len(t.rstrip()), 3)]
        elif s.startswith('EXPONENTS'):
            ex += [float(x.replace('D', 'E')) for x in NUM.findall(s)]
        elif s.startswith('MO'):
            occ.append(float(re.search(r'OCC NO =\s*([-\d.]+)', s).group(1))); C.append([])
        elif s.startswith('END') or s.startswith(' THE'):
            continue
        elif C:
            C[-1] += [float(x.replace('D', 'E')) for x in NUM.findall(s)]
    assert len(cen) == len(typ) == len(ex) == nprim and all(len(c) == nprim for c in C)
    return dict(Z=np.array(Z), R=np.array(R), cen=np.array(cen) - 1, lmn=TYPE2EXP[np.array(typ) - 1],
                alpha=np.array(ex), C=np.array(C), occ=np.array(occ), name=os.path.basename(path))


class GTODensity:
    """rho(r) = sum_i occ_i (sum_p C_ip g_p(r))^2 with unnormalized cartesian primitives (AIM wfn)."""
    def __init__(self, R, cen, lmn, alpha, C, occ, dtype=F64):
        t = lambda a, d=dtype: torch.as_tensor(np.asarray(a), dtype=d, device=DEV)
        self.Rc = t(np.asarray(R)[cen]); self.lmn = t(lmn); self.alpha = t(alpha)
        keep = np.asarray(occ) > 1e-10
        self.CT = t(np.asarray(C)[keep].T); self.occ = t(np.asarray(occ)[keep]); self.dtype = dtype
        self.np = len(alpha)

    def _chunk(self, P, grad):
        d = P[:, None, :] - self.Rc[None]                       # (m,np,3)
        e = torch.exp(-self.alpha * (d * d).sum(-1))            # (m,np)
        pw = d ** self.lmn                                       # 0**0 = 1
        ang = pw.prod(-1)
        phi = (ang * e) @ self.CT                                # (m,nmo)
        rho = (phi * phi * self.occ).sum(1)
        if not grad:
            return rho, None
        dpw = torch.where(self.lmn > 0, self.lmn * d ** torch.clamp(self.lmn - 1, min=0), torch.zeros_like(d))
        g = torch.empty(P.shape[0], 3, dtype=P.dtype, device=DEV)
        for k in range(3):
            o = [j for j in range(3) if j != k]
            gk = e * (dpw[..., k] - 2 * self.alpha * d[..., k] * pw[..., k]) * pw[..., o[0]] * pw[..., o[1]]
            g[:, k] = 2 * ((phi * (gk @ self.CT)) * self.occ).sum(1)
        return rho, g

    @torch.no_grad()
    def __call__(self, P, grad=False):
        P = torch.as_tensor(P, dtype=self.dtype, device=DEV)
        m = max(512, int(1.5e8 / (self.np * 8 * (7 if grad else 3))))
        out = [self._chunk(P[i:i + m], grad) for i in range(0, P.shape[0], m)]
        rho = torch.cat([o[0] for o in out])
        return (rho, torch.cat([o[1] for o in out])) if grad else rho


def wfn_density(w, dtype=F64):
    return GTODensity(w['R'], w['cen'], w['lmn'], w['alpha'], w['C'], w['occ'], dtype)

# ----------------------------------------------------------------------------- promolecule
_ATOM = {}
def _atom(Z):
    if Z not in _ATOM:
        f = h5py.File(os.path.join(GED, 'atomic_wfns', ELEM[Z] + '.h5'), 'r')
        _ATOM[Z] = dict(lmn=TYPE2EXP[np.array(f['func_types']) - 1], alpha=np.array(f['func_exps']),
                        C=np.array(f['prims']).T, occ=np.array(f['occs']).ravel())
    return _ATOM[Z]


class Promolecule:
    """Sum of the atomic densities used by GED-CRN as input (same atomic wfn files as the authors)."""
    def __init__(self, Z, R, dtype=F64):
        self.parts = []
        for z in sorted(set(Z)):
            a = _atom(int(z)); idx = np.where(np.asarray(Z) == z)[0]
            k = len(idx); npa = len(a['alpha'])
            # one GTODensity per element with all equivalent atoms stacked (block structure kept per atom)
            self.parts.append((torch.as_tensor(np.asarray(R)[idx], dtype=dtype, device=DEV),
                               GTODensity(np.zeros((1, 3)), np.zeros(npa, int), a['lmn'], a['alpha'], a['C'], a['occ'], dtype)))
        self.dtype = dtype

    @torch.no_grad()
    def __call__(self, P, grad=False):
        P = torch.as_tensor(P, dtype=self.dtype, device=DEV)
        rho = torch.zeros(P.shape[0], dtype=self.dtype, device=DEV)
        g = torch.zeros(P.shape[0], 3, dtype=self.dtype, device=DEV) if grad else None
        for A, at in self.parts:
            for a in A:
                r = at(P - a, grad)
                if grad: rho += r[0]; g += r[1]
                else: rho += r
        return (rho, g) if grad else rho


def nuclear_potential(Z, R, P):
    P = torch.as_tensor(P, dtype=F64, device=DEV); Rt = torch.as_tensor(R, dtype=F64, device=DEV)
    Zt = torch.as_tensor(Z, dtype=F64, device=DEV)
    out = torch.zeros(P.shape[0], dtype=F64, device=DEV)
    for i in range(0, P.shape[0], 2_000_000):
        out[i:i + 2_000_000] = (Zt / torch.cdist(P[i:i + 2_000_000], Rt)).sum(1)
    return out

# ----------------------------------------------------------------------------- lattice and cubes
class Lattice:
    """Nested cube hierarchy. Level 0 follows gen_box_info(res=2) of the reference code; level l has
    resolution 2**(l+1) points/bohr, cubes of 8^3 points with edge 8/res bohr; children are exactly nested."""
    def __init__(self, R, res0=2, margin=2.0, box=8):
        R = np.asarray(R); lo, hi = R.min(0), R.max(0); ln = hi - lo; c = lo + ln / 2
        b = np.ceil(ln * margin); b = np.where(b > 16, b, 16.0)
        eff = box / res0; b = np.ceil(b / eff) * eff
        self.n0 = (b / eff).astype(int); self.start = c - b / 2; self.res0 = res0; self.size = b

    def res(self, l): return self.res0 * 2 ** l
    def ncubes(self, l): return self.n0 * 2 ** l
    def all_cubes(self, l):
        n = self.ncubes(l); return np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3)

    def points(self, l, cubes):
        """(k,8,8,8,3) coordinates; point (i,j,k) of cube I sits at start + (8*I + i)/res."""
        cubes = np.asarray(cubes); a = np.arange(8)
        loc = np.stack(np.meshgrid(a, a, a, indexing='ij'), -1)                     # (8,8,8,3)
        return self.start + (8 * cubes[:, None, None, None, :] + loc[None]) / self.res(l)

    @staticmethod
    def children(cubes):
        o = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing='ij'), -1).reshape(-1, 3)
        return (2 * np.asarray(cubes)[:, None, :] + o[None]).reshape(-1, 3)

# ----------------------------------------------------------------------------- GED-CRN
_MODELS = {}
def gedcrn(res, kind='mae_sgd'):
    key = (res, kind)
    if key not in _MODELS:
        m = torch.load(os.path.join(GED, 'margrg', 'data', f'CNN_{kind}_{res}.pth'), weights_only=False, map_location=DEV)
        _MODELS[key] = m.eval()
    return _MODELS[key]


class CubeFeatures:
    """Model inputs on cubes: promolecular density and log10 nuclear potential (float64 kept for reuse)."""
    def __init__(self, Z, R, promol=None):
        self.Z, self.R = Z, R; self.pro = promol or Promolecule(Z, R)

    def __call__(self, lat, l, cubes):
        P = torch.as_tensor(lat.points(l, cubes).reshape(-1, 3), dtype=F64, device=DEV)
        pro = self.pro(P); pot = nuclear_potential(self.Z, self.R, P)
        k = len(cubes)
        return pro.view(k, 8, 8, 8), torch.log10(pot).view(k, 8, 8, 8)


@torch.no_grad()
def predict_cubes(model, pro, lpot, batch=4096):
    out = []
    for i in range(0, pro.shape[0], batch):
        x = pro[i:i + batch, None].float(); p = lpot[i:i + batch, None].float()
        out.append(model(x, p)[:, 0].double())
    return torch.cat(out) if out else torch.zeros(0, 8, 8, 8, dtype=F64, device=DEV)


@torch.no_grad()
def predict_cubes_reference_style(model, pro, lpot, bs=128):
    """Authors' inference pattern: each cube repeated bs times, then averaged (for timing comparison)."""
    out = []
    for i in range(pro.shape[0]):
        x = pro[i].float().repeat(bs, 1, 1, 1).view(bs, 1, 8, 8, 8)
        p = lpot[i].float().repeat(bs, 1, 1, 1).view(bs, 1, 8, 8, 8)
        out.append(model(x, p).detach().cpu().numpy().mean(0).mean(0))
    return np.array(out)

# ----------------------------------------------------------------------------- B-spline residual field
def _bspline_w(t):
    t2, t3 = t * t, t * t * t
    w = torch.stack([(1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6], -1)
    dw = torch.stack([-(1 - t) ** 2 / 2, (3 * t2 - 4 * t) / 2, (-3 * t2 + 2 * t + 1) / 2, t2 / 2], -1)
    return w, dw


def _catmull_w(t):
    t2, t3 = t * t, t * t * t
    w = torch.stack([(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2], -1)
    dw = torch.stack([(-3 * t2 + 4 * t - 1) / 2, (9 * t2 - 10 * t) / 2, (-9 * t2 + 8 * t + 1) / 2, (3 * t2 - 2 * t) / 2], -1)
    return w, dw


class LatticeField:
    """Continuous field from samples on a uniform lattice (origin o, spacing h), zero outside.
    kind='bspline' (C2, prefiltered cubic B-spline, O(h^4)), 'catmull' (C1, local cubic), 'linear'."""
    def __init__(self, values, origin, h, kind='bspline', pad=4):
        from scipy.ndimage import spline_filter
        v = np.pad(np.asarray(values, dtype=np.float64), pad)
        if kind == 'bspline':
            v = spline_filter(v, order=3, mode='mirror')
        self.c = torch.as_tensor(v, dtype=F64, device=DEV)
        self.o = torch.as_tensor(np.asarray(origin) - pad * h, dtype=F64, device=DEV); self.h = h; self.kind = kind

    @torch.no_grad()
    def __call__(self, P, grad=False):
        P = torch.as_tensor(P, dtype=F64, device=DEV); n = torch.tensor(self.c.shape, device=DEV)
        val = torch.zeros(P.shape[0], dtype=F64, device=DEV); g = torch.zeros(P.shape[0], 3, dtype=F64, device=DEV)
        for s in range(0, P.shape[0], 400_000):
            u = (P[s:s + 400_000] - self.o) / self.h
            if self.kind == 'linear':
                i0 = torch.floor(u).long(); t = u - i0; offs = (0, 1)
                W = [torch.stack([1 - t[:, k], t[:, k]], -1) for k in range(3)]
                D = [torch.stack([-torch.ones_like(t[:, k]), torch.ones_like(t[:, k])], -1) for k in range(3)]
            else:
                f = torch.floor(u); t = u - f; i0 = f.long() - 1; offs = (0, 1, 2, 3)
                fn = _bspline_w if self.kind == 'bspline' else _catmull_w
                WD = [fn(t[:, k]) for k in range(3)]; W = [a for a, _ in WD]; D = [b for _, b in WD]
            no = len(offs); o = torch.arange(no, device=DEV)
            idx = [i0[:, k, None] + o for k in range(3)]                           # (m,no)
            ok = [(ix >= 0) & (ix < n[k]) for k, ix in enumerate(idx)]
            idc = [ix.clamp(0, n[k] - 1) for k, ix in enumerate(idx)]
            cc = self.c[idc[0][:, :, None, None], idc[1][:, None, :, None], idc[2][:, None, None, :]]
            m = ok[0][:, :, None, None] & ok[1][:, None, :, None] & ok[2][:, None, None, :]
            cc = cc * m
            val[s:s + 400_000] = torch.einsum('mi,mj,mk,mijk->m', W[0], W[1], W[2], cc)
            if grad:
                g[s:s + 400_000, 0] = torch.einsum('mi,mj,mk,mijk->m', D[0], W[1], W[2], cc) / self.h
                g[s:s + 400_000, 1] = torch.einsum('mi,mj,mk,mijk->m', W[0], D[1], W[2], cc) / self.h
                g[s:s + 400_000, 2] = torch.einsum('mi,mj,mk,mijk->m', W[0], W[1], D[2], cc) / self.h
        return (val, g) if grad else val


def cubes_to_array(lat, l, cubes, vals):
    """Scatter cube values (k,8,8,8) into the full level-l lattice array (missing cubes = 0)."""
    n = lat.ncubes(l) * 8; A = np.zeros(tuple(n))
    v = vals.detach().cpu().numpy() if torch.is_tensor(vals) else vals
    for c, x in zip(np.asarray(cubes), v):
        A[8 * c[0]:8 * c[0] + 8, 8 * c[1]:8 * c[1] + 8, 8 * c[2]:8 * c[2] + 8] = x
    return A

# ----------------------------------------------------------------------------- Becke grid
def becke_grid(w, radial_precision=1e-12, ang=(86, 302), hardness=3):
    import numgrid
    Z, R = w['Z'], w['R']; pts, wts = [], []
    for a in range(len(Z)):
        sel = w['cen'] == a; lsum = w['lmn'][sel].sum(1); al = w['alpha'][sel]
        amin = {int(l): float(al[lsum == l].min()) for l in np.unique(lsum)}
        xyz, ww = numgrid.atom_grid(amin, float(al.max()), radial_precision, ang[0], ang[1],
                                        [int(q) for q in Z], a, [tuple(map(float, q)) for q in R], hardness)
        pts.append(np.asarray(xyz, float).reshape(-1, 3)); wts.append(np.array(ww))
    return np.concatenate(pts), np.concatenate(wts)

# ----------------------------------------------------------------------------- functionals and properties
CX = -0.75 * (3 / np.pi) ** (1 / 3)
def e_x_lda(rho): return CX * torch.clamp(rho, min=0) ** (4 / 3)

def e_c_vwn5(rho):
    A, x0, b, c = 0.0310907, -0.10498, 3.72744, 12.9352
    r = torch.clamp(rho, min=1e-30); rs = (3 / (4 * np.pi * r)) ** (1 / 3); x = torch.sqrt(rs)
    X = lambda y: y * y + b * y + c; Q = np.sqrt(4 * c - b * b); X0 = x0 * x0 + b * x0 + c
    at = torch.atan(Q / (2 * x + b))
    eps = A * (torch.log(x * x / X(x)) + 2 * b / Q * at - b * x0 / X0 * (torch.log((x - x0) ** 2 / X(x)) + 2 * (b + 2 * x0) / Q * at))
    return torch.where(rho > 1e-20, rho * eps, torch.zeros_like(rho))

def e_x_pbe(rho, grad):
    kappa, mu = 0.804, 0.2195149727645171
    r = torch.clamp(rho, min=1e-30); kf = (3 * np.pi ** 2 * r) ** (1 / 3)
    s2 = (grad * grad).sum(-1) / (4 * kf * kf * r * r)
    Fx = 1 + kappa - kappa / (1 + mu * s2 / kappa)
    return torch.where(rho > 1e-20, e_x_lda(rho) * Fx, torch.zeros_like(rho))


def properties_on_grid(P, wts, rho, grad, Z, R):
    """Integrals on an arbitrary quadrature (points P, weights wts)."""
    P = torch.as_tensor(P, dtype=F64, device=DEV); w = torch.as_tensor(wts, dtype=F64, device=DEV)
    Rt = torch.as_tensor(R, dtype=F64, device=DEV); Zt = torch.as_tensor(Z, dtype=F64, device=DEV)
    out = dict(N=float((w * rho).sum()))
    vne = 0.0
    for i in range(0, P.shape[0], 1_000_000):
        vne += float(-((w[i:i + 1_000_000] * rho[i:i + 1_000_000])[:, None] * Zt / torch.cdist(P[i:i + 1_000_000], Rt)).sum())
    out['VNE'] = vne
    out['Ex_LDA'] = float((w * e_x_lda(rho)).sum()); out['Ec_VWN5'] = float((w * e_c_vwn5(rho)).sum())
    if grad is not None:
        out['Ex_PBE'] = float((w * e_x_pbe(rho, grad)).sum())
    mu = (Zt[:, None] * Rt).sum(0) - (w * rho)[:, None].mul(P).sum(0)
    out['dipole'] = mu.tolist(); out['mu'] = float(torch.linalg.norm(mu))
    return out


def iso_volume(fn, lo, hi, iso=0.002, h0=0.5, depth=4, sub=2):
    """Volume of {fn > iso}: lattice of h0 cells, cells whose corners straddle iso are bisected
    'depth' times; leaves are resolved with sub^3 midpoint samples."""
    lo = np.asarray(lo, float); n = np.ceil((np.asarray(hi) - lo) / h0).astype(int)
    a = [np.arange(k + 1) for k in n]
    C = torch.as_tensor(lo + h0 * np.stack(np.meshgrid(*a, indexing='ij'), -1).reshape(-1, 3), dtype=F64, device=DEV)
    v = (fn(C) - iso).view(*(n + 1))
    s = torch.sign(v); cs = [s[i:i + n[0], j:j + n[1], k:k + n[2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    smin = torch.stack(cs).amin(0); smax = torch.stack(cs).amax(0)
    vol = float((smin > 0).sum()) * h0 ** 3
    cells = torch.nonzero((smin <= 0) & (smax > 0)).double() * h0 + torch.as_tensor(lo, dtype=F64, device=DEV)
    h = h0
    b8 = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing='ij'), -1).reshape(-1, 3)
    o8 = torch.as_tensor(b8, dtype=F64, device=DEV)
    o27 = torch.as_tensor(np.stack(np.meshgrid(*[[0, 1, 2]] * 3, indexing='ij'), -1).reshape(-1, 3), dtype=F64, device=DEV)
    sel = torch.as_tensor(((b8[:, None, :] + b8[None, :, :]) * [9, 3, 1]).sum(-1), device=DEV)   # (child, corner) -> 27-index
    for _ in range(depth):
        h /= 2
        pts = (cells[:, None, :] + o27[None] * h).reshape(-1, 3)
        sv = torch.cat([fn(pts[i:i + 4_000_000]) for i in range(0, pts.shape[0], 4_000_000)]) - iso
        sv = torch.sign(sv).view(-1, 27)[:, sel]                                   # (nc,8,8)
        inside = (sv.amin(2) > 0); strad = (sv.amin(2) <= 0) & (sv.amax(2) > 0)
        ch = cells[:, None, :] + o8[None] * h
        vol += float(inside.sum()) * h ** 3; cells = ch[strad]
    g = (torch.arange(sub, dtype=F64, device=DEV) + 0.5) * h / sub
    sp = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    frac = 0.0
    for i in range(0, cells.shape[0], 20000):
        q = (cells[i:i + 20000, None, :] + sp[None]).reshape(-1, 3)
        frac += float((fn(q) > iso).sum())
    return vol + frac * (h / sub) ** 3
