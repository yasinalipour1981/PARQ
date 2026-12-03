"""3D renderings of the rho = 0.1 au isosurface of TPE for each method, coloured by the signed distance
from the reference isosurface. Saves PNG panels in results/tpe3d/ and the displacement arrays."""
import os, json, numpy as np, torch
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from skimage.measure import marching_cubes
from core import *
from run_set import cube_stats
pv.OFF_SCREEN = True
OUT = os.path.join(WORK, 'results', 'tpe3d'); os.makedirs(OUT, exist_ok=True)
ISO = 0.1; CL = 0.12
w = read_wfn(f'{GED}/training_wfns/tpe_sp.wfn'); Z, R = w['Z'], w['R']
rho = wfn_density(w); rho32 = wfn_density(w, torch.float32); pro32 = Promolecule(Z, R, torch.float32)
lat = Lattice(R); feats = CubeFeatures(Z, R, pro32); c0, c1 = lat.all_cubes(0), lat.all_cubes(1)
pv0, lp0 = feats(lat, 0, c0); y0 = predict_cubes(gedcrn(2), pv0, lp0)
y1 = torch.cat([predict_cubes(gedcrn(4), *feats(lat, 1, c1[i:i + 4096])) for i in range(0, len(c1), 4096)])
A0 = cubes_to_array(lat, 0, c0, y0); A1 = cubes_to_array(lat, 1, c1, y1)
st = cube_stats(y0).cpu().numpy(); refine = (st[:, 0] > 0.01) & (st[:, 1] > 0.01)
M = np.repeat(np.repeat(np.repeat(A0, 2, 0), 2, 1), 2, 2)
for c in c0[refine]:
    s = 16 * c; M[s[0]:s[0] + 16, s[1]:s[1] + 16, s[2]:s[2] + 16] = A1[s[0]:s[0] + 16, s[1]:s[1] + 16, s[2]:s[2] + 16]
d0 = LatticeField(cubes_to_array(lat, 0, c0, y0 - pv0), lat.start, 0.5)
F = {'reference': lambda Q: rho32(Q).double(), 'lattice2': LatticeField(A0, lat.start, 0.5, 'linear'),
     'margr': LatticeField(M, lat.start, 0.25, 'linear'), 'parq': lambda Q: pro32(Q).double() + d0(Q)}
lo = R.min(0) - 4.0; hi = R.max(0) + 4.0; h = 0.1; n = np.ceil((hi - lo) / h).astype(int) + 1
G = np.stack(np.meshgrid(*[lo[k] + h * np.arange(n[k]) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
cmap = LinearSegmentedColormap.from_list('div', ['#1d4e9e', '#7fa6dc', '#dcdcd8', '#e59a8f', '#b3261e'])
# camera: look along the normal of the central C=C plane, slightly tilted
Ci = np.where(Z == 6)[0]; cen = R.mean(0); u, s_, vt = np.linalg.svd(R[Ci] - R[Ci].mean(0)); nrm = vt[2]; up = vt[1]
view = nrm + 0.35 * vt[0] + 0.25 * vt[1]; view /= np.linalg.norm(view)
RAD = {1: 0.45, 6: 0.62}; COL = {1: '#f2f2f0', 6: '#4a4a48'}
def skeleton(pl):
    for a in range(len(Z)):
        pl.add_mesh(pv.Sphere(radius=RAD.get(int(Z[a]), 0.6), center=R[a], theta_resolution=24, phi_resolution=24), color=COL.get(int(Z[a]), '#888888'), smooth_shading=True, specular=0.3)
        for b in range(a):
            d = np.linalg.norm(R[a] - R[b])
            if d < (2.95 if Z[a] == 6 and Z[b] == 6 else 2.3) and not (Z[a] == 1 and Z[b] == 1):
                pl.add_mesh(pv.Line(R[a], R[b]).tube(radius=0.2, n_sides=18), color='#6f6f6c', smooth_shading=True)
stats = {}
for name, f in F.items():
    V = torch.cat([f(torch.as_tensor(G[i:i + 1_000_000], dtype=F64, device=DEV)) for i in range(0, len(G), 1_000_000)]).cpu().numpy().reshape(n)
    verts, faces, _, _ = marching_cubes(V, level=ISO, spacing=(h, h, h)); verts = verts + lo
    mesh = pv.PolyData(verts, np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64).ravel())
    pl = pv.Plotter(off_screen=True, window_size=(1500, 1350)); pl.set_background('white'); pl.enable_anti_aliasing('ssaa')
    if name == 'reference':
        pl.add_mesh(mesh, color='#9db7dc', opacity=0.38, smooth_shading=True, specular=0.4, specular_power=20); skeleton(pl)
    else:
        vt_ = torch.as_tensor(verts, dtype=F64, device=DEV); r, g = rho(vt_, grad=True); d = ((r - ISO) / g.norm(dim=1)).cpu().numpy()
        mesh['d'] = -d            # positive = surface lies outside the reference surface
        stats[name] = dict(rms=float(np.sqrt((d ** 2).mean())), max=float(np.abs(d).max()), nverts=len(verts))
        pl.add_mesh(mesh, scalars='d', cmap=cmap, clim=(-CL, CL), smooth_shading=True, specular=0.25, specular_power=15, show_scalar_bar=False)
    pl.camera.focal_point = cen; pl.camera.position = cen + 60 * view; pl.camera.up = up; pl.camera.parallel_projection = True; pl.reset_camera(); pl.camera.zoom(1.32)
    pl.screenshot(os.path.join(OUT, name + '.png')); pl.close(); print(name, stats.get(name, ''), flush=True)
json.dump(dict(stats=stats, clim=CL), open(os.path.join(OUT, 'stats.json'), 'w'))
