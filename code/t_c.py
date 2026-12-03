import glob, re, numpy as np
from core import GED
def ratio(path):
    L = open(path).read().splitlines(); nat = int(L[1].split()[6])
    Z = sum(int(round(float(s.split('CHARGE =')[1]))) for s in L[2:2+nat])
    occ = sum(float(re.search('OCC NO =\s*([-0-9.]+)', s).group(1)) for s in L if s.startswith('MO'))
    return occ / Z, Z
for name, pat in (('training (19)', 'training/*.wfn'), ('qm9 test', 'qm9/*.wfn'), ('asbase', 'asbase/*.wfn')):
    r = np.array([ratio(f)[0] for f in sorted(glob.glob(f'{GED}/training_wfns/{pat}'))])
    print(f'{name:14s} n={len(r):3d}  N_ref/N_elec mean {r.mean():.5f} sd {r.std():.5f} min {r.min():.5f} max {r.max():.5f}')
