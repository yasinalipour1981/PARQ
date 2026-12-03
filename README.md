# PARQ: promolecule-anchored residual quadrature for machine-learned electron densities

Code and results for the article "Numerical Integration of Machine-Learned Electron Densities by Promolecule-Anchored Residual Quadrature" by J. Ghasemian, Y. Alipour, and D. Ajloo.

## Data from the GED-CRN repository
The networks, atomic densities, and wave function files are not part of this repository. They come from the public GED-CRN / MARGR repository (branch MARGR, commit 5a5d071). Clone it into this folder under the name `gedcrn`:
```
git clone -b MARGR https://github.com/JGong-CatenaryGong/GED-CRN gedcrn
```

## Layout
- `code/core.py` : wfn reader, GPU density and gradient, promolecule, lattice and cubes, batched GED-CRN inference, B-spline field, Becke grids, functionals, isosurface volume.
- `code/run_set.py` : benchmark driver with per-molecule checkpoints. `python run_set.py qm9 --deep 20` (rerun the same command to resume).
- `code/analyze.py` : builds all uniform, MARGR and PARQ results from the checkpoints -> `results/summary_qm9.json` and text tables.
- `code/prod.py` : timed production implementations. `python prod.py qm9` and `python prod.py big`.
- `code/theory.py` : lattice error law, closed form against direct sums -> `results/theory.json`.
- `code/tpe.py`, `code/tpe_render.py` : isosurface displacement and 3D renderings for TPE.
- `code/figs.py`, `code/figs2.py`, `code/figs3.py` : all figures -> `manuscript/figures/`.
- `code/mknumbers.py` : writes `manuscript/numbers.tex`, `table_main.tex` and `table_budget.tex` from the results, so no number in the article is typed by hand.
- `code/t_*.py`, `code/explore.py`, `code/where_err.py` : development tests, including the variants that were tried and rejected.
- `results/` : the results behind every table and figure. `per_molecule_qm9.csv` holds the errors of every molecule, and the JSON files are the outputs of the scripts above. The per-molecule checkpoints and `tpe_slice.npz` are not stored here; `run_set.py` and `tpe.py` write them.

## Rebuild
```
cd code
python theory.py
python run_set.py qm9 --deep 20
python run_ncons.py training ; python run_ncons.py qm9 ; python run_ncons.py asbase --novol --light   # charge constraint (PARQ-N)
python run_rev.py qm9 ; python run_rev.py asbase ; python run_rev.py training   # controls: scaled promolecule, PARQ-N at 4 and 8 pts/bohr, minimum density
python run_smooth.py ; python run_oracle_n.py   # kink-free constraint; PARQ-N with exact samples at 2, 4, 8 pts/bohr (budget rows of PARQ-N)
python volcost.py 10                            # number of density evaluations and time split of the isodensity volume
python analytic.py 3                            # grid-free check: N = Tr(DS), V_NE = Tr(DV) from the Gaussian primitives
python analyze.py qm9
python prod.py qm9 30 ; python prod.py big     # timings; run with an idle GPU, one job at a time
python tpe.py ; python tpe_render.py
python figs.py ; python figs2.py
python figs3.py                                 # four-panel theory figure (run after figs.py)
python mknumbers.py                             # numbers and tables of the article
```
Requirements: Python 3.10, PyTorch 2.11 (CUDA), numpy, scipy, h5py, numgrid 2.2.0, scikit-image, matplotlib, pyvista.
