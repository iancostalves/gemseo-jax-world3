# World3 optimization examples - MultiStart vs BAU comparison

| Example | Variant | Base algo | Free / total dv | Iters (evals) | Wall (s) | Final objective | Status |
|---|---|---|---|---|---|---|---|
| Calibration | bau | L-BFGS-B | 54 / 55 | 602 | 58.5 | 0.8255 | converged (xtol) |
| Calibration | multistart | L-BFGS-B | 54 / 55 | 11891 | 538.2 | 0.8027 | converged |
| HWI optimum | bau | SLSQP | 30 / 33 | 38 | 34.2 | -2265 | converged (ftol) |
| HWI optimum | multistart | SLSQP | 30 / 33 | 9413 | 189.1 | -2265 | converged |
| EF optimum | bau | SLSQP | 30 / 33 | 9 | 33.0 | 3646 | converged (ftol) |
| EF optimum | multistart | SLSQP | 30 / 33 | 1723 | 68.1 | 3646 | converged |
| EF-HWI Pareto | bau | mNBI / NLOPT_SLSQP | 30 / 33 | 1736 | 166.7 | 3876 | converged |

_Run settings_: MultiStart n_start=15 (single-objective examples only); HWI/EF SLSQP max_iter=500; Pareto mNBI n_sub_optim=16 (+2 anchors = 18 points), single-start NLOPT_SLSQP sub_optim_max_iter=500 (mNBI has no MultiStart sub-optimiser, so the Pareto front has no MultiStart variant). Iters = unique points in the GEMSEO database (mNBI total spans all sub-problems). Wall time includes JIT compilation; each run executed in its own subprocess.
