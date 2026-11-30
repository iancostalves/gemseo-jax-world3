<!--
Copyright 2023 IRT Saint Exupéry
Copyright 2023 ISAE-SUPAERO

This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

GEMSEO plugin for World3 Sistem Dynamics with JAX (<https://jax.readthedocs.io/>)

The plugin has JaxDiscipline as the main class. It wrapps a JAX function, with
built-in Automatic Differentiation, some useful functionalities are: filtering
of jacobian computation graph for specific inputs/outputs, jit compiling
function and jacobian call for lowering cost of re-evaluation, performing
pre-run's to trigger and log compilation times.

JaxChain and AutoJaxDiscipline are two complementary classes, both inheriting
JaxDiscipline as they require similar functionalities. JaxChain allows to
assemble a series of JaxDisciplines and execute them all in JAX, this is useful
to avoid meaningless convertions from/to JAX.NumPy/NumPy. AutoJaxDiscipline
allows to wrap (or patially wrap, in case somenon-numeric inputs must be made
static) a JAX function and parse code to auto-fill input names, output names,
and default values.

# Documentation

How to get the docs?

# Bugs/Questions

Please use the gitlab issue tracker at
<https://gitlab.com/gemseo/dev/gemseo-jax/-/issues>
to submit bugs or questions.

# License

The **gemseo-jax** source code is distributed under the GNU LGPL v3.0 license.
A copy of it can be found in the LICENSE.txt file.
The GNU LGPL v3.0 license is an exception to the GNU GPL v3.0 license.
A copy of the GNU GPL v3.0 license can be found in the LICENSES folder.

[//]: # (The **gemseo-jax** examples are distributed under the BSD 0-Clause, a permissive)
[//]: # (license that allows to copy paste the code of examples without preserving the)
[//]: # (copyright mentions.)

[//]: # (The **gemseo-jax** documentation is distributed under the CC BY-SA 4.0 license.)

The **gemseo-jax** product depends on other software which have various licenses.
The list of dependencies with their licenses is given in the CREDITS.md file.

# Contributors

- Ian Costa-Alves
- François Gallard
- Matthias De Lozzo

# Reproducing the ISDC 2026 results

Paper: *Numerical Optimization in System Dynamics Models: Calibration and
Optimal-Policy Search in World3* (Costa-Alves, Gourdain, Gallard).

All scripts are in `examples/jax_sd/` and are run from that folder with
`src/` on `PYTHONPATH` (GEMSEO, `gemseo-jax` and JAX installed):

```
python world3_calibration.py bau          # Fig. 11-15, calibration from the BAU constants
python world3_calibration.py multistart   # 15-start optimized-LHS calibration
python world3_pareto_simulation.py        # Fig. 16-18, mNBI Pareto front
python results_overview.py                # Table 2 (each run in its own process)
```

`results_overview.py` writes `results_overview/comparison.md`.  Iteration
counts and objectives (not wall times) reproduce Table 2 of the paper:

| Task | Variant | Iters | Objective |
|---|---|---|---|
| Calibration (L-BFGS-B, 54 free / 55 variables) | BAU start | 602 | 0.826 |
| Calibration | 15-start | 11891 | 0.803 |
| Max HWI (SLSQP, 30 variables) | BAU start / 15-start | 38 / 9413 | 2265 |
| Min EF (SLSQP) | BAU start / 15-start | 9 / 1723 | 3646 |
| Pareto (mNBI, `n_sub_optim=16`, 192 points on the front, 18 shown) | BAU start | 1736 | - |

Things worth knowing when reading the code against the paper:

* **Table functions are linear** (`jax.numpy.interp`); the cubic-spline path of
  earlier versions returns NaN gradients in the calibration.  The paper's
  statement that smooth splines/saturations are used does not describe the code
  that produced the results.
* **The discount rate does not weight the years.** In `MultiSimulationDiscipline`
  the (n,) discount weights multiply (n, 1) series and broadcast to (n, n), so
  the objectives are `sum(weights) * sum(series)`, i.e. the undiscounted
  problem scaled by about 44.1.  The published numbers rely on this and the
  expression is kept unchanged (see the comment in `world3_multi_opt_simulation.py`).
* The policy runs start from the nominal World3 constants and year-2000 state;
  the calibrated constants are not chained into them.
* mNBI with `n_sub_optim=16` solves 16 sub-problems; the 18 highlighted points
  are selected from the non-dominated points of the database.
