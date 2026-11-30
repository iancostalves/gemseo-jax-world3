"""Shared helpers for the World3 optimization examples.

Centralizes the two optimization *variants* every example supports:

* ``multistart`` -- GEMSEO ``MultiStart`` (OpenTURNS optimized LHS, ``n_start``
  random starts each refined with the base gradient algorithm; the lowest
  objective is retained), to guard against poor local optima;
* ``bau`` -- a single start of the base algorithm from the World3 BAU
  (nominal) point, the physically motivated initial guess.

``results_overview.py`` runs each example in both variants and compares the
run-times and iteration counts.
"""
from __future__ import annotations

import os

#: Number of MultiStart starting points (shared by all examples).
#: Overridable via ``WORLD3_N_START`` so ``results_overview.py`` can use a
#: smaller value for a tractable run-time/iteration comparison.
N_START = int(os.environ.get("WORLD3_N_START", "15"))
#: Per-start iteration cap for the inner gradient algorithm under MultiStart.
OPT_ALGO_MAX_ITER = 1000


def multistart_execute_kwargs(base_algo: str, base_settings: dict | None = None,
                              n_start: int = N_START,
                              opt_algo_max_iter: int = OPT_ALGO_MAX_ITER) -> dict:
    """Return ``scenario.execute`` kwargs that wrap ``base_algo`` in MultiStart.

    ``base_algo`` is the inner gradient solver (e.g. ``"L-BFGS-B"`` for
    calibration, ``"SLSQP"`` / ``"NLOPT_SLSQP"`` for policy).  ``base_settings``
    are forwarded to each inner solve via ``opt_algo_settings``.  MultiStart
    requires ``max_iter > n_start * opt_algo_max_iter``, so it is set accordingly.
    """
    kwargs = dict(
        algo_name="MultiStart",
        n_start=n_start,
        opt_algo_name=base_algo,
        opt_algo_max_iter=opt_algo_max_iter,
        doe_algo_name="OT_OPT_LHS",
        max_iter=n_start * opt_algo_max_iter + 1,
    )
    if base_settings:
        kwargs["opt_algo_settings"] = dict(base_settings)
    return kwargs


def single_execute_kwargs(base_algo: str, base_settings: dict | None = None,
                          max_iter: int = 1000) -> dict:
    """Return ``scenario.execute`` kwargs for a single start of ``base_algo``."""
    kwargs = dict(algo_name=base_algo, max_iter=max_iter)
    if base_settings:
        kwargs.update(base_settings)
    return kwargs
