"""Euler's method.

1st order explicit Runge--Kutta method with fixed step-size.
"""
from __future__ import annotations

from typing import Callable

from jax import jit
from jax.lax import scan
from jax.numpy import append
from jax.numpy import arange
from jax.numpy import array
from jax.numpy import atleast_1d
from jax.numpy import atleast_2d
from jax.numpy import concatenate
from jax.numpy import empty

from jax_sd.types import ArrayType


class EulerSolver:
    """Euler ODE solver."""

    rhs_function: Callable

    time_vector: ArrayType

    time_initial: float

    time_final: float

    time_step: float

    def __init__(self, rhs_function, time_initial, time_final, time_step):
        self.rhs_function = rhs_function
        self.time_initial = time_initial
        self.time_final = time_final

        # integer division ensures no step is made with dt!=time_step
        n_steps = (time_final - time_initial) // time_step
        self.time_step = (time_final - time_initial) / n_steps

        self.time_vector = append(
            arange(time_initial, time_final, time_step), time_final
        )  # append time_final because arrange does not contain it

    def step(self, state, timed_exogenous):
        state_rate = self.rhs_function(
            timed_exogenous[0],
            state,
            timed_exogenous[1:],
        )
        next_state = state + self.time_step * state_rate
        return next_state, next_state

    def solve_ivp(self, state_initial, exogenous_array):
        state = state_initial
        timed_exogenous_array = concatenate(
            [atleast_2d(self.time_vector).T, exogenous_array], axis=1
        )

        return scan(self.step, state, timed_exogenous_array)
