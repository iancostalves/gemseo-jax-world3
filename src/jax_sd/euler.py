"""Euler's method.

1st order explicit Runge--Kutta method with fixed step-size.
"""
from __future__ import annotations

from typing import Callable

from jax.numpy import append
from jax.numpy import arange
from jax.numpy import array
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
        # division entiere et recalc good time-step
        self.rhs_function = rhs_function
        self.time_initial = time_initial
        self.time_final = time_final

        # integer division ensures no step is made with dt!=time_step
        n_steps = (time_final - time_initial) // time_step
        self.time_step = (time_final - time_initial) / n_steps

        self.time_vector = append(
            arange(time_initial, time_final, time_step), time_final
        )  # append time_final because arrange does not contain it

    def step(self, time, state, exogenous):
        state_rate = self.rhs_function(time, state, exogenous)
        next_state = state + self.time_step * state_rate
        return next_state

    def solve_ivp(self, state_initial, exogenous):
        state = state_initial
        states = empty((len(self.time_vector), len(state_initial)))
        for i, time in enumerate(self.time_vector):
            states = states.at[i].set(state)
            new_state = self.step(time, state, exogenous[i])
            state = new_state

        return array(states)
