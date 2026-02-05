"""DICE Temperature sub-sector."""
from __future__ import annotations

from jax.numpy import array
from jax.numpy import divide
from jax.numpy import sum
from jax.numpy import exp
from jax.numpy import multiply
from jax.numpy.linalg import eig
from jax.numpy.linalg import inv

from jax_sd.system_dynamics_model import SystemDynamicsModel


def compute_temperature(box_temperature):
    """Compute total temperature increase from multi-box model.
    
    Parameters
    ----------
    box_temperature : array-like
        Temperatures of individual thermal boxes.
        
    Returns
    -------
    float
        Total temperature increase above pre-industrial (°C).
    """
    temperature = sum(box_temperature, axis=0)
    return temperature


def compute_box_temperature_rate(
    forcing, box_temperature, eq_sensitivity, eq_timescale
):
    """Compute the rate of change of box temperatures.

    This function implements a linear multi-box energy balance model in which
    each box temperature relaxes toward its equilibrium temperature
    ``forcing * eq_sensitivity`` over the characteristic timescale
    ``eq_timescale``.

    Parameters
    ----------
    forcing : array-like
        Effective radiative forcing applied to each temperature box (same
        shape as ``eq_sensitivity`` and ``eq_timescale``).
    box_temperature : array-like
        Current temperatures of the boxes.
    eq_sensitivity : array-like
        Equilibrium temperature response of each box per unit forcing.
    eq_timescale : array-like
        Relaxation timescale of each box toward its equilibrium temperature.

    Returns
    -------
    jax.numpy.ndarray
        The instantaneous rate of change of the temperature of each box,
        in the same shape as ``box_temperature``.
    """
    box_temperature_rate = divide(forcing * eq_sensitivity - box_temperature, eq_timescale)
    return box_temperature_rate


eq_sensitivity_2layer = array([0.33, 0.41])
eq_timescale_2layer = array([239.0, 4.1])

eq_sensitivity_3layer = array([0.18, 3.24, 1.79])
eq_timescale_3layer = array([0.903, 7.92, 355.0])


def energy_balance_diag(heat_capacity, heat_transfer, efficacy):
    a_matrix = array([
        [
            -(heat_transfer[0] + heat_transfer[1]) / heat_capacity[0],
            heat_transfer[1] / heat_capacity[0],
            0,
        ],
        [
            heat_transfer[1] / heat_capacity[1],
            -(heat_transfer[1] + efficacy * heat_transfer[2]) / heat_capacity[1],
            efficacy * heat_transfer[2] / heat_capacity[1],
        ],
        [
            0,
            heat_transfer[2] / heat_capacity[2],
            - heat_transfer[2] / heat_capacity[2],
        ],
    ])

    eig_vals, eig_vecs = eig(a_matrix)
    eq_timescale = divide(-1, eig_vals)
    eq_sensitivity = eq_timescale * (eig_vecs[0, :] * inv(eig_vecs)[:, 0]) / heat_capacity[0]
    return eq_sensitivity, eq_timescale


def impulse_response_params(eq_sensitivity, eq_timescale, forcing_co2_doubling):
    ecs = forcing_co2_doubling * sum(eq_sensitivity)
    tcr = forcing_co2_doubling * sum(multiply(eq_sensitivity, 1 - multiply(
        eq_timescale / 70.0, 1 - exp(divide(-70.0, eq_timescale))
    )))
    return ecs, tcr


states = ["box_temperature"]
constants = {
    "eq_sensitivity": eq_sensitivity_2layer,
    "eq_timescale": eq_timescale_2layer,
}
exogenous = ["forcing"]
tables = {}
delays = {}
outputs = {
    "temperature": compute_temperature,
    "box_temperature_rate": compute_box_temperature_rate,
}
names_to_fullnames = {
    "box_temperature": "temperatures of boxes",
    "eq_sensitivity": "thermal equilibrium sensitivity of boxes",
    "eq_timescale": "thermal equilibrium timescale of boxes",
    "forcing": "effective radiative forcing",
    "temperature": "temperature increase above pre-industrial",
}


class Temperature(SystemDynamicsModel):
    """DICE TempChange as a SystemDynamicsModel."""

    def __init__(self):
        """Initialize TempChange model."""
        super().__init__(
            states=states,
            constants=list(constants.keys()),
            exogenous=exogenous,
            delays=delays,
            outputs=outputs,
            names_to_fullnames=names_to_fullnames,
        )
