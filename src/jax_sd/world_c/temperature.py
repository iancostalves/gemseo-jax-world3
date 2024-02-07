"""DICE Temperature sub-sector."""
from __future__ import annotations

from jax.numpy import sum

from jax_sd.system_dynamics_model import SystemDynamicsModel


def compute_temperature(box_temperature):  # noqa: D103
    temperature = sum(box_temperature, axis=0)
    return temperature


def compute_box_temperature_rate(  # noqa: D103
    forcing, box_temperature, coeff_forcing, coeff_temp_timescale
):
    box_temperature_rate = (
        coeff_forcing * forcing - box_temperature
    ) / coeff_temp_timescale
    return box_temperature_rate


states = ["box_temperature"]
constants = {
    "n_box": 2,
    "coeff_forcing": [0.3240, 0.4400],
    "coeff_temp_timescale": [236.0000, 4.0700],
}
exogenous = ["forcing"]
tables = {}
delays = {}
outputs = {
    "temperature": compute_temperature,
    "box_temperature_rate": compute_box_temperature_rate,
}
names_to_fullnames = {
    "n_box": "number of boxes for earth energy balance disaggregation",
    "box_temperature": "temperatures of boxes",
    "coeff_forcing": "box temperature rate coefficient with forcing",
    "coeff_temp_timescale": "box temperature rate timescale coefficient",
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
