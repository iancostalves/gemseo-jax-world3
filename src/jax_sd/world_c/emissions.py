"""DICE Emissions sub-sector."""
from __future__ import annotations

from jax_sd.system_dynamics_model import SystemDynamicsModel


def compute_industry_emissions(net_output, emission_intensity):
    industry_emissions = net_output * emission_intensity
    return industry_emissions


def compute_land_emissions(time, land_emissions_2015, land_emissions_decline_rate):
    land_emissions = land_emissions_2015 * (1 - land_emissions_decline_rate) ** (
        time - 2015.0
    )
    return land_emissions


def compute_base_emissions(  # noqa: D103
    industry_emissions, land_emissions  # , base_non_co2_emissions
):
    base_emissions = industry_emissions + land_emissions  # + base_non_co2_emissions
    return base_emissions


def compute_abated_emissions(base_emissions, emission_control):  # noqa: D103
    abated_emissions = base_emissions * emission_control
    return abated_emissions


def compute_emissions(base_emissions, abated_emissions):  # noqa: D103
    emissions = base_emissions - abated_emissions
    return emissions


states = []
constants = {
    "land_emissions_decline_rate": 0.1,
    "land_emissions_2015": 5.9,
    # "non_co2_to_co2_share": 0.12,
}
exogenous = [
    "net_output",
    "emission_control",
    "emission_intensity",
]
tables = {}
delays = {}
outputs = {
    "industry_emissions": compute_industry_emissions,
    "land_emissions": compute_land_emissions,
    # "base_non_co2_emissions": compute_base_non_co2_emissions,
    "base_emissions": compute_base_emissions,
    "abated_emissions": compute_abated_emissions,
    "emissions": compute_emissions,
}
names_to_fullnames = {
    "land_emissions_decline_rate": "decline rate of land co2 emissions",
    "land_emissions_2015": "land emissions in 2015",
    "non_co2_to_co2_share": "scaling of co2 emissions to account non-co2",
    "net_output": "net economic output after damage and abatement",
    "industry_emissions": "industrial co2 emissions",
    "emission_control": "emissions control rate",
    "emission_intensity": "carbon intensity of the economy",
    "land_emissions": "land-use co2-equivalent emissions",
    # "base_non_co2_emissions": "baseline abatable non-co2 emissions",
    "base_emissions": "baseline co2-equivalent emissions",
    "abated_emissions": "abated co2-equivalent emissions",
    "emissions": "co2-equivalent emissions",
}


class Emissions(SystemDynamicsModel):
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
