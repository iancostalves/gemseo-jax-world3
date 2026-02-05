"""DICE Emissions sub-sector."""
from __future__ import annotations

from jax_sd.system_dynamics_model import SystemDynamicsModel


def compute_industry_emissions(io, emission_intensity):
    """Compute industrial CO2 emissions.
    
    Parameters
    ----------
    io : float
        Industrial output.
    emission_intensity : float
        Emissions per unit of output.
        
    Returns
    -------
    float
        Industrial CO2 emissions.
    """
    industry_emissions = io * emission_intensity
    return industry_emissions


def compute_land_emissions(time, land_emissions_2015, land_emissions_decline_rate):
    """Compute land-use CO2 emissions with exponential decline.
    
    Parameters
    ----------
    time : float
        Current simulation time (year).
    land_emissions_2015 : float
        Land emissions in year 2015.
    land_emissions_decline_rate : float
        Annual decline rate of land emissions.
        
    Returns
    -------
    float
        Land-use CO2 emissions.
    """
    land_emissions = land_emissions_2015 * (1 - land_emissions_decline_rate) ** (
        time - 2015.0
    )
    return land_emissions


def compute_base_emissions(
    industry_emissions, land_emissions  # , base_non_co2_emissions
):
    """Compute baseline CO2-equivalent emissions before abatement.
    
    Parameters
    ----------
    industry_emissions : float
        Industrial CO2 emissions.
    land_emissions : float
        Land-use CO2-equivalent emissions.
        
    Returns
    -------
    float
        Baseline CO2-equivalent emissions as the sum of industry and land emissions.
    """
    base_emissions = industry_emissions + land_emissions  # + base_non_co2_emissions
    return base_emissions


def compute_abated_emissions(base_emissions, emission_control):
    """Compute the abated portion of baseline emissions.
    
    Parameters
    ----------
    base_emissions : float
        Baseline CO2-equivalent emissions before abatement.
    emission_control : float
        Emission control rate (fraction of baseline emissions that is abated).
        
    Returns
    -------
    float
        Abated CO2-equivalent emissions.
    """
    abated_emissions = base_emissions * emission_control
    return abated_emissions


def compute_emissions(base_emissions, abated_emissions):
    """Compute remaining emissions after abatement.
    
    Parameters
    ----------
    base_emissions : float
        Baseline CO2-equivalent emissions before abatement.
    abated_emissions : float
        Abated CO2-equivalent emissions.
        
    Returns
    -------
    float
        Net CO2-equivalent emissions after subtracting abated emissions.
    """
    emissions = base_emissions - abated_emissions
    return emissions


states = []
constants = {
    "land_emissions_decline_rate": 0.1,
    "land_emissions_2015": 5.9,
    # "non_co2_to_co2_share": 0.12,
}
exogenous = [
    "io",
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
    "io": "industrial output",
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
    """DICE Emissions as a SystemDynamicsModel."""

    def __init__(self):
        """Initialize Emissions model."""
        super().__init__(
            states=states,
            constants=list(constants.keys()),
            exogenous=exogenous,
            delays=delays,
            outputs=outputs,
            names_to_fullnames=names_to_fullnames,
        )
