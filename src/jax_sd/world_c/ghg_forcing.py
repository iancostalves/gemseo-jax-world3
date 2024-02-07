"""DICE Climate sub-sector."""
from __future__ import annotations


from jax.numpy import divide
from jax.numpy import exp
from jax.numpy import log
from jax.numpy import sqrt
from jax.numpy import sum

from jax_sd.system_dynamics_model import SystemDynamicsModel


# Cumulative emissions -----------------------------------------------------------------
def compute_cum_emissions_rate(emissions):  # noqa: D103
    cum_emissions_rate = emissions
    return cum_emissions_rate


# Accounting emissions to airborne and uptake ------------------------------------------
def compute_airborne(airborne_reservoir):  # noqa: D103
    airborne = sum(airborne_reservoir, axis=0)
    return airborne


def compute_uptake(cum_emissions, airborne):  # noqa: D103
    uptake = cum_emissions - airborne
    return uptake


# Airborne reservoir dynamics ----------------------------------------------------------
def compute_iirf100(  # noqa: D103
    temperature,
    airborne,
    uptake,
    coeff_temp,
    coeff_airborne,
    coeff_uptake,
    iirf_pre_ind,
):
    iirf100 = (
        iirf_pre_ind
        + coeff_temp * temperature
        + coeff_airborne * airborne
        + coeff_uptake * uptake
    )
    return iirf100


def compute_timescale_factor(iirf100, iirf_const0, iirf_const1):  # noqa: D103
    timescale_factor = exp(iirf_const0 + iirf_const1 * iirf100)
    return timescale_factor


def compute_airborne_reservoir_rate(  # noqa: D103
    emissions, airborne_reservoir, timescale_factor, frac_emi_res, decay_timescale
):
    airborne_reservoir_rate = frac_emi_res * emissions - divide(
        airborne_reservoir, timescale_factor * decay_timescale
    )
    return airborne_reservoir_rate


def compute_atm_concentration(airborne, atm_concentration_pre_ind):  # noqa: D103
    atm_concentration = atm_concentration_pre_ind + airborne
    return atm_concentration


# Forcing ------------------------------------------------------------------------------
def compute_ghg_forcing(
    atm_concentration,
    atm_concentration_pre_ind,
    coeff_log,
    coeff_sqrt,
    coeff_lin,
):
    ghg_forcing = (
        coeff_log * log(atm_concentration / atm_concentration_pre_ind) / log(2.0)
        + coeff_lin * (atm_concentration - atm_concentration_pre_ind)
        + coeff_sqrt * (sqrt(atm_concentration) - sqrt(atm_concentration_pre_ind))
    )
    return ghg_forcing


def compute_forcing(  # noqa: D103
    ext_forcing,
    ghg_forcing,
    non_ghg_forcing,
):
    forcing = ext_forcing + ghg_forcing + non_ghg_forcing
    return forcing


# Constants computation
co2_frac_emi_res = [0.2173, 0.224, 0.2824, 0.2763]
co2_decay_timescale = [1000000000.0, 394.4, 36.53, 4.304]

# a_i = array(frac_emi_res)
# t_i = array(decay_timescale)
#
# g1 = sum(
#     multiply(
#         multiply(a_i, t_i), (1 - multiply(1 + divide(100, t_i), exp(divide(-100,
#         t_i))))
#     )
# )
# g0 = exp(-sum(multiply(multiply(a_i, t_i), 1 - exp(divide(-100, t_i)))) / g1)

states = ["cum_emissions", "airborne_reservoir"]
constants = {
    "n_reservoir": 4,
    "coeff_temp": 5.774744,
    "coeff_airborne": 0.0,
    "coeff_uptake": 0.013291,
    "iirf_pre_ind": 33.09034,
    "iirf_const0": -4.74545,
    "iirf_const1": 0.090572,
    "frac_emi_res": co2_frac_emi_res,
    "decay_timescale": co2_decay_timescale,
    "atm_concentration_pre_ind": 588.0,
    "coeff_log": 3.93,
    "coeff_sqrt": 0.000,
    "coeff_lin": 0.0,
}
exogenous = ["emissions", "temperature", "ext_forcing", "non_ghg_forcing"]
tables = {}
delays = {}
outputs = {
    "cum_emissions_rate": compute_cum_emissions_rate,
    "airborne": compute_airborne,
    "uptake": compute_uptake,
    "iirf100": compute_iirf100,
    "timescale_factor": compute_timescale_factor,
    "airborne_reservoir_rate": compute_airborne_reservoir_rate,
    "atm_concentration": compute_atm_concentration,
    "ghg_forcing": compute_ghg_forcing,
    "forcing": compute_forcing,
}
names_to_fullnames = {
    "cum_emissions": "cumulative emissions (Gt GHG)",
    "airborne_reservoir": "GHG content of airborne reservoirs (Gt GHG)",
    "n_reservoir": "number of airborne reservoirs for GHG decay disaggregation",
    "coeff_temp": "iIRF_100 sensitivity to temperature",
    "coeff_airborne": "iIRF_100 sensitivity to airborne content",
    "coeff_uptake": "iIRF_100 sensitivity to cumulative uptake",
    "iirf_pre_ind": "pre-industrial average airborne fraction",
    "iirf_const0": "value of analytic approximation of timescale factor",
    "iirf_const1": "gradient of analytic approximation of timescale factor",
    "frac_emi_res": "fraction of emissions entering reservoirs",
    "decay_timescale": "atmospheric lifetime of GHG in reservoirs",
    "atm_concentration_pre_ind": "pre-industrial content of GHG in atmosphere (Gt GHG)",
    "coeff_log": "forcing coeffincient of logarithmic term with concentration",
    "coeff_sqrt": "forcing coeffincient of square-root term with concentration",
    "coeff_lin": "forcing coeffincient of linear term with concentration",
    "emissions": "GHG emissions",
    "ext_forcing": "external forcing",
    "airborne": "GHG content in the atmosphere (sum of reservoirs)",
    "uptake": "cumulative uptake GHG content",
    "iirf100": "average airborne fraction of GHG over 100 years",
    "timescale_factor": "state-dependant multiplicative factor of GHG lifetime",
    "atm_concentration": "concentration of GHG in atmosphere",
    "temperature": "temperature increase above pre-industrial",
    "ghg_forcing": "forcing from GHG emissions",
    "forcing": "effective radiative forcing",
    "non_ghg_forcing": "non GHG forcings (short-lived)",
}


class GHGForcing(SystemDynamicsModel):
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
