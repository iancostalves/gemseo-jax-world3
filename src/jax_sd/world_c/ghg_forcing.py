"""DICE Climate sub-sector."""
from __future__ import annotations


from jax.numpy import array
from jax.numpy import divide
from jax.numpy import multiply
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
def compute_airborne(reservoir):  # noqa: D103
    airborne = sum(reservoir, axis=0)
    return airborne


def compute_uptake(cum_emissions, airborne):  # noqa: D103
    uptake = cum_emissions - airborne
    return uptake


# Airborne reservoir dynamics ----------------------------------------------------------
def compute_iirf100(temperature, airborne, uptake, rt, ra, ru, r0):
    iirf100 = r0 + rt * temperature + ra * airborne + ru * uptake
    return iirf100


def compute_alpha(iirf100, g0, g1):  # noqa: D103
    alpha = g0 * exp(iirf100 / g1)
    return alpha


def compute_reservoir_rate(
    emissions, reservoir, alpha, a, tau
):
    """Compute rate of change for atmospheric CO2 reservoir.
    
    Parameters
    ----------
    emissions : float
        Current CO2 emissions.
    reservoir : float
        Current CO2 content in reservoir.
    alpha : float
        State-dependent multiplicative factor of GHG lifetime.
    a : float
        Fraction of emissions allocated to this reservoir.
    tau : float
        Time constant for reservoir decay.
        
    Returns
    -------
    float
        Rate of change of reservoir content.
    """
    reservoir_rate = emissions * a - divide(reservoir, alpha * tau)
    return reservoir_rate


def compute_conc(airborne, conc_pre_ind, emis_to_conc):
    """Compute atmospheric GHG concentration from airborne content.
    
    Parameters
    ----------
    airborne : float
        Total GHG content in atmosphere (sum of reservoirs).
    conc_pre_ind : float
        Pre-industrial GHG concentration.
    emis_to_conc : float
        Scaling factor from emissions to concentration.
        
    Returns
    -------
    float
        Current atmospheric GHG concentration.
    """
    conc = conc_pre_ind + emis_to_conc * airborne
    return conc


# Forcing ------------------------------------------------------------------------------
def compute_ghg_forcing(conc, conc_pre_ind, f1, f2, f3):
    """Compute radiative forcing from GHG concentration.
    
    Parameters
    ----------
    conc : float
        Current GHG atmospheric concentration.
    conc_pre_ind : float
        Pre-industrial GHG concentration.
    f1 : float
        Forcing coefficient for logarithmic term.
    f2 : float
        Forcing coefficient for linear term.
    f3 : float
        Forcing coefficient for square-root term.
        
    Returns
    -------
    float
        Radiative forcing from GHG (W/m²).
    """
    ghg_forcing = (
        f1 * log(conc / conc_pre_ind)
        + f2 * (conc - conc_pre_ind)
        + f3 * (sqrt(conc) - sqrt(conc_pre_ind))
    )
    return ghg_forcing


def compute_forcing(
    ext_forcing,
    ghg_forcing,
    non_ghg_forcing,
):
    """Compute total effective radiative forcing.
    
    Parameters
    ----------
    ext_forcing : float
        External forcing.
    ghg_forcing : float
        Forcing from GHG emissions.
    non_ghg_forcing : float
        Forcing from non-GHG sources (short-lived).
        
    Returns
    -------
    float
        Total effective radiative forcing (W/m²).
    """
    forcing = ext_forcing + ghg_forcing + non_ghg_forcing
    return forcing


# Constants computation
a_co2 = array([0.2173, 0.224, 0.2824, 0.2763])
tau_co2 = array([1000000000.0, 394.4, 36.54, 4.304])
r0_co2 = 33.9
ru_co2 = 0.0188
rt_co2 = 2.67
ra_co2 = 0.0
pi_conc_co2 = 278.0
emis2conc_co2 = 0.46888759388759393
f1_co2 = 4.57
f2_co2 = 0.0
f3_co2 = 0.086


# Some constants must be computed from a set of constants
def alpha_linearization_coeffs(a, tau):
    g1 = sum(
        multiply(
            multiply(a, tau),
            (1 - multiply(
                1 + divide(100, tau), exp(divide(-100, tau))
            ))
        )
    )
    g0 = exp(
        -sum(
            multiply(
                multiply(a, tau),
                1 - exp(divide(-100, tau)),
            )
        ) / g1
    )
    return g0, g1


g0_co2, g1_co2 = alpha_linearization_coeffs(a=a_co2, tau=tau_co2)

states = ["cum_emissions", "reservoir"]
constants = {
    "a": a_co2,
    "tau": tau_co2,
    "rt": rt_co2,
    "ra": ra_co2,
    "ru": ru_co2,
    "r0": r0_co2,
    "g0": g0_co2,
    "g1": g1_co2,
    "conc_pre_ind": pi_conc_co2,
    "f1": f1_co2,
    "f2": f2_co2,
    "f3": f3_co2,
    "emis_to_conc": emis2conc_co2,
}
exogenous = ["emissions", "temperature", "ext_forcing", "non_ghg_forcing"]
tables = {}
delays = {}
outputs = {
    "cum_emissions_rate": compute_cum_emissions_rate,
    "airborne": compute_airborne,
    "uptake": compute_uptake,
    "iirf100": compute_iirf100,
    "alpha": compute_alpha,
    "reservoir_rate": compute_reservoir_rate,
    "conc": compute_conc,
    "ghg_forcing": compute_ghg_forcing,
    "forcing": compute_forcing,
}
names_to_fullnames = {
    "cum_emissions": "cumulative emissions (Gt GHG)",
    "reservoir": "GHG content of airborne reservoirs (Gt GHG)",
    "a": "fraction of GHG emissions entering each reservoir",
    "tau": "atmospheric lifetime of GHG per reservoir",
    "rt": "iIRF_100 sensitivity to temperature",
    "ra": "iIRF_100 sensitivity to airborne content",
    "ru": "iIRF_100 sensitivity to cumulative uptake",
    "r0": "pre-industrial iIRF_100",
    "g0": "value of analytic approximation of timescale factor",
    "g1": "gradient of analytic approximation of timescale factor",
    "conc_pre_ind": "pre-industrial GHG atmospheric concentration",
    "f1": "forcing coefficient of logarithmic term with concentration",
    "f2": "forcing coefficient of linear term with concentration",
    "f3": "forcing coefficient of square-root term with concentration",
    "emis_to_conc": "GHG quantity to concentration sacling factor",
    "emissions": "GHG emissions",
    "ext_forcing": "external forcing",
    "non_ghg_forcing": "non GHG forcings (short-lived)",
    "airborne": "GHG content in the atmosphere (sum of reservoirs)",
    "uptake": "cumulative uptake GHG content",
    "iirf100": "average airborne fraction of GHG over 100 years",
    "alpha": "state-dependant multiplicative factor of GHG lifetime",
    "conc": "concentration of GHG in atmosphere",
    "temperature": "temperature increase above pre-industrial",
    "ghg_forcing": "forcing from GHG emissions",
    "forcing": "effective radiative forcing",
}


class GHGForcing(SystemDynamicsModel):
    """DICE GHG forcing and carbon cycle as a SystemDynamicsModel."""

    def __init__(self):
        """Initialize GHGForcing model."""
        super().__init__(
            states=states,
            constants=list(constants.keys()),
            exogenous=exogenous,
            delays=delays,
            outputs=outputs,
            names_to_fullnames=names_to_fullnames,
        )
