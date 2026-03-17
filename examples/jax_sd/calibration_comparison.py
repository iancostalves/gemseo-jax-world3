# Copyright 2023 IRT Saint Exupéry
# Copyright 2023 ISAE-SUPAERO
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License version 3 as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
# Contributors:
#    INITIAL AUTHORS - initial API and implementation and/or
#                      initial documentation
#        :author:   Ian Costa-Alves
#                   Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Compare World3 BAU simulation outputs to calibration data.

One figure per sector is generated, comparing model outputs to historical data:
- Population sector
- Agriculture sector
- Pollution sector
- Resource sector
- Capital sector

Units and conversion factors are explicitly documented in each loading function
and in the plot axis labels.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.pyplot import close
from matplotlib.pyplot import savefig
from matplotlib.pyplot import subplots

from jax_sd.world3.world3 import World3
from jax_sd.world3.world3 import constants
from jax_sd.world3.world3 import initial_state
from jax_sd.world3.world3 import tables

# Root directory of calibration data (relative to this script's location)
_REPO_ROOT = Path(__file__).parents[2]
CALIB_DIR = _REPO_ROOT / "calibration_data"

# ============================================================
# SIMULATION
# ============================================================


def run_bau_simulation(
    time_initial: float = 1900.0,
    time_final: float = 2100.0,
    time_step: float = 1.0,
) -> dict:
    """Run a World3 Business-As-Usual (BAU) simulation.

    The pre-computed delay initial conditions stored in ``initial_state`` are
    used directly, so the first-step MDA is not required.

    Args:
        time_initial: Start year of the simulation (default: 1900).
        time_final: End year of the simulation (default: 2100).
        time_step: Integration time step in years (default: 1).

    Returns:
        Dictionary of simulation results, keyed by variable name.  Each value
        is a 1-D array over the time vector (length = time_final - time_initial
        + 1 for the default step).
    """
    model = World3()

    # Set table functions and constants as static inputs so they are not
    # differentiated through and benefit from JIT compilation.
    static_inputs = {}
    static_inputs.update({name: value for name, value in constants.items()})
    static_inputs.update({f"{name}_table": obj for name, obj in tables.items()})

    model.make_output_chain(static_inputs=static_inputs, plot_coupling_graph=False)

    # Run the BAU simulation using pre-computed initial conditions.
    return model.run_simulation(time_initial, time_final, time_step, initial_state)


# ============================================================
# CALIBRATION DATA LOADING
# ============================================================


def load_population_calibration() -> pd.DataFrame:
    """Load world population calibration data.

    Source:
        ``calibration_data/Population/POP_WORLD_1960_2020.csv``

    Variables and units (identical to World3 model output units):

    +------------------+------------------------------+-----------------+
    | CSV column       | Description                  | Unit            |
    +==================+==============================+=================+
    | p1               | Population ages 0-14         | persons         |
    | p2               | Population ages 15-44        | persons         |
    | p3               | Population ages 45-64        | persons         |
    | p4               | Population ages 65+          | persons         |
    | d1               | Deaths ages 0-14             | persons/year    |
    | d2               | Deaths ages 15-44            | persons/year    |
    | d3               | Deaths ages 45-64            | persons/year    |
    | d4               | Deaths ages 65+              | persons/year    |
    | life_expectancy  | Life expectancy at birth     | years           |
    | crude_death_rate | Crude death rate             | per 1000/year   |
    | crude_birth_rate | Crude birth rate             | per 1000/year   |
    | total_fertility  | Total fertility rate         | children/woman  |
    | nb_births        | Number of births             | persons/year    |
    +------------------+------------------------------+-----------------+

    No unit conversion is required; the CSV values are directly comparable to
    the corresponding World3 model outputs (``le``, ``cdr``, ``cbr``, ``tf``,
    ``b``, ``p1``–``p4``).

    Returns:
        DataFrame indexed by year (1960–2020).
    """
    path = CALIB_DIR / "Population" / "POP_WORLD_1960_2020.csv"
    df = pd.read_csv(path, index_col=0)
    # Rename to match the World3 model output name for direct comparison.
    df = df.rename(columns={"total_fertility_rate": "tf"})
    df.index = df["year"].astype(int)
    df.index.name = "year"
    return df


def load_agriculture_calibration() -> dict[str, pd.Series]:
    """Load and aggregate world agriculture calibration data.

    Sources and unit conversions:

    +---------------+----------------------------------------------+------------------+---------------------+
    | CSV file      | Variable (model name)                        | Raw unit         | Converted unit      |
    +===============+==============================================+==================+=====================+
    | ali.csv       | ``al`` (arable land)                         | 1000 ha/zone     | ha (× 1 000)        |
    | palt.csv      | ``pal`` (potentially arable land)            | ha/area [#1]_    | ha (no conversion)  |
    | uili.csv      | ``uil`` (urban-industrial land)              | 1000 ha/zone     | ha (× 1 000)        |
    | lfh_61_21.csv | ``lfc`` (land fraction cultivated, proxy)    | fraction/area    | fraction (mean)     |
    +---------------+----------------------------------------------+------------------+---------------------+

    .. [#1] The ``palt.csv`` file labels its unit as "1000 ha" but the values
       are in ha (verified by cross-checking with known country areas).  The
       World3 ``pal`` (undeveloped potentially arable land, initially 2.3 Gha)
       is a sub-set of the broader FAO potentially cultivable land (~4.4 Gha
       in the calibration file), so the two series are not directly
       comparable in magnitude but show compatible trends.

    The ``lfh_61_21.csv`` series represents the fraction of arable land
    actually harvested (land fraction harvested), which is a proxy for the
    World3 ``lfc = al / palt`` (land fraction cultivated).  The two
    quantities have different denominators and should be compared for
    trend direction rather than absolute values.

    Returns:
        Dictionary with keys ``'al'``, ``'pal'``, ``'uil'``, ``'lfc'``,
        each holding a pandas Series indexed by year.
    """
    # ----- Arable land: ali.csv -----
    # Raw unit: 1000 ha per zone/country, summed to world total.
    # Conversion: multiply by 1 000 to obtain hectares (ha).
    ALI_TO_HA = 1_000.0  # 1000 ha → ha
    ali_df = pd.read_csv(CALIB_DIR / "Agriculture" / "ali.csv")
    al_world = ali_df.groupby("Année")["Valeur"].sum() * ALI_TO_HA
    al_world.index.name = "year"

    # ----- Potentially arable land: palt.csv -----
    # Raw unit: ha per area (unit label "1000 ha" is incorrect — values are in ha).
    # No conversion applied.  See docstring note [#1] for context.
    PALT_TO_HA = 1.0  # values are in ha (despite "1000 ha" unit label)
    palt_df = pd.read_csv(CALIB_DIR / "Agriculture" / "palt.csv")
    pal_world = palt_df.groupby("Year")["Potentially_arable_lands"].sum() * PALT_TO_HA
    pal_world.index.name = "year"

    # ----- Urban-industrial land: uili.csv -----
    # Raw unit: 1000 ha per zone/country, summed to world total.
    # Conversion: multiply by 1 000 to obtain hectares (ha).
    UILI_TO_HA = 1_000.0  # 1000 ha → ha
    uili_df = pd.read_csv(CALIB_DIR / "Agriculture" / "uili.csv")
    uil_world = uili_df.groupby("Année")["Valeur"].sum() * UILI_TO_HA
    uil_world.index.name = "year"

    # ----- Land fraction harvested (proxy for lfc): lfh_61_21.csv -----
    # Raw unit: dimensionless fraction (0–1) per area/country.
    # World-average computed as unweighted mean across all areas.
    # No unit conversion required.
    lfh_df = pd.read_csv(CALIB_DIR / "Agriculture" / "lfh_61_21.csv")
    lfc_world = lfh_df.groupby("Year")["Land_fraction_harvested"].mean()
    lfc_world.index.name = "year"

    return {
        "al": al_world,
        "pal": pal_world,
        "uil": uil_world,
        "lfc": lfc_world,
    }


def load_pollution_calibration() -> pd.DataFrame:
    """Load pollution calibration data.

    Source:
        ``calibration_data/Pollution/Résultats/CO2_1970_2020.csv``

    Variables and raw units in the CSV:

    +---------+---------------------------------------------------------+---------------------------+
    | Column  | Description                                             | Raw unit                  |
    +=========+=========================================================+===========================+
    | ppgao   | Persistent pollution generated by agricultural output   | physical units/year [#2]_ |
    | ppgio   | Persistent pollution generated by industrial output     | physical units/year [#2]_ |
    | ppasr   | Persistent pollution assimilation rate                  | physical units/year [#2]_ |
    | ppol    | Persistent pollution stock                              | physical units [#2]_      |
    +---------+---------------------------------------------------------+---------------------------+

    .. [#2] The calibration rates (ppgio, ppgao, ppasr) are derived from real-world
       CO₂ and chemical emission inventories.  Their absolute magnitudes differ from
       the World3 internal "pollution units" by a large factor (the calibration
       ppgio at 1970 ≈ 1.58 × 10¹⁰, vs. World3 ppgio ≈ 1.3 × 10⁷ at 1970).
       The calibration ``ppol`` stock at 1970 (≈ 2.35 × 10⁸) also differs from
       ``ppol70 = 1.36 × 10⁸`` because both derive from independent calibration
       procedures.

    Unit-matching approach:

    - For the pollution **stock** (``ppol``): the World3 model normalizes ``ppol``
      to obtain the dimensionless index ``ppolx = ppol / ppol70``.  To match this
      convention the calibration ``ppol`` is divided by ``ppol70 = 1.36 × 10⁸``
      (the model's 1970 reference), yielding ``ppol_calib / ppol70``.  The model
      and calibration values differ at 1970 (1.0 vs ≈ 1.73) reflecting the
      independent calibration starting points.
    - For the pollution **rates** (``ppgio``, ``ppgao``, ``ppasr``): both model
      and calibration values are divided by their own 1970 values, giving a
      dimensionless relative-change index (1970 = 1) that allows trend comparison
      despite the unit difference.

    Returns:
        DataFrame indexed by year (1970–2020).
    """
    path = CALIB_DIR / "Pollution" / "Résultats" / "CO2_1970_2020.csv"
    df = pd.read_csv(path)
    df = df.set_index("year")
    df.index = df.index.astype(int)
    return df


def load_resource_calibration() -> dict[str, pd.Series]:
    """Load nonrenewable resource calibration data and convert to energy units.

    Sources:

    +-----------------------------+-----------------------------------------------------------+------------------+
    | CSV file                    | Description                                               | Raw unit         |
    +=============================+===========================================================+==================+
    | Coal/coal per capita.csv    | World coal consumption per capita (Entity == "World")     | t / person       |
    | Oil/Oil per capita.csv      | World oil consumption per capita (Entity == "World")      | t / person       |
    | Oil/Oil proved reserves.csv | World oil proved reserves (Entity == "World")             | tonnes           |
    | Population/POP_WORLD…csv    | World population (p1+p2+p3+p4), for energy total          | persons          |
    +-----------------------------+-----------------------------------------------------------+------------------+

    Unit conversions applied:

    **Per-capita → total consumption (tonnes/year)**::

        total_coal (t/year) = coal_per_capita (t/person) × world_population (persons)
        total_oil  (t/year) = oil_per_capita  (t/person) × world_population (persons)

    **Tonnes → final energy (EJ/year)** using IEA standard energy densities::

        COAL_GJ_PER_T = 29.3  # GJ per tonne of coal (IEA average)
        OIL_GJ_PER_T  = 41.868  # GJ per tonne of oil (IEA tonne oil equivalent)

        coal_energy (EJ/year) = total_coal (t/year) × 29.3 (GJ/t) / 1e9 (GJ/EJ)
        oil_energy  (EJ/year) = total_oil  (t/year) × 41.868 (GJ/t) / 1e9 (GJ/EJ)

    **Oil proved reserves fraction** (proxy for ``nrfr``):
        Normalized to the 1980 level (first year in the dataset).  Note that proved
        reserves **increase** over the historical period (exploration outpaced
        consumption), so this series grows above 1.0 and does **not** decrease
        monotonically like the model's ``nrfr``.  It is shown as an illustrative
        proxy of observed reserves trends.

    Returns:
        Dictionary with keys:
        - ``'coal_energy_EJ'``: world coal final energy consumption (EJ/year)
        - ``'oil_energy_EJ'``: world oil final energy consumption (EJ/year)
        - ``'oil_reserves_fraction'``: oil proved reserves fraction (1980 = 1)
    """
    # ----- World population (for total energy calculation) -----
    pop_df = pd.read_csv(
        CALIB_DIR / "Population" / "POP_WORLD_1960_2020.csv", index_col=0
    )
    pop_df.index = pop_df["year"].astype(int)
    pop_world = pop_df["p1"] + pop_df["p2"] + pop_df["p3"] + pop_df["p4"]

    # ----- Coal: per capita (t/person) → total energy (EJ/year) -----
    # Standard coal energy density (IEA average): 29.3 GJ per tonne.
    # 1 EJ = 1×10⁹ GJ.
    COAL_GJ_PER_T = 29.3  # GJ/tonne
    coal_pc_df = pd.read_csv(
        CALIB_DIR / "Ressource" / "Coal" / "coal per capita.csv"
    )
    coal_pc = coal_pc_df[coal_pc_df["Entity"] == "World"].set_index("Year")[
        "Coal per capita (t)"
    ]
    coal_pc.index = coal_pc.index.astype(int)
    coal_pc.index.name = "year"
    common_coal = pop_world.index.intersection(coal_pc.index)
    coal_energy_EJ = (
        coal_pc.reindex(common_coal)
        * pop_world.reindex(common_coal)
        * COAL_GJ_PER_T
        / 1e9
    )
    coal_energy_EJ.index.name = "year"

    # ----- Oil: per capita (t/person) → total energy (EJ/year) -----
    # Standard oil energy density (IEA tonne oil equivalent): 41.868 GJ/tonne.
    OIL_GJ_PER_T = 41.868  # GJ/tonne
    oil_pc_df = pd.read_csv(
        CALIB_DIR / "Ressource" / "Oil" / "Oil per capita.csv"
    )
    oil_pc = oil_pc_df[oil_pc_df["Entity"] == "World"].set_index("Year")[
        "Oil per capita (t)"
    ]
    oil_pc.index = oil_pc.index.astype(int)
    oil_pc.index.name = "year"
    common_oil = pop_world.index.intersection(oil_pc.index)
    oil_energy_EJ = (
        oil_pc.reindex(common_oil)
        * pop_world.reindex(common_oil)
        * OIL_GJ_PER_T
        / 1e9
    )
    oil_energy_EJ.index.name = "year"

    # ----- Oil proved reserves (fraction of 1980 level) -----
    # Normalized to the first year available (1980) as a proxy for nrfr.
    # Note: proved reserves increased through the 1980s–2010s (discovery >
    # consumption), so this series grows above 1.0, unlike the model's nrfr.
    oil_res_df = pd.read_csv(
        CALIB_DIR / "Ressource" / "Oil" / "Oil proved reserves.csv"
    )
    oil_res = oil_res_df[oil_res_df["Entity"] == "World"].set_index("Year")[
        "Oil proved reserves - t"
    ]
    oil_res.index = oil_res.index.astype(int)
    oil_res.index.name = "year"
    oil_res_fraction = oil_res / oil_res.iloc[0]  # normalize to 1980 level

    return {
        "coal_energy_EJ": coal_energy_EJ,
        "oil_energy_EJ": oil_energy_EJ,
        "oil_reserves_fraction": oil_res_fraction,
    }


def load_capital_calibration() -> pd.DataFrame:
    """Load world capital calibration data (aggregated from income-group CSVs).

    Source:
        ``calibration_data/Capital/Databases régionalisées/
        01 - Par niveau de développement/``

    The world aggregate is obtained from three income-group datasets
    (HIC = High-Income Countries, MIC = Middle-Income, LIC = Low-Income).

    Aggregation rules (extensive vs intensive quantities):

    +--------+-------------------------------------------+-------------------------+----------+
    | Column | Description                               | Unit                    | Aggregate|
    +========+===========================================+=========================+==========+
    | sci    | Service / social capital stock            | current USD (2015 PPP)  | sum      |
    | ici    | Industrial capital stock                  | current USD (2015 PPP)  | sum      |
    | gdp    | Gross Domestic Product (proxy for ``io``) | current USD (2015 PPP)  | sum      |
    | lf     | Labor force                               | persons                 | sum      |
    +--------+-------------------------------------------+-------------------------+----------+

    A derived column ``iopc_proxy = gdp / lf`` is added as a proxy for the
    World3 ``iopc`` (industrial output per capita) variable.  This avoids
    incorrect aggregation of the ``iopcd`` column (industrial output per capita
    desired), which is a per-capita value and absent from the LIC dataset.

    Unit conversion note:
        Calibration capital values are in 2015 constant USD (World Bank).
        World3 capital variables (``ic``, ``sc``) use 1968 USD.
        Approximate deflator: 1 USD (1968) ≈ 7.7 USD (2015) [US CPI].
        Both series are normalized to their 1997 values (the first year of
        data) so that the comparison focuses on the *growth trend* rather than
        absolute magnitude.

    Returns:
        DataFrame of world aggregated capital data indexed by integer year
        (1997–2019), with columns ``sci``, ``ici``, ``gdp``, ``lf``, and
        the derived ``iopc_proxy``.
    """
    dev_dir = (
        CALIB_DIR
        / "Capital"
        / "Databases régionalisées"
        / "01 - Par niveau de développement"
    )
    hic = pd.read_csv(dev_dir / "CAPITAL_HIC_1997_2019.csv", index_col=0)
    mic = pd.read_csv(dev_dir / "CAPITAL_MIC_1997_2019.csv", index_col=0)
    lic = pd.read_csv(dev_dir / "CAPITAL_LIC_1997_2019.csv", index_col=0)

    # Only sum extensive (additive) columns; fill_value=0 handles NaN entries.
    # Do NOT sum iopcd or lfpf as they are intensive (per-capita / fractional).
    extensive_cols = ["sci", "ici", "gdp", "lf"]
    world = (
        hic[extensive_cols]
        .add(mic[extensive_cols], fill_value=0)
        .add(lic[extensive_cols], fill_value=0)
    )
    # Derive industrial output per capita proxy as GDP / labor force.
    # Unit: current USD (2015) per person.
    world["iopc_proxy"] = world["gdp"] / world["lf"]
    # Convert "YR1997" → 1997
    world.index = pd.Index([int(yr[2:]) for yr in world.index], name="year")
    return world


# ============================================================
# PLOTTING HELPERS
# ============================================================


def _sim_interp(res: dict, key: str, years: np.ndarray) -> np.ndarray:
    """Return model values linearly interpolated at the requested years."""
    time = np.asarray(res["time"], dtype=float).reshape(-1)
    values = np.asarray(res[key], dtype=float).reshape(-1)
    years = np.asarray(years, dtype=float).reshape(-1)

    if time.size != values.size:
        raise ValueError(
            f"Cannot interpolate '{key}': time and values have different lengths "
            f"(time={time.size}, values={values.size}, original shape={np.shape(res[key])})."
        )
    return np.interp(years, time, values)


def _calib_years(series: pd.Series, sim_time: np.ndarray) -> np.ndarray:
    """Return calibration years that overlap the simulation time range."""
    return np.array([y for y in series.index if sim_time[0] <= y <= sim_time[-1]])


def _clip(sim_time: np.ndarray, values: np.ndarray, x_min: float, x_max: float):
    """Return (time, values) clipped to [x_min, x_max].

    Clipping the model trajectory before passing to ``ax.plot`` ensures that
    matplotlib's y-axis auto-scaling only considers the data within the visible
    x-window.  Without this, plotting a full 1900–2100 trajectory and then
    calling ``set_xlim(1960, 2020)`` would still scale the y-axis to the
    entire 200-year range, making the calibration-period detail invisible.

    Args:
        sim_time: 1-D array of simulation time points.
        values: 1-D array of model values, same length as *sim_time*.
        x_min: Lower bound of the desired time window (inclusive).
        x_max: Upper bound of the desired time window (inclusive).

    Returns:
        Tuple ``(clipped_time, clipped_values)`` – both 1-D NumPy arrays
        containing only the entries where ``x_min <= sim_time <= x_max``.
    """
    mask = (sim_time >= x_min) & (sim_time <= x_max)
    return sim_time[mask], values[mask]


# ============================================================
# SECTOR PLOTS
# ============================================================


def plot_population_sector(
    sim_results: dict,
    calib: pd.DataFrame,
    output_dir: str,
    cal_results: dict | None = None,
) -> None:
    """Plot Population sector comparison (one figure, 2×3 subplots).

    Compares World3 BAU outputs to the world population calibration dataset.
    No unit conversions are required: all variables are in identical units in
    both the model and the calibration CSV.

    When *cal_results* is supplied (e.g. from a post-calibration run) an
    additional green dashed line is added to every subplot for the calibrated
    scenario.

    Args:
        sim_results: Dictionary of BAU simulation results.
        calib: DataFrame returned by :func:`load_population_calibration`.
        output_dir: Directory where the figure is saved.
        cal_results: Optional dictionary of calibrated simulation results.
            When provided, a green dashed "Calibrated" line is drawn on each
            subplot alongside the BAU (blue solid) and data (red dots) traces.
    """
    sim_time = np.array(sim_results["time"])
    cal_years = np.array(calib.index.astype(int))

    _show_cal = cal_results is not None
    title_suffix = " vs Calibrated" if _show_cal else ""

    fig, axes = subplots(2, 3, figsize=(15, 9))
    fig.suptitle(
        f"Population Sector – World3 BAU{title_suffix} vs Calibration Data\n"
        "(no unit conversion required)",
        fontsize=13,
        fontweight="bold",
    )

    # ---------- Total population ----------
    ax = axes[0, 0]
    pop_model = _sim_interp(sim_results, "pop", sim_time)
    pop_calib = (
        calib["p1"] + calib["p2"] + calib["p3"] + calib["p4"]
    )
    _t, _v = _clip(sim_time, pop_model / 1e9, 1960, 2020)
    ax.plot(_t, _v, label="World3 BAU", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "pop", sim_time) / 1e9, 1960, 2020)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(cal_years, pop_calib.values / 1e9, "o", label="Calibration", color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Total population (billion persons)")
    ax.set_title("Total population (pop)")
    ax.legend(fontsize=8)
    ax.set_xlim(1960, 2020)

    # ---------- Life expectancy ----------
    ax = axes[0, 1]
    le_model = _sim_interp(sim_results, "le", sim_time)
    _t, _v = _clip(sim_time, le_model, 1960, 2020)
    ax.plot(_t, _v, label="World3 BAU", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "le", sim_time), 1960, 2020)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(cal_years, calib["life_expectancy"].values, "o", label="Calibration",
            color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Life expectancy (years)")
    ax.set_title("Life expectancy (le)")
    ax.legend(fontsize=8)
    ax.set_xlim(1960, 2020)

    # ---------- Crude birth rate ----------
    ax = axes[0, 2]
    cbr_model = _sim_interp(sim_results, "cbr", sim_time)
    _t, _v = _clip(sim_time, cbr_model, 1960, 2020)
    ax.plot(_t, _v, label="World3 BAU", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "cbr", sim_time), 1960, 2020)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(cal_years, calib["crude_birth_rate"].values, "o", label="Calibration",
            color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Crude birth rate (births per 1000/year)")
    ax.set_title("Crude birth rate (cbr)")
    ax.legend(fontsize=8)
    ax.set_xlim(1960, 2020)

    # ---------- Crude death rate ----------
    ax = axes[1, 0]
    cdr_model = _sim_interp(sim_results, "cdr", sim_time)
    _t, _v = _clip(sim_time, cdr_model, 1960, 2020)
    ax.plot(_t, _v, label="World3 BAU", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "cdr", sim_time), 1960, 2020)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(cal_years, calib["crude_death_rate"].values, "o", label="Calibration",
            color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Crude death rate (deaths per 1000/year)")
    ax.set_title("Crude death rate (cdr)")
    ax.legend(fontsize=8)
    ax.set_xlim(1960, 2020)

    # ---------- Total fertility rate ----------
    ax = axes[1, 1]
    tf_model = _sim_interp(sim_results, "tf", sim_time)
    _t, _v = _clip(sim_time, tf_model, 1960, 2020)
    ax.plot(_t, _v, label="World3 BAU", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "tf", sim_time), 1960, 2020)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(cal_years, calib["tf"].values, "o", label="Calibration",
            color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Total fertility rate (children/woman)")
    ax.set_title("Total fertility (tf)")
    ax.legend(fontsize=8)
    ax.set_xlim(1960, 2020)

    # ---------- Births per year ----------
    ax = axes[1, 2]
    b_model = _sim_interp(sim_results, "b", sim_time)
    _t, _v = _clip(sim_time, b_model / 1e6, 1960, 2020)
    ax.plot(_t, _v, label="World3 BAU", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "b", sim_time) / 1e6, 1960, 2020)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(cal_years, calib["nb_births"].values / 1e6, "o",
            label="Calibration", color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Births per year (million persons/year)")
    ax.set_title("Births per year (b)")
    ax.legend(fontsize=8)
    ax.set_xlim(1960, 2020)

    fig.tight_layout()
    savefig(os.path.join(output_dir, "population_sector.pdf"), dpi=150)
    close(fig)
    print(f"  Saved: population_sector.pdf")


def plot_agriculture_sector(
    sim_results: dict,
    calib: dict[str, pd.Series],
    output_dir: str,
    cal_results: dict | None = None,
) -> None:
    """Plot Agriculture sector comparison (one figure, 2×2 subplots).

    Conversion factors applied to calibration data:
    - ``al`` : calibration in 1000 ha → model in ha (× 1 000)
    - ``uil``: calibration in 1000 ha → model in ha (× 1 000)
    - ``pal`` : calibration in ha (despite "1000 ha" label) → model in ha
      (no multiplication); see :func:`load_agriculture_calibration` for details.
    - ``lfc`` : calibration is land fraction *harvested* (proxy for land
      fraction *cultivated*); both are dimensionless — no conversion required
      but denominators differ (see note below).

    Note on ``lfc`` vs ``lfh``:
        The World3 ``lfc = al / palt`` is arable land divided by the World3
        constant ``palt = 3.2 × 10⁹ ha`` (total potentially arable land).
        The calibration ``lfh`` is the fraction of arable land actually
        harvested.  The two are related but not identical; the model ``lfc``
        is the fraction of *potentially* arable land that has been brought
        under cultivation, while ``lfh`` is the fraction of *already arable*
        land that is harvested each year.

    Args:
        sim_results: Dictionary of BAU simulation results.
        calib: Dictionary returned by :func:`load_agriculture_calibration`.
        output_dir: Directory where the figure is saved.
        cal_results: Optional dictionary of calibrated simulation results.
            When provided, a green dashed "Calibrated" line is drawn on each
            subplot.
    """
    sim_time = np.array(sim_results["time"])
    _show_cal = cal_results is not None
    title_suffix = " vs Calibrated" if _show_cal else ""

    fig, axes = subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"Agriculture Sector – World3 BAU{title_suffix} vs Calibration Data",
        fontsize=13,
        fontweight="bold",
    )

    # ---------- Arable land (al) ----------
    # Conversion: calibration raw values in 1000 ha, multiplied by 1 000 → ha.
    ax = axes[0, 0]
    al_model = _sim_interp(sim_results, "al", sim_time)
    cal_al = calib["al"]
    cal_years_al = _calib_years(cal_al, sim_time)
    _t, _v = _clip(sim_time, al_model / 1e9, 1961, 2021)
    ax.plot(_t, _v, label="World3 BAU", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "al", sim_time) / 1e9, 1961, 2021)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(cal_years_al, cal_al.reindex(cal_years_al).values / 1e9,
            "o", label="Calibration (ali.csv × 1 000)", color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Arable land (Gha)")
    ax.set_title("Arable land (al)\n[Model: ha | Calib: 1000 ha × 1000 = ha]")
    ax.legend(fontsize=8)
    ax.set_xlim(1961, 2021)

    # ---------- Potentially arable land (pal) ----------
    # Note: calibration values are in ha (unit label "1000 ha" is incorrect).
    ax = axes[0, 1]
    pal_model = _sim_interp(sim_results, "pal", sim_time)
    cal_pal = calib["pal"]
    cal_years_pal = _calib_years(cal_pal, sim_time)
    _t, _v = _clip(sim_time, pal_model / 1e9, 1961, 2021)
    ax.plot(_t, _v, label="World3 BAU", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "pal", sim_time) / 1e9, 1961, 2021)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(cal_years_pal, cal_pal.reindex(cal_years_pal).values / 1e9,
            "o", label="Calibration (palt.csv, ha)", color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Potentially arable land (Gha)")
    ax.set_title(
        "Potentially arable land (pal)\n"
        "[Model: undeveloped PAL | Calib: broader FAO definition]"
    )
    ax.legend(fontsize=8)
    ax.set_xlim(1961, 2021)

    # ---------- Urban-industrial land (uil) ----------
    # Conversion: calibration raw values in 1000 ha, multiplied by 1 000 → ha.
    # Note: calibration data only covers 2020–2021.
    # xlim restricted to the calibration period so the 2020-2021 data points
    # are visible at the same y-scale as the model trajectory.
    ax = axes[1, 0]
    uil_model = _sim_interp(sim_results, "uil", sim_time)
    cal_uil = calib["uil"]
    cal_years_uil = np.array(cal_uil.index.astype(int))
    _t, _v = _clip(sim_time, uil_model / 1e6, 1960, 2030)
    ax.plot(_t, _v, label="World3 BAU", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "uil", sim_time) / 1e6, 1960, 2030)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(
        cal_years_uil, cal_uil.values / 1e6,
        "o", label="Calibration (uili.csv × 1 000)", color="tomato", ms=5,
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Urban-industrial land (million ha)")
    ax.set_title(
        "Urban-industrial land (uil)\n[Model: ha | Calib: 1000 ha × 1000 = ha]"
    )
    ax.legend(fontsize=8)
    # Narrow x-range so both model trajectory and the two calibration points
    # (2020–2021) fall within the same visible y-window.
    ax.set_xlim(1960, 2030)

    # ---------- Land fraction cultivated / harvested (lfc) ----------
    # No unit conversion; both are dimensionless fractions.
    # Denominators differ: model uses palt = 3.2e9 ha, calibration uses al.
    ax = axes[1, 1]
    lfc_model = _sim_interp(sim_results, "lfc", sim_time)
    cal_lfc = calib["lfc"]
    cal_years_lfc = _calib_years(cal_lfc, sim_time)
    _t, _v = _clip(sim_time, lfc_model, 1961, 2021)
    ax.plot(_t, _v, label="World3 BAU (lfc = al/palt)", color="steelblue")
    if _show_cal:
        _t2, _v2 = _clip(sim_time, _sim_interp(cal_results, "lfc", sim_time), 1961, 2021)
        ax.plot(_t2, _v2, color="mediumseagreen", linestyle="--", linewidth=1.5,
                label="Calibrated (lfc = al/palt)")
    ax.plot(
        cal_years_lfc, cal_lfc.reindex(cal_years_lfc).values,
        "o", label="Calibration (lfh = harvested/arable)", color="tomato", ms=3,
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Fraction (dimensionless)")
    ax.set_title(
        "Land fraction cultivated/harvested (lfc)\n"
        "[Model: al/palt | Calib: harvested/arable — different denominators]"
    )
    ax.legend(fontsize=8)
    ax.set_xlim(1961, 2021)

    fig.tight_layout()
    savefig(os.path.join(output_dir, "agriculture_sector.pdf"), dpi=150)
    close(fig)
    print(f"  Saved: agriculture_sector.pdf")


def plot_pollution_sector(
    sim_results: dict,
    calib: pd.DataFrame,
    output_dir: str,
    cal_results: dict | None = None,
) -> None:
    """Plot Pollution sector comparison (one figure, 2×2 subplots).

    Unit-matching approach:

    - **Pollution stock (ppol)**: The World3 model normalizes ``ppol`` by the
      1970 reference value ``ppol70 = 1.36 × 10⁸`` to obtain the dimensionless
      persistent pollution index ``ppolx = ppol / ppol70``.  The model's
      ``ppolx`` output is plotted directly.  The calibration ``ppol`` is divided
      by the same constant ``ppol70`` to obtain a comparable dimensionless index.
      Because both the model and the calibration were independently calibrated,
      their absolute levels differ at 1970 (model ``ppolx(1970) = 1.0`` by
      construction; calibration ``ppol(1970) / ppol70 ≈ 1.73``).
    - **Pollution rates (ppgio, ppgao, ppasr)**: The calibration rates are in
      physical units (CO₂-equivalent tonnes/year) that differ from the model's
      internal "pollution units/year" by a factor of ~10³–10⁴.  Both series are
      therefore divided by their respective 1970 values to obtain a dimensionless
      relative-change index (1970 = 1), allowing trend comparison.

    Args:
        sim_results: Dictionary of BAU simulation results.
        calib: DataFrame returned by :func:`load_pollution_calibration`.
        output_dir: Directory where the figure is saved.
        cal_results: Optional dictionary of calibrated simulation results.
            When provided, a green dashed "Calibrated" line is drawn on each
            subplot.
    """
    sim_time = np.array(sim_results["time"])
    cal_years = np.array(calib.index.astype(int))

    # World3 ppol70 constant (pollution units at 1970, used for normalization).
    PPOL70 = 1.36e8

    # Reference year for rate normalization.
    ref_year = 1970

    _show_cal = cal_results is not None
    title_suffix = " vs Calibrated" if _show_cal else ""

    fig, axes = subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"Pollution Sector – World3 BAU{title_suffix} vs Calibration Data\n"
        "(model: ppolx = ppol/ppol70; rates normalized to 1970 = 1)",
        fontsize=13,
        fontweight="bold",
    )

    # Helper: filter simulation time to calibration range
    mask = (sim_time >= cal_years[0]) & (sim_time <= cal_years[-1])

    # ---------- Persistent pollution index (ppolx = ppol / ppol70) ----------
    # Model: ppolx is a direct output of the World3 pollution sector.
    # Calibration: ppol_calib / ppol70 (same normalization constant).
    # Note: model ppolx(1970) = 1.0 by construction; calib at 1970 ≈ 1.73
    #       reflecting the different calibration starting conditions.
    ax = axes[0, 0]
    ppolx_model = _sim_interp(sim_results, "ppolx", sim_time)
    ppolx_calib = calib["ppol"].values / PPOL70
    ax.plot(sim_time[mask], ppolx_model[mask],
            label="World3 BAU (ppolx = ppol/ppol70)", color="steelblue")
    if _show_cal:
        ppolx_cal = _sim_interp(cal_results, "ppolx", sim_time)
        ax.plot(sim_time[mask], ppolx_cal[mask],
                color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated")
    ax.plot(cal_years, ppolx_calib, "o",
            label=f"Calibration (ppol / ppol70, ppol70={PPOL70:.2e})",
            color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Pollution index ppolx (ppol/ppol70, dimensionless)")
    ax.set_title(
        "Persistent pollution index (ppolx)\n"
        f"[Both divided by ppol70 = {PPOL70:.2e}]"
    )
    ax.legend(fontsize=8)

    # ---------- Pollution rates – normalized to 1970 = 1 ----------
    # Both model and calibration rates are divided by their own 1970 values so
    # that trends can be compared despite different absolute units.
    rate_specs = [
        ("ppgio", "ppgio",
         "Industrial pollution gen. rate (ppgio)", (0, 1)),
        ("ppgao", "ppgao",
         "Agricultural pollution gen. rate (ppgao)", (1, 0)),
        ("ppasr", "ppasr",
         "Pollution assimilation rate (ppasr)", (1, 1)),
    ]
    for model_key, calib_key, title, pos in rate_specs:
        ax = axes[pos]
        model_vals = _sim_interp(sim_results, model_key, sim_time)
        ref_model = float(np.interp(float(ref_year), sim_time, model_vals))
        model_norm = model_vals / ref_model if ref_model != 0 else model_vals

        ref_calib = calib.at[ref_year, calib_key]
        calib_norm = calib[calib_key].values / ref_calib if ref_calib != 0 else calib[calib_key].values

        ax.plot(sim_time[mask], model_norm[mask],
                label=f"World3 BAU (norm. to {ref_year})", color="steelblue")
        if _show_cal:
            cal_vals = _sim_interp(cal_results, model_key, sim_time)
            ref_cal_val = float(np.interp(float(ref_year), sim_time, cal_vals))
            cal_norm = cal_vals / ref_cal_val if ref_cal_val != 0 else cal_vals
            ax.plot(sim_time[mask], cal_norm[mask],
                    color="mediumseagreen", linestyle="--", linewidth=1.5,
                    label=f"Calibrated (norm. to {ref_year})")
        ax.plot(cal_years, calib_norm, "o",
                label=f"Calibration (norm. to {ref_year})", color="tomato", ms=3)
        ax.set_xlabel("Year")
        ax.set_ylabel(f"Relative change ({ref_year} = 1)")
        ax.set_title(f"{title}\n[Both divided by their {ref_year} value]")
        ax.legend(fontsize=8)

    fig.tight_layout()
    savefig(os.path.join(output_dir, "pollution_sector.pdf"), dpi=150)
    close(fig)
    print(f"  Saved: pollution_sector.pdf")


def plot_resource_sector(
    sim_results: dict,
    calib: dict[str, pd.Series],
    output_dir: str,
    cal_results: dict | None = None,
) -> None:
    """Plot Resource sector comparison (one figure, 2×2 subplots).

    Unit notes:

    - **``nrfr``** (model, dimensionless) vs oil proved reserves fraction
      (calibration, dimensionless, normalized to 1980 level).  No conversion
      required, but the calibration covers oil only and proved reserves
      **increase** over the historical period (exploration outpaced consumption),
      so the two series have opposite trends.
    - **Total fossil energy (EJ/year)** vs model ``nrur`` (resource usage rate,
      World3 resource units/year).  Shown on dual y-axes because units differ.
      Calibration energy derived as::

          coal_energy (EJ/year) = coal_per_capita × population × 29.3 GJ/t / 10⁹
          oil_energy  (EJ/year) = oil_per_capita  × population × 41.868 GJ/t / 10⁹
          total_energy = coal_energy + oil_energy

    Args:
        sim_results: Dictionary of BAU simulation results.
        calib: Dictionary returned by :func:`load_resource_calibration`.
        output_dir: Directory where the figure is saved.
        cal_results: Optional dictionary of calibrated simulation results.
            When provided, a green dashed "Calibrated" line is drawn on the
            ``nrfr`` and ``nrur`` subplots (the coal/oil energy subplots show
            calibration data only and are unaffected).
    """
    sim_time = np.array(sim_results["time"])
    _show_cal = cal_results is not None
    title_suffix = " vs Calibrated" if _show_cal else ""

    fig, axes = subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"Resource Sector – World3 BAU{title_suffix} vs Calibration Data",
        fontsize=13,
        fontweight="bold",
    )

    # ---------- nrfr vs oil proved reserves fraction ----------
    # Model: fraction of initial resources remaining (nrfr = nr / nri).
    # Calibration: fraction of 1980 oil proved reserves.
    # Both are dimensionless; no conversion required.
    # y-axis auto-scaled to show both series (oil fraction grows above 1.0).
    ax = axes[0, 0]
    nrfr_model = _sim_interp(sim_results, "nrfr", sim_time)
    oil_frac = calib["oil_reserves_fraction"]
    cal_years_oil = np.array(oil_frac.index.astype(int))
    _t, _v = _clip(sim_time, nrfr_model, 1980, 2020)
    ax.plot(_t, _v, label="World3 BAU (nrfr)", color="steelblue")
    if _show_cal:
        nrfr_cal = _sim_interp(cal_results, "nrfr", sim_time)
        _t2, _v2 = _clip(sim_time, nrfr_cal, 1980, 2020)
        ax.plot(_t2, _v2,
                color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated (nrfr)")
    ax.plot(
        cal_years_oil, oil_frac.values,
        "o", label="Oil reserves / 1980 level (↑ exploration > consumption)",
        color="tomato", ms=3,
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Fraction (dimensionless)")
    ax.set_title(
        "Resource fraction remaining (nrfr)\n"
        "[Model: all NR resources ↓ | Calib: oil proved reserves ↑]"
    )
    ax.legend(fontsize=7)
    ax.set_xlim(1980, 2020)
    # No fixed ylim — let auto-scale show the full range of both series.

    # ---------- nrur (model) vs total fossil energy (calibration) ----------
    # nrur: model nonrenewable resource usage rate (World3 resource units/year).
    # total_energy: sum of coal+oil final energy consumption (EJ/year).
    # Dual y-axes because units differ.
    ax = axes[0, 1]
    nrur_model = _sim_interp(sim_results, "nrur", sim_time)
    coal_ej = calib["coal_energy_EJ"]
    oil_ej = calib["oil_energy_EJ"]
    common_years = np.intersect1d(
        np.array(coal_ej.index.astype(int)),
        np.array(oil_ej.index.astype(int)),
    )
    total_ej = coal_ej.reindex(common_years).values + oil_ej.reindex(common_years).values

    mask_ej = (sim_time >= common_years[0]) & (sim_time <= common_years[-1])
    ax.plot(sim_time[mask_ej], nrur_model[mask_ej],
            label="World3 BAU (nrur, resource units/year)", color="steelblue")
    if _show_cal:
        nrur_cal = _sim_interp(cal_results, "nrur", sim_time)
        ax.plot(sim_time[mask_ej], nrur_cal[mask_ej],
                color="mediumseagreen", linestyle="--", linewidth=1.5,
                label="Calibrated (nrur)")
    ax2 = ax.twinx()
    ax2.plot(common_years, total_ej, "o",
             label="Coal + oil final energy (EJ/year)", color="tomato", ms=3)
    ax2.set_ylabel("Total fossil energy (EJ/year)", color="tomato")
    ax2.tick_params(axis="y", labelcolor="tomato")
    ax.set_xlabel("Year")
    ax.set_ylabel("nrur (resource units/year)", color="steelblue")
    ax.tick_params(axis="y", labelcolor="steelblue")
    ax.set_title(
        "Resource usage rate (nrur) vs fossil energy\n"
        "[Dual axis: coal + oil, 29.3 GJ/t + 41.868 GJ/t]"
    )
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7)

    # ---------- Coal final energy (EJ/year) ----------
    ax = axes[1, 0]
    cal_years_coal = np.array(coal_ej.index.astype(int))
    ax.plot(cal_years_coal, coal_ej.values, "o-",
            label="Coal final energy (calibration)", color="saddlebrown", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Coal final energy (EJ/year)")
    ax.set_title(
        "Coal final energy consumption\n"
        "[coal per capita × population × 29.3 GJ/t / 10⁹]"
    )
    ax.legend(fontsize=8)

    # ---------- Oil final energy (EJ/year) ----------
    ax = axes[1, 1]
    cal_years_oil_ej = np.array(oil_ej.index.astype(int))
    ax.plot(cal_years_oil_ej, oil_ej.values, "o-",
            label="Oil final energy (calibration)", color="darkorange", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Oil final energy (EJ/year)")
    ax.set_title(
        "Oil final energy consumption\n"
        "[oil per capita × population × 41.868 GJ/t / 10⁹]"
    )
    ax.legend(fontsize=8)

    fig.tight_layout()
    savefig(os.path.join(output_dir, "resource_sector.pdf"), dpi=150)
    close(fig)
    print(f"  Saved: resource_sector.pdf")


def plot_capital_sector(
    sim_results: dict,
    calib: pd.DataFrame,
    output_dir: str,
    cal_results: dict | None = None,
) -> None:
    """Plot Capital sector comparison (one figure, 2×2 subplots).

    Calibration data are in 2015 constant USD (World Bank), while the World3
    model uses 1968 USD.  Both series are normalized to their 1997 values
    (the first year of calibration data) so that the comparison focuses on
    growth trends rather than absolute magnitudes.

    Normalization:
        ``value_normalized(year) = value(year) / value(1997)``

    The calibration proxy for industrial output per capita (``iopc``) is
    computed as ``gdp / lf`` (GDP divided by labor force), which correctly
    aggregates per-capita quantities across income groups.

    No further unit conversion is applied beyond this normalization.

    Args:
        sim_results: Dictionary of BAU simulation results.
        calib: DataFrame returned by :func:`load_capital_calibration`.
        output_dir: Directory where the figure is saved.
        cal_results: Optional dictionary of calibrated simulation results.
            When provided, a green dashed "Calibrated" line is drawn on each
            subplot.
    """
    sim_time = np.array(sim_results["time"])
    cal_years = np.array(calib.index.astype(int))

    # Validate that the reference year 1997 is present in the calibration index.
    ref_year = 1997
    if ref_year not in calib.index:
        raise ValueError(
            f"Reference year {ref_year} is missing from the capital calibration "
            f"index (available years: {calib.index.min()}–{calib.index.max()}).  "
            "Cannot normalize to 1997 = 1."
        )
    # Normalize calibration data to 1997 baseline
    calib_norm = calib.divide(calib.loc[ref_year], axis="columns")

    # Helper: normalize model series to 1997 value
    def _norm_model(key: str, res: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        _res = sim_results if res is None else res
        vals = _sim_interp(_res, key, sim_time)
        ref = np.interp(1997.0, sim_time, vals)
        return sim_time, vals / ref if ref != 0 else vals

    _show_cal = cal_results is not None
    title_suffix = " vs Calibrated" if _show_cal else ""

    fig, axes = subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"Capital Sector – World3 BAU{title_suffix} vs Calibration Data\n"
        "(both series normalized to 1997 = 1; calib: 2015 USD, model: 1968 USD)",
        fontsize=13,
        fontweight="bold",
    )

    # ---------- Industrial capital (ic) ----------
    ax = axes[0, 0]
    t_ic, ic_norm = _norm_model("ic")
    _t, _v = _clip(t_ic, ic_norm, 1997, 2019)
    ax.plot(_t, _v, label="World3 BAU (ic, norm.)", color="steelblue")
    if _show_cal:
        _, ic_cal_norm = _norm_model("ic", cal_results)
        _t2, _v2 = _clip(t_ic, ic_cal_norm, 1997, 2019)
        ax.plot(_t2, _v2,
                color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated (ic, norm.)")
    ax.plot(cal_years, calib_norm["ici"].values, "o",
            label="Calibration (ici, norm.)", color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Normalised (1997 = 1)")
    ax.set_title("Industrial capital (ic)\n[1968 USD (model) vs 2015 USD (calib), both norm. to 1997]")
    ax.legend(fontsize=8)
    ax.set_xlim(1997, 2019)

    # ---------- Service / social capital (sc) ----------
    ax = axes[0, 1]
    t_sc, sc_norm = _norm_model("sc")
    _t, _v = _clip(t_sc, sc_norm, 1997, 2019)
    ax.plot(_t, _v, label="World3 BAU (sc, norm.)", color="steelblue")
    if _show_cal:
        _, sc_cal_norm = _norm_model("sc", cal_results)
        _t2, _v2 = _clip(t_sc, sc_cal_norm, 1997, 2019)
        ax.plot(_t2, _v2,
                color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated (sc, norm.)")
    ax.plot(cal_years, calib_norm["sci"].values, "o",
            label="Calibration (sci, norm.)", color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Normalised (1997 = 1)")
    ax.set_title("Service / social capital (sc)\n[1968 USD (model) vs 2015 USD (calib), both norm. to 1997]")
    ax.legend(fontsize=8)
    ax.set_xlim(1997, 2019)

    # ---------- Industrial output per capita (iopc) ----------
    ax = axes[1, 0]
    t_iopc, iopc_norm = _norm_model("iopc")
    _t, _v = _clip(t_iopc, iopc_norm, 1997, 2019)
    ax.plot(_t, _v, label="World3 BAU (iopc, norm.)", color="steelblue")
    if _show_cal:
        _, iopc_cal_norm = _norm_model("iopc", cal_results)
        _t2, _v2 = _clip(t_iopc, iopc_cal_norm, 1997, 2019)
        ax.plot(_t2, _v2,
                color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated (iopc, norm.)")
    # iopc_proxy = gdp / lf is the calibration proxy for industrial output per capita.
    ax.plot(cal_years, calib_norm["iopc_proxy"].values, "o",
            label="Calibration (gdp/lf, norm.)", color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Normalised (1997 = 1)")
    ax.set_title(
        "Industrial output per capita (iopc)\n"
        "[1968 USD/person (model) vs gdp/lf in 2015 USD/person (calib)]"
    )
    ax.legend(fontsize=8)
    ax.set_xlim(1997, 2019)

    # ---------- Labor force (lf) ----------
    # Model lf = lfpf × (p2 + p3); calibration lf = World Bank labor force.
    # lf is in persons for both; no conversion required.
    ax = axes[1, 1]
    t_lf, lf_norm = _norm_model("lf")
    _t, _v = _clip(t_lf, lf_norm, 1997, 2019)
    ax.plot(_t, _v, label="World3 BAU (lf, norm.)", color="steelblue")
    if _show_cal:
        _, lf_cal_norm = _norm_model("lf", cal_results)
        _t2, _v2 = _clip(t_lf, lf_cal_norm, 1997, 2019)
        ax.plot(_t2, _v2,
                color="mediumseagreen", linestyle="--", linewidth=1.5, label="Calibrated (lf, norm.)")
    ax.plot(cal_years, calib_norm["lf"].values, "o",
            label="Calibration (lf, norm.)", color="tomato", ms=3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Normalised (1997 = 1)")
    ax.set_title("Labor force (lf)\n[persons – no unit conversion; both norm. to 1997]")
    ax.legend(fontsize=8)
    ax.set_xlim(1997, 2019)

    fig.tight_layout()
    savefig(os.path.join(output_dir, "capital_sector.pdf"), dpi=150)
    close(fig)
    print(f"  Saved: capital_sector.pdf")


# ============================================================
# MAIN
# ============================================================


def main():
    """Run the BAU simulation and generate per-sector comparison plots."""
    output_dir = "./calibration_comparison"
    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1 – Run World3 BAU simulation (1900–2100, yearly time steps)
    # ------------------------------------------------------------------
    print("Running World3 BAU simulation (1900–2100)...")
    sim_results = run_bau_simulation()
    print("  Simulation complete.")

    # ------------------------------------------------------------------
    # Step 2 – Load calibration data
    # ------------------------------------------------------------------
    print("Loading calibration data...")
    pop_calib = load_population_calibration()
    agr_calib = load_agriculture_calibration()
    pol_calib = load_pollution_calibration()
    res_calib = load_resource_calibration()
    cap_calib = load_capital_calibration()
    print("  Calibration data loaded.")

    # ------------------------------------------------------------------
    # Step 3 – Generate per-sector comparison plots
    # ------------------------------------------------------------------
    print(f"Generating sector plots in '{output_dir}/'...")

    plot_population_sector(sim_results, pop_calib, output_dir)
    plot_agriculture_sector(sim_results, agr_calib, output_dir)
    plot_pollution_sector(sim_results, pol_calib, output_dir)
    plot_resource_sector(sim_results, res_calib, output_dir)
    plot_capital_sector(sim_results, cap_calib, output_dir)

    print("Done.")


if __name__ == "__main__":
    main()
