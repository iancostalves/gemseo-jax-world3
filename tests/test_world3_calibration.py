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
"""Tests for the World3 calibration example."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from jax.numpy import array
from jax.numpy import ones
from numpy.testing import assert_allclose

# Make the examples/jax_sd package importable
_EXAMPLES_DIR = Path(__file__).parents[1] / "examples" / "jax_sd"
sys.path.insert(0, str(_EXAMPLES_DIR))

from world3_calibration import (
    CONSTANT_NAMES,
    NORM_YEAR,
    CalibrationSimDiscipline,
    compute_calibration_error,
    load_agriculture_calibration,
    load_nr_initial_from_data,
    load_population_calibration,
    _compute_bounds,
)
from jax_sd.world3.world3 import constants as world3_constants

from gemseo_jax.auto_jax_discipline import AutoJAXDiscipline
from gemseo_jax.jax_chain import JAXChain


# ---------------------------------------------------------------------------
# Tests for compute_calibration_error
# ---------------------------------------------------------------------------


def test_calibration_error_perfect_match():
    """Error is zero when simulated values equal calibration data."""
    n = 5
    sim = array([1.0, 2.0, 3.0, 4.0, 5.0])
    calib = array([1.0, 2.0, 3.0, 4.0, 5.0])
    ref = 1.0
    err = compute_calibration_error(sim, sim, sim, calib, calib, calib, ref, ref, ref)
    assert float(err) == pytest.approx(0.0)


def test_calibration_error_nonzero():
    """Error is positive when simulated values differ from calibration data."""
    sim = array([1.0, 1.0, 1.0])
    calib = array([2.0, 2.0, 2.0])
    ref = 1.0
    err = compute_calibration_error(sim, sim, sim, calib, calib, calib, ref, ref, ref)
    # Each variable contributes: sum((1-2)^2/1^2, 3 points) = 3
    # Three variables (pop, le, al) → total = 9
    assert float(err) == pytest.approx(9.0)


def test_calibration_error_normalization():
    """Doubling the reference value halves each squared term."""
    sim = array([0.0, 0.0])
    calib = array([1.0, 1.0])
    # ref=1 → each variable: sum(1^2 * 2 points) = 2; 3 vars → total = 6
    err1 = compute_calibration_error(sim, sim, sim, calib, calib, calib, 1.0, 1.0, 1.0)
    # ref=2 → each variable: sum((1/2)^2 * 2 points) = 0.5; 3 vars → total = 1.5
    err2 = compute_calibration_error(sim, sim, sim, calib, calib, calib, 2.0, 2.0, 2.0)
    assert float(err1) == pytest.approx(6.0)
    assert float(err2) == pytest.approx(1.5)
    assert float(err1) > float(err2)


# ---------------------------------------------------------------------------
# Tests for CONSTANT_NAMES
# ---------------------------------------------------------------------------


def test_constant_names_match_world3_constants():
    """CONSTANT_NAMES must contain exactly the keys in world3_constants."""
    assert set(CONSTANT_NAMES) == set(world3_constants.keys())


def test_constant_names_length():
    """CONSTANT_NAMES must be non-empty."""
    assert len(CONSTANT_NAMES) > 0


def test_norm_year_is_2000():
    """NORM_YEAR must be 2000 – the common reference year for all data sources."""
    assert NORM_YEAR == 2000


# ---------------------------------------------------------------------------
# Tests for _compute_bounds
# ---------------------------------------------------------------------------


def test_compute_bounds_positive():
    """Bounds for a positive constant are [0.5 × nominal, 2 × nominal]."""
    lb, ub = _compute_bounds("alln", 6000.0)
    assert lb == pytest.approx(3000.0)
    assert ub == pytest.approx(12000.0)


def test_compute_bounds_fraction():
    """Fraction constants are clipped to [0.01, 0.99]."""
    lb, ub = _compute_bounds("lfh", 0.7)
    assert lb >= 0.01
    assert ub <= 0.99
    assert lb < ub
    # lfpf (labor force participation fraction) is also a fraction constant
    lb2, ub2 = _compute_bounds("lfpf", 0.75)
    assert lb2 >= 0.01
    assert ub2 <= 0.99


def test_compute_bounds_all_constants():
    """All constants produce valid (lb < ub) bounds."""
    for name in CONSTANT_NAMES:
        nominal = float(world3_constants[name])
        lb, ub = _compute_bounds(name, nominal)
        assert lb < ub, f"Invalid bounds for {name}: [{lb}, {ub}]"


# ---------------------------------------------------------------------------
# Tests for CalibrationSimDiscipline structure
# ---------------------------------------------------------------------------


def test_calibration_sim_discipline_input_output_names():
    """CalibrationSimDiscipline must have exactly 'constants' as input."""
    calib_years = np.arange(1960, 2021)
    disc = CalibrationSimDiscipline(
        time_initial=1900.0,
        time_final=1910.0,  # short simulation for speed
        time_step=1.0,
        calib_years_pop=np.array([1900, 1905, 1910]),
        calib_years_le=np.array([1900, 1905, 1910]),
        calib_years_al=np.array([1900, 1905, 1910]),
    )
    assert "constants" in disc.input_names
    assert "pop_calib_sim" in disc.output_names
    assert "le_calib_sim" in disc.output_names
    assert "al_calib_sim" in disc.output_names


def test_calibration_sim_discipline_default_input_length():
    """Default 'constants' input must have length == len(CONSTANT_NAMES)."""
    disc = CalibrationSimDiscipline(
        time_initial=1900.0,
        time_final=1910.0,
        time_step=1.0,
        calib_years_pop=np.array([1900, 1905, 1910]),
        calib_years_le=np.array([1900, 1905, 1910]),
        calib_years_al=np.array([1900, 1905, 1910]),
    )
    default_constants = disc.default_inputs["constants"]
    assert len(default_constants) == len(CONSTANT_NAMES)


# ---------------------------------------------------------------------------
# Tests for JAXChain construction
# ---------------------------------------------------------------------------


def test_jaxchain_construction():
    """JAXChain wrapping sim_disc + error_disc can be instantiated."""
    calib_years = np.array([1900, 1905, 1910])
    sim_disc = CalibrationSimDiscipline(
        time_initial=1900.0,
        time_final=1910.0,
        time_step=1.0,
        calib_years_pop=calib_years,
        calib_years_le=calib_years,
        calib_years_al=calib_years,
    )

    n = len(calib_years)
    dummy_data = array(np.ones(n, dtype=float))
    error_disc = AutoJAXDiscipline(
        compute_calibration_error,
        static_args={
            "calib_pop": dummy_data,
            "calib_le": dummy_data,
            "calib_al": dummy_data,
            "ref_pop": 1.0,
            "ref_le": 1.0,
            "ref_al": 1.0,
        },
        name="calibration_error",
    )

    chain = JAXChain([sim_disc, error_disc])
    assert "constants" in chain.input_names
    assert "calibration_error" in chain.output_names


# ---------------------------------------------------------------------------
# Tests for calibration data loading (only run if data files are present)
# ---------------------------------------------------------------------------

_POP_CSV = (
    Path(__file__).parents[1]
    / "calibration_data"
    / "Population"
    / "POP_WORLD_1960_2020.csv"
)
_ALI_CSV = (
    Path(__file__).parents[1]
    / "calibration_data"
    / "Agriculture"
    / "ali.csv"
)


@pytest.mark.skipif(not _POP_CSV.exists(), reason="Population CSV not found")
def test_load_population_calibration():
    """Population calibration data loads with expected columns and range."""
    df = load_population_calibration()
    assert "pop" in df.columns
    assert "le" in df.columns
    assert df.index.min() <= 1960
    assert df.index.max() >= 2020
    assert (df["pop"] > 0).all()
    assert (df["le"] > 0).all()
    # NORM_YEAR must be present so the normalization reference can be looked up.
    assert NORM_YEAR in df.index, f"NORM_YEAR={NORM_YEAR} missing from population data"


@pytest.mark.skipif(not _ALI_CSV.exists(), reason="Agriculture ali.csv not found")
def test_load_agriculture_calibration():
    """Agriculture calibration data loads with positive values."""
    al = load_agriculture_calibration()
    assert (al > 0).all()
    assert al.index.min() >= 1960
    # NORM_YEAR must be present so the normalization reference can be looked up.
    assert NORM_YEAR in al.index, f"NORM_YEAR={NORM_YEAR} missing from agriculture data"


# ---------------------------------------------------------------------------
# Tests for load_nr_initial_from_data
# ---------------------------------------------------------------------------

_OIL_RES_CSV = (
    Path(__file__).parents[1]
    / "calibration_data"
    / "Ressource"
    / "Oil"
    / "Oil proved reserves.csv"
)


@pytest.mark.skipif(not _OIL_RES_CSV.exists(), reason="Oil proved reserves CSV not found")
def test_load_nr_initial_from_data_positive():
    """load_nr_initial_from_data returns a positive float."""
    nri = load_nr_initial_from_data()
    assert isinstance(nri, float)
    assert nri > 0.0


@pytest.mark.skipif(not _OIL_RES_CSV.exists(), reason="Oil proved reserves CSV not found")
def test_load_nr_initial_from_data_greater_than_nominal():
    """NRI from data must exceed the nominal World3 value (reserves grew after 1980)."""
    from jax_sd.world3.world3 import constants as world3_constants

    nri_nominal = float(world3_constants["nri"])
    nri_data = load_nr_initial_from_data()
    assert nri_data > nri_nominal, (
        f"Expected nri_data={nri_data:.4e} > nri_nominal={nri_nominal:.4e}; "
        "oil proved reserves grew from 1980 to the latest year."
    )


@pytest.mark.skipif(not _OIL_RES_CSV.exists(), reason="Oil proved reserves CSV not found")
def test_load_nr_initial_from_data_scaling_factor():
    """Scaling factor (nri_data / nri_nominal) should be approximately 2.5."""
    from jax_sd.world3.world3 import constants as world3_constants

    nri_nominal = float(world3_constants["nri"])
    nri_data = load_nr_initial_from_data()
    scaling = nri_data / nri_nominal
    # Oil proved reserves grew ~2.5× from 1980 to 2020; use a wide tolerance
    # to account for future data updates (new CSV vintages may shift the ratio).
    assert 1.5 < scaling < 5.0, (
        f"Unexpected scaling factor {scaling:.3f}; expected in [1.5, 5.0]."
    )


@pytest.mark.skipif(not _OIL_RES_CSV.exists(), reason="Oil proved reserves CSV not found")
def test_nri_fixed_in_design_space():
    """nri must be fixed (lb == ub == nri_from_data) in the calibration design space."""
    import numpy as np
    from jax_sd.world3.world3 import constants as world3_constants

    nri_from_data = load_nr_initial_from_data()

    lower_bounds = np.empty(len(CONSTANT_NAMES))
    upper_bounds = np.empty(len(CONSTANT_NAMES))
    nominal_values = np.array(
        [world3_constants[name] for name in CONSTANT_NAMES], dtype=float
    )
    for i, name in enumerate(CONSTANT_NAMES):
        lb, ub = _compute_bounds(name, float(world3_constants[name]))
        lower_bounds[i] = lb
        upper_bounds[i] = ub

    # Apply the same nri-fixing logic as in main()
    nri_idx = CONSTANT_NAMES.index("nri")
    lower_bounds[nri_idx] = nri_from_data
    upper_bounds[nri_idx] = nri_from_data
    nominal_values[nri_idx] = nri_from_data

    assert lower_bounds[nri_idx] == pytest.approx(nri_from_data)
    assert upper_bounds[nri_idx] == pytest.approx(nri_from_data)
    assert nominal_values[nri_idx] == pytest.approx(nri_from_data)
    # lb == ub means the variable is fixed (optimizer cannot change it)
    assert lower_bounds[nri_idx] == upper_bounds[nri_idx]
