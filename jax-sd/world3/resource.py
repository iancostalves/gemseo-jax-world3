# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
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
"""World3 Resource sub-sector."""
from __future__ import annotations

from gemseo_world3.compatibility import array
from gemseo_world3.compatibility import divide
from gemseo_world3.compatibility import multiply
from gemseo_world3.ode.system_dynamics.table_function import TableFunction
from gemseo_world3.ode.world3.sectorworld3 import SectorWorld3


class TableFCAOR(TableFunction):
    """Fraction of capital allocated to obtaining resource TableFunction."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
            output_data=array(
                [1.0, 0.9, 0.7, 0.5, 0.2, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05]
            ),
            input_name="nrfr",
            output_name="fcaor",
            interpolation_kind="linear",
        )


class TablePCRUM(TableFunction):
    """Fraction of capital allocated to obtaining resource TableFunction."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array(
                [0.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0, 1400.0, 1600.0]
            ),
            output_data=array([0.0, 0.85, 2.6, 4.4, 5.4, 6.2, 6.8, 7.0, 7.0]),
            input_name="iopc",
            output_name="pcrum",
            interpolation_kind="linear",
        )


# Atomic compute_ functions :


def compute_nrfr(nr, nri):
    """Compute function nrfr variable."""
    nrfr = divide(nr, nri)
    return nrfr


def compute_fcaor(nrfr, fcaor_table):
    """Compute function fcaor variable."""
    fcaor = fcaor_table.interpolate(nrfr)
    return fcaor


def compute_pcrum(iopc, pcrum_table):
    """Compute function pcrum variable."""
    pcrum = pcrum_table.interpolate(iopc)
    return pcrum


def compute_nrur(pop, pcrum, nruf):
    """Compute function nrur variable."""
    nrur = multiply(nruf, multiply(pop, pcrum))
    return nrur


def compute_nr_rate(nrur):
    """Compute function nr_rate variable."""
    nr_rate = -nrur
    return nr_rate


states = ["nr"]
constants = {"nri": 1e12, "nruf": 1.0}
exogenous = ["iopc", "pop"]
tables = {"fcaor": TableFCAOR(), "pcrum": TablePCRUM()}
delays = {}
outputs = {
    "nrfr": compute_nrfr,
    "fcaor": compute_fcaor,
    "pcrum": compute_pcrum,
    "nrur": compute_nrur,
    "nr_rate": compute_nr_rate,
}
names_to_fullnames = {
    "nr": "nonrenewable resources",
    "nri": "nonrenewable resources initial",
    "nruf": "nonrenewable resource usage factor",
    "iopc": "industrial output per capita",
    "pop": "population",
    "nrfr": "nonrenewable resource fraction remaining",
    "fcaor": "fraction of capital allocated to obtaining resource",
    "pcrum": "per capita resource usage multiplier",
    "nrur": "nonrenewable resource usage rate",
}


class Resource(SectorWorld3):
    """World3 Resource as a SystemDynamicsModel."""

    def __init__(self, set_as_pyworld3=True):
        """Initialize Resource SystemDynamicsModel object."""
        super().__init__(
            states=states,
            constants=constants,
            exogenous=exogenous,
            tables=tables,
            delays=delays,
            outputs=outputs,
            names_to_fullnames=names_to_fullnames,
            set_as_pyworld3=set_as_pyworld3,
        )

    # def rhs_as_array(self, time, state):
    #     """Resource RHS."""
    #     # Unpack state
    #     # nr = state
    #
    #     # Interpolate exogenous input at t=time
    #     iopc = self.exogenous_timetables["iopc"].interpolate(time)
    #     pop = self.exogenous_timetables["pop"].interpolate(time)
    #
    #     # Compute outputs in correct order
    #     # nrfr = compute_nrfr(nr, self.constants["nri"])
    #     # fcaor = compute_fcaor(nrfr, self.table_functions["fcaor"])
    #     pcrum = compute_pcrum(iopc, self.table_functions["pcrum"])
    #     nrur = compute_nrur(self.constants["nruf"], pop, pcrum)
    #     nr_rate = compute_nr_rate(nrur)
    #
    #     return nr_rate
