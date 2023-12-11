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
"""World3 Pollution sub-sector."""
from __future__ import annotations

from gemseo_world3.compatibility import array
from gemseo_world3.compatibility import divide
from gemseo_world3.compatibility import multiply
from gemseo_world3.ode.system_dynamics.delay import Delay
from gemseo_world3.ode.system_dynamics.table_function import TableFunction
from gemseo_world3.ode.world3.sectorworld3 import SectorWorld3


class TableAHLM(TableFunction):
    """Assimilation half-life multiplier TableFunction."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([1.0, 251.0, 501.0, 751.0, 1001.0]),
            output_data=array([1.0, 11.0, 21.0, 31.0, 41.0]),
            input_name="ppolx",
            output_name="ahlm",
            interpolation_kind="linear",
        )


def compute_ppolx(ppol, ppol70):
    """Compute function ppolx variable."""
    ppolx = divide(ppol, ppol70)
    return ppolx


def compute_ppgio(pcrum, pop, frpm, imef, imti):
    """Compute function ppgio variable."""
    ppgio = multiply(frpm, multiply(imef, multiply(imti, multiply(pcrum, pop))))
    return ppgio


def compute_ppgao(al, aiph, fipm, amti):
    """Compute function ppgao variable."""
    ppgao = multiply(fipm, multiply(amti, multiply(aiph, al)))
    return ppgao


def compute_ppgr(ppgio, ppgao, ppgf):
    """Compute function ppgr variable."""
    ppgr = multiply(ppgf, ppgio + ppgao)
    return ppgr


def compute_ahlm(ppolx, ahlm_table):
    """Compute function ahlm variable."""
    ahlm = ahlm_table.interpolate(ppolx)
    return ahlm


def compute_ahl(ahlm, ahl70):
    """Compute function ahl variable."""
    ahl = multiply(ahl70, ahlm)
    return ahl


def compute_ppapr(ppgr_delay):
    """Compute function ppapr variable."""
    ppapr = ppgr_delay[-1]
    return ppapr


def compute_ppasr(ppol, ahl):
    """Compute function ppasr variable."""
    ppasr = divide(ppol, 1.4 * ahl)
    return ppasr


def compute_ppol_rate(ppapr, ppasr):
    """Compute function ppol_rate variable."""
    ppol_rate = ppapr - ppasr
    return ppol_rate


def compute_ppgr_delay_rate(ppgr_delay, ppgr, pptd, ppgr_delay_obj):
    """Compute function ppgr_delay_rate variable."""
    ppgr_delay_rate = ppgr_delay_obj.rhs_as_array(ppgr_delay, ppgr, pptd)
    return ppgr_delay_rate


states = ["ppol", "ppgr_delay"]
constants = {
    "ppoli": 2.5e7,
    "ppol70": 1.36e8,
    "ahl70": 1.5,
    "frpm": 0.02,
    "imef": 0.1,
    "imti": 10.0,
    "fipm": 0.001,
    "amti": 1.0,
    "ppgf": 1.0,
    "pptd": 20.0,
}
exogenous = ["pcrum", "pop", "aiph", "al"]
tables = {"ahlm": TableAHLM()}
delays = {"ppgr_delay": Delay(3, "ppgr", "ppapr")}
outputs = {
    "ppolx": compute_ppolx,
    "ppgio": compute_ppgio,
    "ppgao": compute_ppgao,
    "ppgr": compute_ppgr,
    "ahlm": compute_ahlm,
    "ahl": compute_ahl,
    "ppapr": compute_ppapr,
    "ppasr": compute_ppasr,
    "ppol_rate": compute_ppol_rate,
    "ppgr_delay_rate": compute_ppgr_delay_rate,
}
names_to_fullnames = {
    "ppol": "persistent pollution",
    "ppgr_delay": "ppgr 3rd order delay",
    "ppoli": "persistent pollution initial",
    "ppol70": "persistent pollution in 1970",
    "ahl70": "assimilation half-life in 1970",
    "frpm": "fraction of resources as persistent materials",
    "imef": "industrial materials emission factor",
    "imti": "industrial materials toxicity index",
    "fipm": "fraction of inputs as persistent materials",
    "amti": "agricultural materials toxicity index",
    "ppgf": "persistent pollution generation factor",
    "pptd": "persistent pollution transmission delay",
    "pcrum": "per capita resource usage multiplier",
    "pop": "population",
    "aiph": "agricultural inputs per hectare",
    "al": "arable land",
    "ppolx": "persistent pollution index",
    "ppgio": "persistent pollution generated by industrial output",
    "ppgao": "persistent pollution generated by agricultural output",
    "ppgr": "persistent pollution generation rate",
    "ahlm": "assimilation half-life multiplier",
    "ahl": "assimilation half-life",
    "ppapr": "persistent pollution appearance rate",
    "ppasr": "persistent pollution assimilation rate",
}


class Pollution(SectorWorld3):
    """World3 Pollution as a SystemDynamicsModel."""

    def __init__(self, set_as_pyworld3=True):
        """Initialize Pollution SystemDynamicsModel object."""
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
    #     """Pollution RHS."""
    #     # Unpack states
    #     ppol = state[0]
    #     ppgr_delay = state[1:4]
    #
    #     # Interpolate exogenous at t=time
    #     pcrum = self.exogenous_timetables["pcrum"].interpolate(time)
    #     pop = self.exogenous_timetables["pop"].interpolate(time)
    #     aiph = self.exogenous_timetables["aiph"].interpolate(time)
    #     al = self.exogenous_timetables["al"].interpolate(time)
    #
    #     # Compute outputs
    #     ppolx = compute_ppolx(ppol, self.constants["ppol70"])
    #     ppgio = compute_ppgio(
    #         self.constants["frpm"],
    #         self.constants["imef"],
    #         self.constants["imti"],
    #         pcrum,
    #         pop,
    #     )
    #     ppgao = compute_ppgao(self.constants["fipm"], self.constants["amti"], aiph, al)
    #     ppgr = compute_ppgr(self.constants["ppgf"], ppgio, ppgao)
    #     ahlm = compute_ahlm(ppolx, self.table_functions["ahlm"])
    #     ahl = compute_ahl(self.constants["ahl70"], ahlm)
    #     ppapr = compute_ppapr(ppgr_delay)
    #     ppasr = compute_ppasr(ppol, ahl)
    #
    #     # Compute rates
    #     ppol_rate = compute_ppol_rate(ppapr, ppasr)
    #     ppgr_delay_rate = compute_ppgr_delay_rate(
    #         ppgr_delay, ppgr, self.constants["pptd"], self.delays["ppgr"]
    #     )
    #
    #     return array(
    #         [ppol_rate, ppgr_delay_rate[0], ppgr_delay_rate[1], ppgr_delay_rate[2]]
    #     )
