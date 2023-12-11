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
"""World3 Capital sub-sector."""
from __future__ import annotations

from gemseo_world3.compatibility import arange
from gemseo_world3.compatibility import array
from gemseo_world3.compatibility import divide
from gemseo_world3.compatibility import multiply
from gemseo_world3.ode.system_dynamics.delay import Delay
from gemseo_world3.ode.system_dynamics.table_function import TableFunction
from gemseo_world3.ode.system_dynamics.utils import hard_clip
from gemseo_world3.ode.world3.sectorworld3 import SectorWorld3


class TableFIOACV(TableFunction):
    """TableFunction for FIOACV variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 2.1, 0.2),
            output_data=array(
                [0.3, 0.32, 0.34, 0.36, 0.38, 0.43, 0.73, 0.77, 0.81, 0.82, 0.83]
            ),
            input_name="iopc/iopcd",
            output_name="fioacv",
            interpolation_kind="linear",
        )


class TableISOPC(TableFunction):
    """TableFunction for ISOPC variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 1601, 200),
            output_data=array(
                [40, 300.0, 640.0, 1000.0, 1220.0, 1450.0, 1650.0, 1800.0, 2000.0]
            ),
            input_name="iopc",
            output_name="isopc",
            interpolation_kind="linear",
        )


class TableFIOAS(TableFunction):
    """TableFunction for FIOAS variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 0.5, 1.0, 1.5, 2.0]),
            output_data=array([0.3, 0.2, 0.1, 0.05, 0.0]),
            input_name="sopc/isopc",
            output_name="fioas",
            interpolation_kind="linear",
        )


class TableJPICU(TableFunction):
    """TableFunction for JPICU variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(50, 801, 150),
            output_data=array([0.00037, 0.00018, 0.00012, 9e-05, 7e-05, 6e-05]),
            input_name="iopc",
            output_name="jpicu",
            interpolation_kind="linear",
        )


class TableJPSCU(TableFunction):
    """TableFunction for JPSCU variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(50, 801, 150),
            output_data=array([0.0011, 0.0006, 0.00035, 0.0002, 0.00015, 0.00015]),
            input_name="sopc",
            output_name="jpscu",
            interpolation_kind="linear",
        )


class TableJPH(TableFunction):
    """TableFunction for JPH variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(2, 31, 4),
            output_data=array([2.0, 0.5, 0.4, 0.3, 0.27, 0.24, 0.2, 0.2]),
            input_name="aiph",
            output_name="jph",
            interpolation_kind="linear",
        )


class TableCUF(TableFunction):
    """TableFunction for CUF variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(1, 12, 2),
            output_data=array([1.0, 0.9, 0.7, 0.3, 0.1, 0.1]),
            input_name="lufd",
            output_name="cuf",
            interpolation_kind="linear",
        )


def compute_io(ic, fcaor, cuf, icor):
    """Compute function io variable."""
    io = divide(multiply(1 - fcaor, multiply(ic, cuf)), icor)
    return io


def compute_icdr(ic, alic):
    """Compute function icdr variable."""
    icdr = divide(ic, alic)
    return icdr


def compute_icir(io, fioai):
    """Compute function icir variable."""
    icir = multiply(io, fioai)
    return icir


def compute_iopc(io, pop):
    """Compute function iopc variable."""
    iopc = divide(io, pop)
    return iopc


def compute_fioac(time, fioacv, fioacc, iet):
    """Compute function fioac variable."""
    fioac = hard_clip(t=time, t_switch=iet, f1=fioacc, f2=fioacv)
    return fioac


def compute_fioacv(iopc, iopcd, fioacv_table):
    """Compute function fioacv variable."""
    fioacv = fioacv_table.interpolate(divide(iopc, iopcd))
    return fioacv


def compute_fioai(fioaa, fioas, fioac):
    """Compute function fioai variable."""
    fioai = 1 - fioaa - fioas - fioac
    return fioai


def compute_so(sc, cuf, scor):
    """Compute function so variable."""
    so = divide(multiply(sc, cuf), scor)
    return so


def compute_scdr(sc, alsc):
    """Compute function scdr variable."""
    scdr = divide(sc, alsc)
    return scdr


def compute_scir(io, fioas):
    """Compute function scir variable."""
    scir = multiply(io, fioas)
    return scir


def compute_sopc(so, pop):
    """Compute function sopc variable."""
    sopc = divide(so, pop)
    return sopc


def compute_isopc(iopc, isopc_table):
    """Compute function isopc variable."""
    isopc = isopc_table.interpolate(iopc)
    return isopc


def compute_fioas(sopc, isopc, fioas_table):
    """Compute function fioas variable."""
    fioas = fioas_table.interpolate(divide(sopc, isopc))
    return fioas


def compute_j(pjis, pjas, pjss):
    """Compute function j variable."""
    j = pjss + pjas + pjis
    return j


def compute_jph(aiph, jph_table):
    """Compute function jph variable."""
    jph = jph_table.interpolate(aiph)
    return jph


def compute_jpicu(iopc, jpicu_table):
    """Compute function jpicu variable."""
    jpicu = jpicu_table.interpolate(iopc)
    return jpicu


def compute_jpscu(sopc, jpscu_table):
    """Compute function jpscu variable."""
    jpscu = jpscu_table.interpolate(sopc)
    return jpscu


def compute_lf(p2, p3, lfpf):
    """Compute function lf variable."""
    lf = multiply(lfpf, p2 + p3)
    return lf


def compute_cuf(lufd, cuf_table):
    """Compute function cuf variable."""
    cuf = cuf_table.interpolate(lufd)
    return cuf


def compute_luf(j, lf):
    """Compute function luf variable."""
    luf = divide(j, lf)
    return luf


def compute_lufd(luf_delay):
    """Compute function lufd variable."""
    lufd = luf_delay
    return lufd


def compute_pjas(jph, al):
    """Compute function pjas variable."""
    pjas = multiply(jph, al)
    return pjas


def compute_pjis(ic, jpicu):
    """Compute function pjis variable."""
    pjis = multiply(ic, jpicu)
    return pjis


def compute_pjss(sc, jpscu):
    """Compute function pjss variable."""
    pjss = multiply(sc, jpscu)
    return pjss


def compute_ic_rate(icir, icdr):
    """Compute function ic_rate variable."""
    ic_rate = icir - icdr
    return ic_rate


def compute_sc_rate(scir, scdr):
    """Compute function sc_rate variable."""
    sc_rate = scir - scdr
    return sc_rate


def compute_luf_delay_rate(luf_delay, luf, lufdt, luf_delay_obj):
    """Compute function luf_delay_rate variable."""
    luf_delay_rate = luf_delay_obj.rhs_as_array(luf_delay, luf, lufdt)
    return luf_delay_rate


states = ["ic", "sc", "luf_delay"]
constants = {
    "ici": 2.1e11,
    "sci": 1.44e11,
    "iet": 4000.0,
    "iopcd": 400.0,
    "lfpf": 0.75,
    "lufdt": 2.0,
    "icor": 3.0,
    "scor": 1.0,
    "alic": 14.0,
    "alsc": 20.0,
    "fioacc": 0.43,
}
exogenous = ["aiph", "al", "pop", "p2", "p3", "fcaor", "fioaa"]
tables = {
    "fioacv": TableFIOACV(),
    "isopc": TableISOPC(),
    "fioas": TableFIOAS(),
    "jpicu": TableJPICU(),
    "jpscu": TableJPSCU(),
    "jph": TableJPH(),
    "cuf": TableCUF(),
}
delays = {"luf_delay": Delay(1, "luf", "lufd")}
outputs = {
    "io": compute_io,
    "icdr": compute_icdr,
    "icir": compute_icir,
    "iopc": compute_iopc,
    "fioac": compute_fioac,
    "fioacv": compute_fioacv,
    "fioai": compute_fioai,
    "so": compute_so,
    "scdr": compute_scdr,
    "scir": compute_scir,
    "sopc": compute_sopc,
    "isopc": compute_isopc,
    "fioas": compute_fioas,
    "j": compute_j,
    "jph": compute_jph,
    "jpicu": compute_jpicu,
    "jpscu": compute_jpscu,
    "lf": compute_lf,
    "cuf": compute_cuf,
    "luf": compute_luf,
    "lufd": compute_lufd,
    "pjas": compute_pjas,
    "pjis": compute_pjis,
    "pjss": compute_pjss,
    "ic_rate": compute_ic_rate,
    "sc_rate": compute_sc_rate,
    "luf_delay_rate": compute_luf_delay_rate,
}
names_to_fullnames = {
    "ic": "industrial capital",
    "sc": "social capital",
    "luf_delay": "luf 1st order delay",
    "ici": "industrial capital initial",
    "sci": "social capital initial",
    "iet": "industrial equilibrium time",
    "iopcd": "industrial output per capita desired",
    "lfpf": "labor force participation fraction",
    "lufdt": "labor utilization fraction delay time",
    "icor": "industrial capital-output ratio",
    "scor": "service capital-output ratio",
    "alic": "average lifetime of industrial capital",
    "alsc": "average lifetime of service capital",
    "fioacc": "fraction of industrial output allocated to consumption constant",
    "aiph": "agricultural inputs per hectare",
    "al": "arable land",
    "pop": "population",
    "p2": "population, ages 15-44",
    "p3": "population, ages 45-64",
    "fcaor": "fraction of capital allocated to obtaining resources",
    "fioaa": "fraction of industrial output allocated to agriculture",
    "io": "industrial output",
    "icdr": "industrial capital depreciation rate",
    "icir": "industrial capital investment rate",
    "iopc": "industrial output per capita",
    "fioac": "fraction of industrial output allocated to consumption",
    "fioacv": "fraction of industrial output allocated to consumption variable",
    "fioai": "fraction of industrial output allocated to industry",
    "so": "service output",
    "scdr": "service capital depreciation rate",
    "scir": "service capital investment rate",
    "sopc": "service output per capita",
    "isopc": "indicated service output per capita",
    "fioas": "fraction of industrial output allocated to services",
    "j": "jobs",
    "jph": "jobs per hectare",
    "jpicu": "jobs per industrial capital unit",
    "jpscu": "jobs per service capital unit",
    "lf": "labor force",
    "cuf": "capital utilization fraction",
    "luf": "labor utilization fraction",
    "lufd": "labor utilization fraction delayed",
    "pjas": "potential jobs in agricultural sector",
    "pjis": "potential jobs in industrial sector",
    "pjss": "potential jobs in service sector",
}


class Capital(SectorWorld3):
    """World3 Capital as a SystemDynamicsModel."""

    def __init__(self, set_as_pyworld3=True):
        """Initialize Capital SystemDynamicsModel object."""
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
