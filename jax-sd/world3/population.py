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
"""World3 Population sub-sector."""
from __future__ import annotations

from gemseo_world3.compatibility import arange
from gemseo_world3.compatibility import array
from gemseo_world3.compatibility import divide
from gemseo_world3.compatibility import minimum
from gemseo_world3.compatibility import multiply
from gemseo_world3.ode.system_dynamics.delay import Delay
from gemseo_world3.ode.system_dynamics.table_function import TableFunction
from gemseo_world3.ode.system_dynamics.utils import hard_clip
from gemseo_world3.ode.world3.sectorworld3 import SectorWorld3


class TableM1(TableFunction):
    """TableFunction for M1 variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(20, 81, 10),
            output_data=array([0.0567, 0.0366, 0.0243, 0.0155, 0.0082, 0.0023, 0.001]),
            input_name="le",
            output_name="m1",
            interpolation_kind="linear",
        )


class TableM2(TableFunction):
    """TableFunction for M2 variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(20, 81, 10),
            output_data=array([0.0266, 0.0171, 0.011, 0.0065, 0.004, 0.0016, 0.0008]),
            input_name="le",
            output_name="m2",
            interpolation_kind="linear",
        )


class TableM3(TableFunction):
    """TableFunction for M3 variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(20, 81, 10),
            output_data=array([0.0562, 0.0373, 0.0252, 0.0171, 0.0118, 0.0083, 0.006]),
            input_name="le",
            output_name="m3",
            interpolation_kind="linear",
        )


class TableM4(TableFunction):
    """TableFunction for M4 variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(20, 81, 10),
            output_data=array([0.13, 0.11, 0.09, 0.07, 0.06, 0.05, 0.04]),
            input_name="le",
            output_name="m4",
            interpolation_kind="linear",
        )


class TableLMF(TableFunction):
    """TableFunction for LMF variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 5.1, 1.0),
            output_data=array([0, 1, 1.2, 1.3, 1.35, 1.4]),
            input_name="fr",
            output_name="lmf",
            interpolation_kind="linear",
        )


class TableHSAPC(TableFunction):
    """TableFunction for HSAPC variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 2001, 250),
            output_data=array(
                [0.0, 20.0, 50.0, 95.0, 140.0, 175.0, 200.0, 220.0, 230.0]
            ),
            input_name="sopc",
            output_name="hsapc",
            interpolation_kind="linear",
        )


class TableLMHS1(TableFunction):
    """TableFunction for LMHS1 variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 101, 20),
            output_data=array([1, 1.1, 1.4, 1.6, 1.7, 1.8]),
            input_name="ehspc",
            output_name="lmhs1",
            interpolation_kind="linear",
        )


class TableLMHS2(TableFunction):
    """TableFunction for LMHS2 variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 101, 20),
            output_data=array([1, 1.4, 1.6, 1.8, 1.95, 2.0]),
            input_name="ehspc",
            output_name="lmhs2",
            interpolation_kind="linear",
        )


class TableFPU(TableFunction):
    """TableFunction for FPU variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 16000000000.1, 2000000000.0),
            output_data=array([0, 0.2, 0.4, 0.5, 0.58, 0.65, 0.72, 0.78, 0.8]),
            input_name="pop",
            output_name="fpu",
            interpolation_kind="linear",
        )


class TableCMI(TableFunction):
    """TableFunction for CMI variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 1601, 200),
            output_data=array([0.5, 0.05, -0.1, -0.08, -0.02, 0.05, 0.1, 0.15, 0.2]),
            input_name="iopc",
            output_name="cmi",
            interpolation_kind="linear",
        )


class TableLMP(TableFunction):
    """TableFunction for LMP variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 101, 10),
            output_data=array(
                [1.0, 0.99, 0.97, 0.95, 0.9, 0.85, 0.75, 0.65, 0.55, 0.4, 0.2]
            ),
            input_name="ppolx",
            output_name="lmp",
            interpolation_kind="linear",
        )


class TableFM(TableFunction):
    """TableFunction for FM variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 81, 10),
            output_data=array([0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.05, 1.1]),
            input_name="le",
            output_name="fm",
            interpolation_kind="linear",
        )


class TableCMPLE(TableFunction):
    """TableFunction for CMPLE variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 81, 10),
            output_data=array([3, 2.1, 1.6, 1.4, 1.3, 1.2, 1.1, 1.05, 1.0]),
            input_name="ple",
            output_name="cmple",
            interpolation_kind="linear",
        )


class TableSFSN(TableFunction):
    """TableFunction for SFSN variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 801, 200),
            output_data=array([1.25, 1, 0.9, 0.8, 0.75]),
            input_name="diopc",
            output_name="sfsn",
            interpolation_kind="linear",
        )


class TableFRSN(TableFunction):
    """TableFunction for FRSN variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(-0.2, 0.21, 0.1),
            output_data=array([0.5, 0.6, 0.7, 0.85, 1.0]),
            input_name="fie",
            output_name="frsn",
            interpolation_kind="linear",
        )


class TableFCEV(TableFunction):
    """TableFunction for FCEV variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 3.1, 0.5),
            output_data=array([0.75, 0.85, 0.9, 0.95, 0.98, 0.99, 1]),
            input_name="fcfpc",
            output_name="fcev",
            interpolation_kind="linear",
        )


class TableFSAFC(TableFunction):
    """TableFunction for FSAFC variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 11, 2),
            output_data=array([0, 0.005, 0.015, 0.025, 0.03, 0.035]),
            input_name="nfc",
            output_name="fsafc",
            interpolation_kind="linear",
        )


def compute_pop(p1, p2, p3, p4):
    """Compute function pop variable."""
    pop = p1 + p2 + p3 + p4
    return pop


def compute_mat1(p1, m1):
    """Compute function mat1 variable."""
    mat1 = multiply(p1, divide(1 - m1, 15))
    return mat1


def compute_mat2(p2, m2):
    """Compute function mat2 variable."""
    mat2 = multiply(p2, divide(1 - m2, 30))
    return mat2


def compute_mat3(p3, m3):
    """Compute function mat3 variable."""
    mat3 = multiply(p3, divide(1 - m3, 20))
    return mat3


def compute_d(d1, d2, d3, d4):
    """Compute function d variable."""
    d = d1 + d2 + d3 + d4
    return d


def compute_d1(p1, m1):
    """Compute function d1 variable."""
    d1 = multiply(p1, m1)
    return d1


def compute_d2(p2, m2):
    """Compute function d2 variable."""
    d2 = multiply(p2, m2)
    return d2


def compute_d3(p3, m3):
    """Compute function d3 variable."""
    d3 = multiply(p3, m3)
    return d3


def compute_d4(p4, m4):
    """Compute function d4 variable."""
    d4 = multiply(p4, m4)
    return d4


def compute_cdr(d, pop):
    """Compute function cdr variable."""
    cdr = divide(1000 * d, pop)
    return cdr


def compute_ehspc(hsapc_delay):
    """Compute function ehspc variable."""
    ehspc = hsapc_delay
    return ehspc


def compute_fpu(pop, fpu_table):
    """Compute function fpu variable."""
    fpu = fpu_table.interpolate(pop)
    return fpu


def compute_hsapc(sopc, hsapc_table):
    """Compute function hsapc variable."""
    hsapc = hsapc_table.interpolate(sopc)
    return hsapc


def compute_le(lmf, lmhs, lmp, lmc, len):
    """Compute function le variable."""
    le = multiply(len, multiply(lmf, multiply(lmhs, multiply(lmp, lmc))))
    return le


def compute_lmc(cmi, fpu):
    """Compute function lmc variable."""
    lmc = 1 - multiply(cmi, fpu)
    return lmc


def compute_lmf(fr, lmf_table):
    """Compute function lmf variable."""
    lmf = lmf_table.interpolate(fr)
    return lmf


def compute_lmhs1(ehspc, lmhs1_table):
    """Compute function lmhs1 variable."""
    lmhs1 = lmhs1_table.interpolate(ehspc)
    return lmhs1


def compute_lmhs2(ehspc, lmhs2_table):
    """Compute function lmhs2 variable."""
    lmhs2 = lmhs2_table.interpolate(ehspc)
    return lmhs2


def compute_lmhs(time, lmhs1, lmhs2, iphst):
    """Compute function lmhs variable."""
    lmhs = hard_clip(t=time, t_switch=iphst, f1=lmhs1, f2=lmhs2)
    return lmhs


def compute_lmp(ppolx, lmp_table):
    """Compute function lmp variable."""
    lmp = lmp_table.interpolate(ppolx)
    return lmp


def compute_m1(le, m1_table):
    """Compute function m1 variable."""
    m1 = m1_table.interpolate(le)
    return m1


def compute_m2(le, m2_table):
    """Compute function m2 variable."""
    m2 = m2_table.interpolate(le)
    return m2


def compute_m3(le, m3_table):
    """Compute function m3 variable."""
    m3 = m3_table.interpolate(le)
    return m3


def compute_m4(le, m4_table):
    """Compute function m4 variable."""
    m4 = m4_table.interpolate(le)
    return m4


def compute_b(time, d, p2, tf, rlt, pet):
    """Compute function b variable."""
    b1 = divide(multiply(tf, p2), 2 * rlt)
    b2 = d
    b = hard_clip(t=time, t_switch=pet, f1=b1, f2=b2)
    return b


def compute_aiopc(iopc_delay1):
    """Compute function aiopc variable."""
    aiopc = iopc_delay1
    return aiopc


def compute_cbr(b, pop):
    """Compute function cbr variable."""
    cbr = divide(1000 * b, pop)
    return cbr


def compute_cmi(iopc, cmi_table):
    """Compute function cmi variable."""
    cmi = cmi_table.interpolate(iopc)
    return cmi


def compute_cmple(ple, cmple_table):
    """Compute function cmple variable."""
    cmple = cmple_table.interpolate(ple)
    return cmple


def compute_diopc(iopc_delay3):
    """Compute function diopc variable."""
    diopc = iopc_delay3[-1]
    return diopc


def compute_dtf(dcfs, cmple):
    """Compute function dtf variable."""
    dtf = multiply(dcfs, cmple)
    return dtf


def compute_dcfs(time, frsn, sfsn, dcfsn, zpgt):
    """Compute function dcfs variable."""
    dcfs1 = multiply(dcfsn, multiply(frsn, sfsn))
    dcfs2 = 2.0
    dcfs = hard_clip(t=time, t_switch=zpgt, f1=dcfs1, f2=dcfs2)
    return dcfs


def compute_fcapc(fsafc, sopc):
    """Compute function fcapc variable."""
    fcapc = multiply(fsafc, sopc)
    return fcapc


def compute_fce(time, fcev, fcest):
    """Compute function fce variable."""
    fce1 = fcev
    fce2 = 1.0
    fce = hard_clip(t=time, t_switch=fcest, f1=fce1, f2=fce2)
    return fce


def compute_fcev(fcfpc, fcev_table):
    """Compute function fcev variable."""
    fcev = fcev_table.interpolate(fcfpc)
    return fcev


def compute_fcfpc(fcapc_delay):
    """Compute function fcfpc variable."""
    fcfpc = fcapc_delay[-1]
    return fcfpc


def compute_fie(iopc, aiopc):
    """Compute function fie variable."""
    fie = divide(iopc - aiopc, aiopc)
    return fie


def compute_fm(le, fm_table):
    """Compute function fm variable."""
    fm = fm_table.interpolate(le)
    return fm


def compute_frsn(fie, frsn_table):
    """Compute function frsn variable."""
    frsn = frsn_table.interpolate(fie)
    return frsn


def compute_fsafc(nfc, fsafc_table):
    """Compute function fsafc variable."""
    fsafc = fsafc_table.interpolate(nfc)
    return fsafc


def compute_mtf(fm, mtfn):
    """Compute function mtf variable."""
    mtf = multiply(mtfn, fm)
    return mtf


def compute_nfc(mtf, dtf):
    """Compute function nfc variable."""
    nfc = divide(mtf, dtf) - 1
    return nfc


def compute_ple(le_delay):
    """Compute function ple variable."""
    ple = le_delay[-1]
    return ple


def compute_sfsn(diopc, sfsn_table):
    """Compute function sfsn variable."""
    sfsn = sfsn_table.interpolate(diopc)
    return sfsn


def compute_tf(mtf, fce, dtf):
    """Compute function tf variable."""
    tf = minimum(mtf, multiply(mtf, 1 - fce) + multiply(dtf, fce))
    return tf


def compute_p1_rate(b, d1, mat1):
    """Compute function p1_rate variable."""
    p1_rate = b - d1 - mat1
    return p1_rate


def compute_p2_rate(mat1, d2, mat2):
    """Compute function p2_rate variable."""
    p2_rate = mat1 - d2 - mat2
    return p2_rate


def compute_p3_rate(mat2, d3, mat3):
    """Compute function p3_rate variable."""
    p3_rate = mat2 - d3 - mat3
    return p3_rate


def compute_p4_rate(mat3, d4):
    """Compute function p4_rate variable."""
    p4_rate = mat3 - d4
    return p4_rate


def compute_le_delay_rate(le_delay, le, lpd, le_delay_obj):
    """Compute function le_delay_rate variable."""
    le_delay_rate = le_delay_obj.rhs_as_array(le_delay, le, lpd)
    return le_delay_rate


def compute_iopc_delay3_rate(iopc_delay3, iopc, sad, iopc_delay3_obj):
    """Compute function iopc_delay3_rate variable."""
    iopc_delay3_rate = iopc_delay3_obj.rhs_as_array(iopc_delay3, iopc, sad)
    return iopc_delay3_rate


def compute_iopc_delay1_rate(iopc_delay1, iopc, ieat, iopc_delay1_obj):
    """Compute function iopc_delay1_rate variable."""
    iopc_delay1_rate = iopc_delay1_obj.rhs_as_array(iopc_delay1, iopc, ieat)
    return iopc_delay1_rate


def compute_fcapc_delay_rate(fcapc_delay, fcapc, hsid, fcapc_delay_obj):
    """Compute function fcapc_delay_rate variable."""
    fcapc_delay_rate = fcapc_delay_obj.rhs_as_array(fcapc_delay, fcapc, hsid)
    return fcapc_delay_rate


def compute_hsapc_delay_rate(hsapc_delay, hsapc, hsid, hsapc_delay_obj):
    """Compute function hsapc_delay_rate variable."""
    hsapc_delay_rate = hsapc_delay_obj.rhs_as_array(hsapc_delay, hsapc, hsid)
    return hsapc_delay_rate


states = [
    "p1",
    "p2",
    "p3",
    "p4",
    "le_delay",
    "iopc_delay3",
    "fcapc_delay",
    "hsapc_delay",
    "iopc_delay1",
]
constants = {
    "p1i": 65e7,
    "p2i": 70e7,
    "p3i": 19e7,
    "p4i": 6e7,
    "dcfsn": 4,
    "fcest": 4000,
    "hsid": 20,
    "ieat": 3,
    "len": 28,
    "lpd": 20,
    "mtfn": 12,
    "pet": 4000,
    "rlt": 30,
    "sad": 20,
    "zpgt": 4000,
    "iphst": 1940,
}
exogenous = ["iopc", "ppolx", "sopc", "fr"]
tables = {
    "m1": TableM1(),
    "m2": TableM2(),
    "m3": TableM3(),
    "m4": TableM4(),
    "lmf": TableLMF(),
    "hsapc": TableHSAPC(),
    "lmhs1": TableLMHS1(),
    "lmhs2": TableLMHS2(),
    "fpu": TableFPU(),
    "cmi": TableCMI(),
    "lmp": TableLMP(),
    "fm": TableFM(),
    "cmple": TableCMPLE(),
    "sfsn": TableSFSN(),
    "frsn": TableFRSN(),
    "fcev": TableFCEV(),
    "fsafc": TableFSAFC(),
}
delays = {
    "le_delay": Delay(3, "le", "ple"),
    "iopc_delay3": Delay(3, "iopc", "diopc"),
    "fcapc_delay": Delay(3, "fcapc", "fcfpc"),
    "hsapc_delay": Delay(1, "hsapc", "ehspc"),
    "iopc_delay1": Delay(1, "iopc", "aiopc"),
}
outputs = {
    "p1_rate": compute_p1_rate,
    "p2_rate": compute_p2_rate,
    "p3_rate": compute_p3_rate,
    "p4_rate": compute_p4_rate,
    "le_delay_rate": compute_le_delay_rate,
    "iopc_delay1_rate": compute_iopc_delay1_rate,
    "iopc_delay3_rate": compute_iopc_delay3_rate,
    "fcapc_delay_rate": compute_fcapc_delay_rate,
    "hsapc_delay_rate": compute_hsapc_delay_rate,
    "pop": compute_pop,
    "mat1": compute_mat1,
    "mat2": compute_mat2,
    "mat3": compute_mat3,
    "d": compute_d,
    "d1": compute_d1,
    "d2": compute_d2,
    "d3": compute_d3,
    "d4": compute_d4,
    "cdr": compute_cdr,
    "ehspc": compute_ehspc,
    "fpu": compute_fpu,
    "hsapc": compute_hsapc,
    "le": compute_le,
    "lmc": compute_lmc,
    "lmf": compute_lmf,
    "lmhs1": compute_lmhs1,
    "lmhs2": compute_lmhs2,
    "lmhs": compute_lmhs,
    "lmp": compute_lmp,
    "m1": compute_m1,
    "m2": compute_m2,
    "m3": compute_m3,
    "m4": compute_m4,
    "b": compute_b,
    "aiopc": compute_aiopc,
    "cbr": compute_cbr,
    "cmi": compute_cmi,
    "cmple": compute_cmple,
    "diopc": compute_diopc,
    "dtf": compute_dtf,
    "dcfs": compute_dcfs,
    "fcapc": compute_fcapc,
    "fce": compute_fce,
    "fcev": compute_fcev,
    "fcfpc": compute_fcfpc,
    "fie": compute_fie,
    "fm": compute_fm,
    "frsn": compute_frsn,
    "fsafc": compute_fsafc,
    "mtf": compute_mtf,
    "nfc": compute_nfc,
    "ple": compute_ple,
    "sfsn": compute_sfsn,
    "tf": compute_tf,
}
names_to_fullnames = {
    "p1": "population, ages 0-14",
    "p2": "population, ages 15-44",
    "p3": "population, ages 45-64",
    "p4": "population, ages 65+",
    "le_delay": "le 3rd order delay",
    "iopc_delay1": "iopc 1st order delay",
    "iopc_delay3": "iopc 3rd order delay",
    "fcapc_delay": "fcapc 3rd order delay",
    "hsapc_delay": "hsapc 1st order delay",
    "p1i": "population initial, ages 0-14",
    "p2i": "population initial, ages 15-44",
    "p3i": "population initial, ages 45-64",
    "p4i": "population initial, ages 65+",
    "dcfsn": "desired completed family size normal",
    "fcest": "fertility control effectiveness set time",
    "hsid": "health services impact delay",
    "ieat": "income expectation averaging time",
    "len": "life expectancy normal",
    "lpd": "lifetime perception delay",
    "mtfn": "maximum total fertility normal",
    "pet": "population equilibrium time",
    "rlt": "reproductive lifetime",
    "sad": "social adjustment delay",
    "zpgt": "time when desired family size equals 2 children",
    "iphst": "implementation date of new policy on health service time",
    "iopc": "industrial output per capita",
    "ppolx": "persistent pollution index",
    "sopc": "service output per capita",
    "fr": "food ratio",
    "pop": "population",
    "mat1": "maturation rate, age 14-15",
    "mat2": "maturation rate, age 44-45",
    "mat3": "maturation rate, age 64-65",
    "d": "deaths per year",
    "d1": "deaths per year, ages 0-14",
    "d2": "deaths per year, ages 15-44",
    "d3": "deaths per year, ages 45-64",
    "d4": "deaths per year, ages 65+",
    "cdr": "crude death rate",
    "ehspc": "effective health services per capita",
    "fpu": "fraction of population urban",
    "hsapc": "health services allocations per capita",
    "le": "life expectancy",
    "lmc": "lifetime multiplier from crowding",
    "lmf": "lifetime multiplier from food",
    "lmhs": "lifetime multiplier from health services",
    "lmhs1": "lifetime multiplier from health services before iphst",
    "lmhs2": "lifetime multiplier from health services after iphst",
    "lmp": "lifetime multiplier from persistent pollution",
    "m1": "mortality, ages 0-14",
    "m2": "mortality, ages 15-44",
    "m3": "mortality, ages 45-64",
    "m4": "mortality, ages 65+",
    "b": "births per year",
    "aiopc": "average industrial output per capita",
    "cbr": "crude birth rate",
    "cmi": "crowding multiplier from industrialization",
    "cmple": "compensatory multiplier from perceived life expectancy",
    "diopc": "delayed industrial output per capita",
    "dtf": "desired total fertility",
    "dcfs": "desired completed family size",
    "fcapc": "fertility control allocations per capita",
    "fce": "fertility control effectiveness",
    "fcev": "fertility control effectiveness variable",
    "fcfpc": "fertility control facilities per capita",
    "fie": "family income expectation",
    "fm": "fecundity multiplier",
    "frsn": "family response to social norm",
    "fsafc": "fraction of services allocated to fertility control",
    "mtf": "maximum total fertility",
    "nfc": "need for fertility control",
    "ple": "perceived life expectancy",
    "sfsn": "social family size norm",
    "tf": "total fertility",
}


class Population(SectorWorld3):
    """World3 Population as a SystemDynamicsModel."""

    def __init__(self, set_as_pyworld3=True):
        """Initialize Population SystemDynamicsModel object."""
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
