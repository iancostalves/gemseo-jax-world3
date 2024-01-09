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
"""World3 Agriculture sub-sector."""
from __future__ import annotations

from gemseo_world3.compatibility import arange
from gemseo_world3.compatibility import array
from gemseo_world3.compatibility import divide
from gemseo_world3.compatibility import maximum
from gemseo_world3.compatibility import multiply
from gemseo_world3.ode.system_dynamics.delay import Delay
from gemseo_world3.ode.system_dynamics.table_function import TableFunction
from gemseo_world3.ode.world3.sectorworld3 import SectorWorld3


class TableIFPC(TableFunction):
    """TableFunction for IFPC variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 1601, 200),
            output_data=array(
                [
                    230.0,
                    480.0,
                    690.0,
                    850.0,
                    970.0,
                    1070.0,
                    1150.0,
                    1210.0,
                    1250.0,
                ]
            ),
            input_name="iopc",
            output_name="ifpc",
            interpolation_kind="linear",
        )


class TableFIOAA(TableFunction):
    """TableFunction for FIOAA variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]),
            output_data=array([0.4, 0.2, 0.1, 0.025, 0.0, 0.0]),
            input_name="fpc/ifpc",
            output_name="fioaa",
            interpolation_kind="linear",
        )


class TableDCPH(TableFunction):
    """TableFunction for DCPH variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
            output_data=array(
                [
                    100000.0,
                    7400.0,
                    5200.0,
                    3500.0,
                    2400.0,
                    1500.0,
                    750.0,
                    300.0,
                    150.0,
                    75.0,
                    50.0,
                ]
            ),
            input_name="pal",
            output_name="dcph",
            interpolation_kind="linear",
        )


class TableLYMC(TableFunction):
    """TableFunction for LYMC variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 1001, 40),
            output_data=array(
                [
                    1.0,
                    3.0,
                    3.8,
                    4.4,
                    4.9,
                    5.4,
                    5.7,
                    6.0,
                    6.3,
                    6.6,
                    6.9,
                    7.2,
                    7.4,
                    7.6,
                    7.8,
                    8,
                    8.2,
                    8.4,
                    8.6,
                    8.8,
                    9,
                    9.2,
                    9.4,
                    9.6,
                    9.8,
                    10.0,
                ]
            ),
            input_name="aiph",
            output_name="lymc",
            interpolation_kind="linear",
        )


class TableLYMAP(TableFunction):
    """TableFunction for LYMAP variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 10.0, 20.0, 30.0]),
            output_data=array([1.0, 1.0, 0.7, 0.4]),
            input_name="io/io70",
            output_name="lymap",
            interpolation_kind="linear",
        )


class TableFIALD(TableFunction):
    """TableFunction for FIALD variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]),
            output_data=array([0.0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0]),
            input_name="mpld/mpai",
            output_name="fiald",
            interpolation_kind="linear",
        )


class TableMLYMC(TableFunction):
    """TableFunction for MLYMC variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 601, 40),
            output_data=array(
                [
                    0.075,
                    0.03,
                    0.015,
                    0.011,
                    0.009,
                    0.008,
                    0.007,
                    0.006,
                    0.005,
                    0.005,
                    0.005,
                    0.005,
                    0.005,
                    0.005,
                    0.005,
                    0.005,
                ]
            ),
            input_name="aiph",
            output_name="mlymc",
            interpolation_kind="linear",
        )


class TableLLMY(TableFunction):
    """TableFunction for LLMY variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
            output_data=array(
                [1.2, 1.0, 0.63, 0.36, 0.16, 0.055, 0.04, 0.025, 0.015, 0.01]
            ),
            input_name="ly/ilf",
            output_name="llmy",
            interpolation_kind="linear",
        )


class TableUILPC(TableFunction):
    """TableFunction for UILPC variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=arange(0, 1601, 200),
            output_data=array(
                [0.005, 0.008, 0.015, 0.025, 0.04, 0.055, 0.07, 0.08, 0.09]
            ),
            input_name="iopc",
            output_name="uilpc",
            interpolation_kind="linear",
        )


class TableLFDR(TableFunction):
    """TableFunction for LFDR variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 10.0, 20.0, 30.0]),
            output_data=array([0, 0.1, 0.3, 0.5]),
            input_name="ppolx",
            output_name="lfdr",
            interpolation_kind="linear",
        )


class TableLFRT(TableFunction):
    """TableFunction for LFRT variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 0.02, 0.04, 0.06, 0.08, 0.1]),
            output_data=array([20.0, 13.0, 8.0, 4.0, 2.0, 2.0]),
            input_name="falm",
            output_name="lfrt",
            interpolation_kind="linear",
        )


class TableFALM(TableFunction):
    """TableFunction for FALM variable."""

    def __init__(self):
        """Initialize TableFunction."""
        super().__init__(
            input_data=array([0.0, 1.0, 2.0, 3.0, 4.0]),
            output_data=array([0.0, 0.04, 0.07, 0.09, 0.1]),
            input_name="pfr",
            output_name="falm",
            interpolation_kind="linear",
        )


def compute_al_rate(ldr, ler, lrui):
    """Compute function al_rate variable."""
    al_rate = ldr - ler - lrui
    return al_rate


def compute_pal_rate(ldr):
    """Compute function pal_rate variable."""
    pal_rate = -ldr
    return pal_rate


def compute_uil_rate(lrui):
    """Compute function uil_rate variable."""
    uil_rate = lrui
    return uil_rate


def compute_lfert_rate(lfr, lfd):
    """Compute function lfert_rate variable."""
    lfert_rate = lfr - lfd
    return lfert_rate


def compute_cai_delay_rate(cai_delay, cai, alai, cai_delay_obj):
    """Compute function cai_delay_rate variable."""
    cai_delay_rate = cai_delay_obj.rhs_as_array(cai_delay, cai, alai)
    return cai_delay_rate


def compute_fr_delay_rate(fr_delay, fr, fspd, fr_delay_obj):
    """Compute function fr_delay_rate variable."""
    fr_delay_rate = fr_delay_obj.rhs_as_array(fr_delay, fr, fspd)
    return fr_delay_rate


def compute_lfc(al, palt):
    """Compute function lfc variable."""
    lfc = divide(al, palt)
    return lfc


def compute_f(ly, al, lfh, pl):
    """Compute function f variable."""
    f = multiply(1 - pl, multiply(lfh, multiply(ly, al)))
    return f


def compute_fpc(f, pop):
    """Compute function fpc variable."""
    fpc = divide(f, pop)
    return fpc


def compute_ifpc(iopc, ifpc_table):
    """Compute function ifpc variable."""
    ifpc = ifpc_table.interpolate(iopc)
    return ifpc


def compute_fioaa(fpc, ifpc, fioaa_table):
    """Compute function fioaa variable."""
    fioaa = fioaa_table.interpolate(divide(fpc, ifpc))
    return fioaa


def compute_tai(io, fioaa):
    """Compute function tai variable."""
    tai = multiply(fioaa, io)
    return tai


def compute_dcph(pal, palt, dcph_table):
    """Compute function dcph variable."""
    dcph = dcph_table.interpolate(divide(pal, palt))
    return dcph


def compute_mlymc(aiph, mlymc_table):
    """Compute function mlymc variable."""
    mlymc = mlymc_table.interpolate(aiph)
    return mlymc


def compute_mpai(ly, mlymc, lymc, alai):
    """Compute function mpai variable."""
    mpai = divide(multiply(alai, multiply(ly, mlymc)), lymc)
    return mpai


def compute_mpld(ly, dcph, sd):
    """Compute function mpld variable."""
    mpld = divide(ly, multiply(dcph, sd))
    return mpld


def compute_fiald(mpld, mpai, fiald_table):
    """Compute function fiald variable."""
    fiald = fiald_table.interpolate(divide(mpld, mpai))
    return fiald


def compute_ldr(tai, fiald, dcph):
    """Compute function ldr variable."""
    ldr = divide(multiply(tai, fiald), dcph)
    return ldr


def compute_cai(tai, fiald):
    """Compute function cai variable."""
    cai = multiply(tai, 1 - fiald)
    return cai


def compute_ai(cai_delay):
    """Compute function ai variable."""
    ai = cai_delay
    return ai


def compute_pfr(fr_delay):
    """Compute function pfr variable."""
    pfr = fr_delay
    return pfr


def compute_falm(pfr, falm_table):
    """Compute function falm variable."""
    falm = falm_table.interpolate(pfr)
    return falm


def compute_fr(fpc, sfpc):
    """Compute function fr variable."""
    fr = divide(fpc, sfpc)
    return fr


def compute_aiph(ai, falm, al):
    """Compute function aiph variable."""
    aiph = ai * (1 - falm) / al
    return aiph


def compute_lymc(aiph, lymc_table):
    """Compute function lymc variable."""
    lymc = lymc_table.interpolate(aiph)
    return lymc


def compute_lfdr(ppolx, lfdr_table):
    """Compute function lfdr variable."""
    lfdr = lfdr_table.interpolate(ppolx)
    return lfdr


def compute_lfd(lfert, lfdr):
    """Compute function lfd variable."""
    lfd = multiply(lfdr, lfert)
    return lfd


def compute_ly(lfert, lymc, lymap, lyf):
    """Compute function ly variable."""
    ly = multiply(lyf, multiply(lfert, multiply(lymc, lymap)))
    return ly


def compute_all(llmy, alln):
    """Compute function all variable."""
    all = multiply(alln, llmy)
    return all


def compute_ler(al, all):
    """Compute function ler variable."""
    ler = divide(al, all)
    return ler


def compute_uilpc(iopc, uilpc_table):
    """Compute function uilpc variable."""
    uilpc = uilpc_table.interpolate(iopc)
    return uilpc


def compute_uilr(uilpc, pop):
    """Compute function uilr variable."""
    uilr = multiply(pop, uilpc)
    return uilr


def compute_lrui(uilr, uil, uildt):
    """Compute function lrui variable."""
    lrui = maximum(0, divide(uilr - uil, uildt))
    return lrui


def compute_lfr(lfert, lfrt, ilf):
    """Compute function lfr variable."""
    lfr = divide(ilf - lfert, lfrt)
    return lfr


def compute_lfrt(falm, lfrt_table):
    """Compute function lfrt variable."""
    lfrt = lfrt_table.interpolate(falm)
    return lfrt


def compute_lymap(io, io70, lymap_table):
    """Compute function lymap variable."""
    lymap = lymap_table.interpolate(io / io70)
    return lymap


def compute_llmy(ly, ilf, llmy_table):
    """Compute function llmy variable."""
    llmy = llmy_table.interpolate(divide(ly, ilf))
    return llmy


states = ["al", "pal", "uil", "lfert", "cai_delay", "fr_delay"]
constants = {
    "ali": 0.9e9,
    "pali": 2.3e9,
    "uili": 8.2e6,
    "lferti": 600.0,
    "lfh": 0.7,
    "palt": 3.2e9,
    "pl": 0.1,
    "alai": 2.0,
    "io70": 7.9e11,
    "lyf": 1.0,
    "sd": 0.07,
    "alln": 6000.0,
    "uildt": 10.0,
    "ilf": 600.0,
    "fspd": 2.0,
    "sfpc": 230.0,
}
exogenous = ["pop", "io", "iopc", "ppolx"]
tables = {
    "ifpc": TableIFPC(),
    "fioaa": TableFIOAA(),
    "dcph": TableDCPH(),
    "lymc": TableLYMC(),
    "lymap": TableLYMAP(),
    "fiald": TableFIALD(),
    "mlymc": TableMLYMC(),
    "llmy": TableLLMY(),
    "uilpc": TableUILPC(),
    "lfdr": TableLFDR(),
    "lfrt": TableLFRT(),
    "falm": TableFALM(),
}
delays = {"cai_delay": Delay(1, "cai", "ai"), "fr_delay": Delay(1, "fr", "pfr")}
outputs = {
    "lfc": compute_lfc,
    "f": compute_f,
    "fpc": compute_fpc,
    "ifpc": compute_ifpc,
    "fioaa": compute_fioaa,
    "tai": compute_tai,
    "dcph": compute_dcph,
    "mlymc": compute_mlymc,
    "mpai": compute_mpai,
    "mpld": compute_mpld,
    "fiald": compute_fiald,
    "ldr": compute_ldr,
    "cai": compute_cai,
    "ai": compute_ai,
    "pfr": compute_pfr,
    "falm": compute_falm,
    "fr": compute_fr,
    "aiph": compute_aiph,
    "lymc": compute_lymc,
    "lfdr": compute_lfdr,
    "lfd": compute_lfd,
    "ly": compute_ly,
    "all": compute_all,
    "ler": compute_ler,
    "uilpc": compute_uilpc,
    "uilr": compute_uilr,
    "lrui": compute_lrui,
    "lfr": compute_lfr,
    "lfrt": compute_lfrt,
    "lymap": compute_lymap,
    "llmy": compute_llmy,
    "al_rate": compute_al_rate,
    "pal_rate": compute_pal_rate,
    "uil_rate": compute_uil_rate,
    "lfert_rate": compute_lfert_rate,
    "cai_delay_rate": compute_cai_delay_rate,
    "fr_delay_rate": compute_fr_delay_rate,
}
names_to_fullnames = {
    "al": "arable land",
    "pal": "potentially arable land",
    "uil": "urban-industrial land",
    "lfert": "land fertility",
    "cai_delay": "cai 1st order delay",
    "fr_delay": "fr 1st order delay",
    "pop": "population",
    "io": "industrial output",
    "iopc": "industrial output per capita",
    "ppolx": "persistent pollution index",
    "ali": "arable land initial",
    "pali": "potentially arable land initial",
    "uili": "urban-industrial land initial",
    "lferti": "land fertility initial",
    "lfh": "land fraction harvested",
    "palt": "potentially arable land total",
    "pl": "processing loss",
    "alai": "average lifetime of agricultural inputs",
    "io70": "industrial output in 1970",
    "lyf": "land yield factor",
    "sd": "social discount",
    "alln": "average life of land normal",
    "uildt": "urban-industrial land development time",
    "ilf": "inherent land fertility",
    "fspd": "food shortage perception delay",
    "sfpc": "subsistance food per capita",
    "ifpc": "indicated food per capita",
    "fioaa": "fraction of industrial output allocated to agriculture",
    "dcph": "development cost per hectare",
    "lymc": "land yield multiplier from capital",
    "lymap": "land yield multiplier from air pollution",
    "fiald": "fraction of inputs allocated to land development",
    "mlymc": "marginal land yield multiplier from capital",
    "llmy": "land life multiplier from yield",
    "uilpc": "urban-industrial land per capita",
    "lfdr": "land fertility degradation rate",
    "lfrt": "land fertility regeneration time",
    "falm": "fraction of inputs allocated to land maintenance",
    "lfc": "land fraction cultivated",
    "f": "food",
    "fpc": "food per capita",
    "tai": "total agricultural investment",
    "mpai": "marginal productivity of agricultural inputs",
    "mpld": "marginal productivity of land development",
    "ldr": "land development rate",
    "cai": "current agricultural inputs",
    "ai": "agricultural inputs",
    "pfr": "perceived food ratio",
    "fr": "food ratio",
    "aiph": "agricultural inputs per hectare",
    "lfd": "land fertility degradation",
    "ly": "land yield",
    "all": "average life of land",
    "ler": "land erosion rate",
    "uilr": "urban-industrial land required",
    "lrui": "land removal for urban-industrial use",
    "lfr": "land fertility regeneration",
}


class Agriculture(SectorWorld3):
    """World3 Pollution as a SystemDynamicsModel."""

    def __init__(self, set_as_pyworld3=True):
        """Initialize Agriculture SystemDynamicsModel object."""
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
        # self.initial_state["cai_delay"] = array([5e9])
        # self.initial_state["fr_delay"] = array([1])

    # def rhs_as_array(self, time, state):
    #     """Agriculture RHS."""
    #     # Unpack states
    #     al = state[0]
    #     pal = state[1]
    #     uil = state[2]
    #     lfert = state[3]
    #     cai_delay = state[4]
    #     fr_delay = state[5]
    #
    #     # Interpolate exogenous at t=time
    #     pop = self.exogenous_timetables["pop"].interpolate(time)
    #     io = self.exogenous_timetables["io"].interpolate(time)
    #     iopc = self.exogenous_timetables["iopc"].interpolate(time)
    #     ppolx = self.exogenous_timetables["ppolx"].interpolate(time)
    #
    #     # Compute outputs (explicit each computation graph)
    #
    #     # cultivated land
    #     # lfc = compute_lfc(al, self.constants["palt"])
    #
    #     # delays (agricultural inputs and perceived food ratio)
    #     ai = compute_ai(cai_delay)
    #     pfr = compute_pfr(fr_delay)
    #     print("pfr:", pfr)
    #     falm = compute_falm(pfr, self.table_functions["falm"])
    #     aiph = compute_aiph(ai, falm, al)
    #     lymc = compute_lymc(aiph, self.table_functions["lymc"])
    #     mlymc = compute_mlymc(aiph, self.table_functions["mlymc"])
    #
    #     # urban-industrial land (from capital and population)
    #     uilpc = compute_uilpc(iopc, self.table_functions["uilpc"])
    #     uilr = compute_uilr(uilpc, pop)
    #     lrui = compute_lrui(uilr, uil, self.constants["uildt"])
    #     uil_rate = compute_uil_rate(lrui)
    #
    #     # land-yield from capital
    #     lymap = compute_lymap(io, self.table_functions["lymap"])
    #     ly = compute_ly(lfert, lymc, lymap, self.constants["lyf"])
    #     llmy = compute_llmy(ly, self.constants["ilf"], self.table_functions["llmy"])
    #
    #     # food production
    #     f = compute_f(ly, al, self.constants["lfh"], self.constants["pl"])
    #     fpc = compute_fpc(f, pop)
    #     fr = compute_fr(fpc, self.constants["sfpc"])
    #     print("fr:", fr)
    #     print("fr - pfr:", fr - pfr)
    #     ifpc = compute_ifpc(iopc, self.table_functions["ifpc"])
    #     fioaa = compute_fioaa(fpc, ifpc, self.table_functions["fioaa"])
    #     tai = compute_tai(io, fioaa)
    #
    #     # land development
    #     dcph = compute_dcph(pal, self.constants["palt"], self.table_functions["dcph"])
    #     mpld = compute_mpld(ly, dcph, self.constants["sd"])
    #     mpai = compute_mpai(ly, mlymc, lymc, self.constants["alai"])
    #     fiald = compute_fiald(mpld, mpai, self.table_functions["fiald"])
    #     ldr = compute_ldr(tai, fiald, dcph)
    #     cai = compute_cai(tai, fiald)
    #
    #     # fertility degradation
    #     lfdr = compute_lfdr(ppolx, self.table_functions["lfdr"])
    #     lfd = compute_lfd(lfert, lfdr)
    #     all_var = compute_all(llmy, self.constants["alln"])
    #     ler = compute_ler(al, all_var)
    #     lfrt = compute_lfrt(falm, self.table_functions["lfrt"])
    #     lfr = compute_lfr(lfert, lfrt, self.constants["ilf"])
    #
    #     # state rates
    #     al_rate = compute_al_rate(ldr, ler, lrui)
    #     pal_rate = compute_pal_rate(ldr)
    #     lfert_rate = compute_lfert_rate(lfr, lfd)
    #     cai_delay_rate = compute_cai_delay_rate(
    #         cai_delay, cai, self.constants["alai"], self.delays["ai"]
    #     )
    #     fr_delay_rate = compute_fr_delay_rate(
    #         fr_delay, fr, self.constants["fspd"], self.delays["pfr"]
    #     )
    #
    #     return array(
    #         [al_rate, pal_rate, uil_rate, lfert_rate, cai_delay_rate, fr_delay_rate]
    #     )
