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
"""World-C model integrating World3 with DICE climate components."""
from __future__ import annotations

from jax.numpy import array

from jax_sd.system_dynamics_model import merge_systems
from jax_sd.system_dynamics_model import SystemDynamicsModel

from jax_sd.world3.world3 import tables as w3_tables, initial_guess as w3_initial_guess, initial_state as w3_initial_state
from jax_sd.world3.agriculture import Agriculture, constants as agr_constants
from jax_sd.world3.population import Population, constants as pop_constants
from jax_sd.world3.resource import Resource, constants as res_constants

from jax_sd.world_c.capital_c import ClimateCapital, constants as cap_constants
from jax_sd.world_c.pollution_c import ClimatePollution, constants as pol_constants

from jax_sd.world_c.emissions import Emissions, constants as emi_constants
from jax_sd.world_c.ghg_forcing import GHGForcing, constants as frc_constants
from jax_sd.world_c.temperature import Temperature, constants as tmp_constants

constants = {}
constants.update({
    **agr_constants,
    **cap_constants,
    **pol_constants,
    **pop_constants,
    **res_constants,
    **emi_constants,
    **frc_constants,
    **tmp_constants,
})

tables = w3_tables

# values from state values in a world3 simulation at year 2020
initial_state = {
    "al": 2.36658339e+09,
    "pal": 6.65539806e+08,
    "uil": 89181618.74126764,
    "lfert": 504.74089743,
    "cai_delay": 3.14941178e+11,
    "fr_delay": 2.13812981,
    "ic": 9.71970187e+12,
    "sc": 4.34128969e+12,
    "luf_delay": 0.72184697,
    "ppol": 1.04849292e+09,
    "ppgr_delay": array([5.83329867e+08, 5.14141768e+08, 4.34122055e+08]),
    "p1": 1.92874443e+09,
    "p2": 2.8714196e+09,
    "p3": 1.29144852e+09,
    "p4": 8.15824912e+08,
    "le_delay": array([59.79814707, 57.36187812, 54.81265931]),
    "iopc_delay3": array([382.69105123, 370.63344194, 346.72634954]),
    "fcapc_delay": array([5.56080949, 4.24772351, 3.25423815]),
    "hsapc_delay": 55.58011807,
    "iopc_delay1": 384.02229607,
    "nr": 3.95189948e+11,
}
initial_state.update({
    "cum_emissions": 633.54,
    "reservoir": array([150.09, 102.70, 39.53, 6.19]),
    "box_temperature": array([0.148, 1.099]),
})

state_sizes = {
    "al": 1,
    "pal": 1,
    "uil": 1,
    "lfert": 1,
    "cai_delay": 1,
    "fr_delay": 1,
    "ic": 1,
    "sc": 1,
    "luf_delay": 1,
    "ppol": 1,
    "ppgr_delay": 3,
    "p1": 1,
    "p2": 1,
    "p3": 1,
    "p4": 1,
    "le_delay": 3,
    "iopc_delay3": 3,
    "fcapc_delay": 3,
    "hsapc_delay": 1,
    "iopc_delay1": 1,
    "nr": 1,
    "cum_emissions": 1,
    "reservoir": 4,
    "box_temperature": 2,
}


class WorldC(SystemDynamicsModel):
    """World-C model as a SystemDynamicsModel.

    Made from the merge of World3 sectors (Agriculture, Capital, Pollution, Population, 
    Resource) enhanced with DICE climate sectors (Emissions, GHGForcing, Temperature).
    """

    def __init__(self):
        """Initialize World-C SystemDynamicsModel object."""
        world_c = merge_systems([
            Agriculture(),
            ClimateCapital(),
            ClimatePollution(),
            Population(),
            Resource(),
            Emissions(),
            GHGForcing(),
            Temperature(),
        ])
        super().__init__(
            states=world_c.states,
            constants=world_c.constants,
            exogenous=world_c.exogenous,
            delays=world_c.delays,
            outputs=world_c.outputs,
            names_to_fullnames=world_c.names_to_fullnames,
            state_sizes=state_sizes,
        )
