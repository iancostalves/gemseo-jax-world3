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
"""World3 model as the merge of all sub-sectors."""
from __future__ import annotations

from jax_sd.system_dynamics_model import merge_systems
from jax_sd.system_dynamics_model import SystemDynamicsModel

from jax_sd.world3.agriculture import Agriculture, tables as agr_tables, constants as agr_constants, initial_state as agr_initial_state
from jax_sd.world3.capital import Capital, tables as cap_tables, constants as cap_constants, initial_state as cap_initial_state
from jax_sd.world3.pollution import Pollution, tables as pol_tables, constants as pol_constants, initial_state as pol_initial_state
from jax_sd.world3.population import Population, tables as pop_tables, constants as pop_constants, initial_state as pop_initial_state
from jax_sd.world3.resource import Resource, tables as res_tables, constants as res_constants, initial_state as res_initial_state

constants = {}
constants.update({
    **agr_constants, **cap_constants, **pol_constants, **pop_constants, **res_constants
})

tables = {}
tables.update({
    **agr_tables, **cap_tables, **pol_tables, **pop_tables, **res_tables
})

initial_state = {}
initial_state.update({
    **agr_initial_state,
    **cap_initial_state,
    **pol_initial_state,
    **pop_initial_state,
    **res_initial_state,
})

initial_guess = {
    'aiph': 5.333333333333333,
    'cmi': 0.406484375,
    'cuf': 0.9831910112359551,
    'dcfs': 3.3545312499999995,
    'frsn': 0.7,
    'fsafc': 0.0009854210744768411,
    'io': 66500000000.0,
    'lmc': 0.9349625,
    'lmf': 1.034195652173913,
    'lmhs': 1.036,
    'ly': 760.0,
    'lymap': 1.0,
    'lymc': 1.2666666666666666,
    'nfc': 0.3941684297907364,
    'pcrum': 0.17664062500000002,
    'pjas': 675000000.0,
    'pjis': 77700000.0,
    'pjss': 139200000.0,
    'sfsn': 1.198046875,
}


class World3(SystemDynamicsModel):
    """World3 model as a SystemDynamicsModel.

    Made from the merge of sectors: Agriculture, Capital, Pollution, Population, and
    Resource.
    """

    def __init__(self):
        """Initialize World3 SystemDynamicsModel object."""
        world3 = merge_systems(
            [Agriculture(), Capital(), Pollution(), Population(), Resource()]
        )
        super().__init__(
            states=world3.states,
            constants=world3.constants,
            exogenous=world3.exogenous,
            delays=world3.delays,
            outputs=world3.outputs,
            names_to_fullnames=world3.names_to_fullnames,
        )
