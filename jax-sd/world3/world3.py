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
"""World3 model as the merge of all sub-sectors."""
from __future__ import annotations

from gemseo_world3.ode.system_dynamics.system_dynamics_model import merge_systems
from gemseo_world3.ode.system_dynamics.system_dynamics_model import SystemDynamicsModel
from gemseo_world3.ode.world3.agriculture import Agriculture
from gemseo_world3.ode.world3.capital import Capital
from gemseo_world3.ode.world3.pollution import Pollution
from gemseo_world3.ode.world3.population import Population
from gemseo_world3.ode.world3.resource import Resource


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
            table_functions=world3.table_functions,
            delays=world3.delays,
            outputs=world3.outputs,
            initial_state=world3.initial_state,
            names_to_fullnames=world3.names_to_fullnames,
            exogenous_timetables=world3.exogenous_timetables,
        )
