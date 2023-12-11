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
"""Useful functionalities when dealing with SystemDynamics."""
from __future__ import annotations

from gemseo_world3.compatibility import divide
from gemseo_world3.compatibility import exp
from gemseo_world3.compatibility import where


def sigmoid_function(x):
    """Pure sigmoid function."""
    return divide(exp(x), 1 + exp(x))


def sigmoid_clip(t, t_switch, f1, f2, rate_switch):
    """Smooth clip based on sigmoid function."""
    return f1 + (f2 - f1) * sigmoid_function(rate_switch * (t - t_switch))


def hard_clip(t, t_switch, f1, f2):
    """Hard clip."""
    return where(t <= t_switch, f1, f2)
