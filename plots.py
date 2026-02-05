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
#        :author:   Clement Mabileau
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Script to plot optimization results from pickle files.

This script loads World3 optimization results and creates plots showing
the evolution of land use variables over time.
"""
import pickle
import matplotlib.pyplot as plt

with open("opt_fsafc_min_ef/opt_fsafc_min_ef__data.pickle", "rb") as f:
    res = pickle.load(f)

years = list(range(2020, 2101))

for a in ["pal", "al", "uil"]:
    plt.plot(years, res[a], label=f"{a}")

plt.plot(years, res["pal"] + res["al"] + res["uil"], label="pal+uil+al")

plt.title("Evolution of land use (opt fsafc; min ef)")
plt.ylabel("Surface (ha)")
plt.xlabel("Years")
plt.legend()
plt.savefig("land use.png")
