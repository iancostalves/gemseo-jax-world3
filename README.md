<!--
Copyright 2023 IRT Saint Exupéry
Copyright 2023 ISAE-SUPAERO

This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

GEMSEO plugin for World3 Sistem Dynamics with JAX (<https://jax.readthedocs.io/>)

The plugin has JaxDiscipline as the main class. It wrapps a JAX function, with
built-in Automatic Differentiation, some useful functionalities are: filtering
of jacobian computation graph for specific inputs/outputs, jit compiling
function and jacobian call for lowering cost of re-evaluation, performing
pre-run's to trigger and log compilation times.

JaxChain and AutoJaxDiscipline are two complementary classes, both inheriting
JaxDiscipline as they require similar functionalities. JaxChain allows to
assemble a series of JaxDisciplines and execute them all in JAX, this is useful
to avoid meaningless convertions from/to JAX.NumPy/NumPy. AutoJaxDiscipline
allows to wrap (or patially wrap, in case somenon-numeric inputs must be made
static) a JAX function and parse code to auto-fill input names, output names,
and default values.

# Documentation

How to get the docs?

# Bugs/Questions

Please use the gitlab issue tracker at
<https://gitlab.com/gemseo/dev/gemseo-jax/-/issues>
to submit bugs or questions.

# License

The **gemseo-jax** source code is distributed under the GNU LGPL v3.0 license.
A copy of it can be found in the LICENSE.txt file.
The GNU LGPL v3.0 license is an exception to the GNU GPL v3.0 license.
A copy of the GNU GPL v3.0 license can be found in the LICENSES folder.

[//]: # (The **gemseo-jax** examples are distributed under the BSD 0-Clause, a permissive)
[//]: # (license that allows to copy paste the code of examples without preserving the)
[//]: # (copyright mentions.)

[//]: # (The **gemseo-jax** documentation is distributed under the CC BY-SA 4.0 license.)

The **gemseo-jax** product depends on other software which have various licenses.
The list of dependencies with their licenses is given in the CREDITS.md file.

# Contributors

- Ian Costa-Alves
- François Gallard
- Matthias De Lozzo
