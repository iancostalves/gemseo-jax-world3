from importlib.util import module_from_spec
from importlib.util import spec_from_file_location
from pathlib import Path
import sys

import numpy as np


EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples" / "jax_sd"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))


def _load_module(module_name: str, file_name: str):
    spec = spec_from_file_location(module_name, EXAMPLES_DIR / file_name)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


world3_pareto_simulation = _load_module(
    "world3_pareto_simulation", "world3_pareto_simulation.py"
)
world3_multi_opt_simulation = _load_module(
    "world3_multi_opt_simulation", "world3_multi_opt_simulation.py"
)

ParetoObjectiveDiscipline = world3_pareto_simulation.ParetoObjectiveDiscipline
_plot_pareto_front = world3_pareto_simulation._plot_pareto_front
main = world3_pareto_simulation.main
run_pareto_scenario = world3_pareto_simulation.run_pareto_scenario
_plot_scenario_comparison = world3_multi_opt_simulation._plot_scenario_comparison


def test_pareto_objective_discipline_combines_two_scalar_objectives():
    disc = ParetoObjectiveDiscipline()

    outputs = disc.execute({"obj_hwi": np.array(-1.5), "obj_ef": np.array(2.5)})

    assert "pareto_obj" in outputs
    np.testing.assert_allclose(np.asarray(outputs["pareto_obj"]), np.array([2.5, -1.5]))


def test_pareto_defaults_sub_optimizations():
    """``main`` solves 16 sub-optimizations (mNBI adds the anchors, the front shows 18 points)."""
    assert run_pareto_scenario.__defaults__[3] == 10
    assert main.__defaults__[3] == 16


def test_pareto_point_plot_files_are_created(tmp_path):
    years = [1900, 1901]
    result = {
        "time": np.array(years, dtype=float),
        "falm": np.array([0.04, 0.05]),
        "fiald": np.array([0.5, 0.55]),
        "fioaa": np.array([0.1, 0.11]),
        "fioac": np.array([0.43, 0.42]),
        "fioas": np.array([0.1, 0.09]),
        "dcfs": np.array([4.0, 3.9]),
        "fsafc": np.array([0.003, 0.004]),
        "fpc": np.array([1.0, 1.1]),
        "le": np.array([60.0, 61.0]),
        "iopc": np.array([2.0, 2.1]),
        "ppolx": np.array([3.0, 3.1]),
        "pop": np.array([4.0, 4.1]),
        "nrfr": np.array([5.0, 4.9]),
        "ef": np.array([1.5, 1.4]),
        "hwi": np.array([0.3, 0.31]),
        "obj_hwi": np.array(-10.0),
        "obj_ef": np.array(20.0),
    }

    _plot_scenario_comparison(
        {"Pareto point 1": (result, "purple", "-")},
        years,
        str(tmp_path),
        filename_prefix="pareto_point_00",
        title_prefix="Pareto point 1",
    )
    _plot_pareto_front([result], str(tmp_path))

    assert (tmp_path / "pareto_point_00_controls.pdf").exists()
    assert (tmp_path / "pareto_point_00_outputs.pdf").exists()
    assert (tmp_path / "pareto_front.pdf").exists()
