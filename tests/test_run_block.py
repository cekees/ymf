"""The run block (C5 R1): hot start, state, wall limit, archive_all_steps, a PETSc file and the partition type, with
step_control's dt_init and dt_fixed and the solver's nonlinear stopping words. Checked on load, by name, and left out of
an output's key (what is computed is the same; how it is run is not part of it)."""

import copy
from pathlib import Path

import pytest

pytest.importorskip("strictyaml")
pytest.importorskip("yaml")

from ymf import closure, vocabulary as v  # noqa: E402
from ymf.references import YmfReferenceError, resolve  # noqa: E402
from ymf.schema import load_ymf  # noqa: E402

TWO_PHASE = Path(__file__).parent / "fixtures" / "two_phase"

RUN = {"hot_start": True, "hot_start_time": 2.5, "hot_start_mode": "restart", "state": "out/dambreak.h5",
       "wall_limit": "01:30:00", "archive_all_steps": True, "petsc_file": "petsc.options", "partition_type": "element"}


@pytest.fixture
def dambreak():
    return load_ymf(TWO_PHASE / "dambreak.ymf")


def _entry(doc, name="level_set_five"):
    return next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == name)


def test_every_key_is_optional_and_a_full_block_loads(dambreak):
    resolve(copy.deepcopy(dambreak))                       # none stated: loads as before
    doc = copy.deepcopy(dambreak)
    entry = _entry(doc)
    entry["run"] = dict(RUN)
    entry["step_control"] = {"dt_init": 1e-3, "dt_fixed": 5e-3}
    entry["solver"] = dict(entry["solver"], nonlinear_atol=1e-8, nonlinear_rtol=1e-6, max_iterations=20)
    resolve(doc)


def test_the_block_is_in_the_schema_as_text(tmp_path, dambreak):
    text = (TWO_PHASE / "dambreak.ymf").read_text(encoding="utf-8")
    marker = "      step_control: {type: min_cfl, cfl: 0.25, step_exact: true}\n"
    assert marker in text
    block = ("      run: {hot_start: true, hot_start_time: 2.5, hot_start_mode: restart, state: out/a.h5, "
             "wall_limit: '01:30:00', archive_all_steps: true, petsc_file: petsc.options, partition_type: element}\n")
    (tmp_path / "two_phase_level_set.ymf").write_text(
        (TWO_PHASE / "two_phase_level_set.ymf").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "d.ymf").write_text(text.replace(marker, marker + block, 1), encoding="utf-8")
    doc = load_ymf(tmp_path / "d.ymf")
    run = [e for e in doc["solution_paths"]["discretizations"] if e.get("run")][0]["run"]
    assert run["hot_start"] is True and run["hot_start_time"] == 2.5 and run["wall_limit"] == "01:30:00"
    assert run["partition_type"] == "element" and run["archive_all_steps"] is True


@pytest.mark.parametrize("where, key, value, message", [
    ("run", "hot_start_mode", "resume", "hot_start_mode: hot start mode resume: ymf knows continue, restart"),
    ("run", "partition_type", "metis", "partition_type: partition type metis: ymf knows node, element"),
    ("run", "hot_start_time", -1.0, "hot_start_time: a time of 0 or more"),
    ("run", "wall_limit", "90", "wall_limit: HH:MM:SS"),
    ("run", "wall_limit", "01:75:00", "wall_limit: HH:MM:SS"),
    ("run", "petsc_file", " ", "petsc_file: a file name"),
    ("step_control", "dt_init", 0.0, "dt_init: a time step is a number above 0"),
    ("step_control", "dt_fixed", -2.0, "dt_fixed: a time step is a number above 0"),
    ("solver", "nonlinear_atol", 0.0, "nonlinear_atol: a tolerance is a number above 0"),
    ("solver", "nonlinear_rtol", -1e-3, "nonlinear_rtol: a tolerance is a number above 0"),
    ("solver", "max_iterations", 0, "max_iterations: a count of at least 1"),
])
def test_a_bad_value_is_refused_by_name(dambreak, where, key, value, message):
    doc = copy.deepcopy(dambreak)
    entry = _entry(doc)
    entry.setdefault(where, {})
    entry[where] = dict(entry[where], **({"hot_start": True} if where == "run" else {}), **{key: value})
    with pytest.raises(YmfReferenceError, match=message):
        resolve(doc)


def test_restart_words_need_hot_start(dambreak):
    for key, value in (("state", "a.h5"), ("hot_start_time", 1.0), ("hot_start_mode", "continue")):
        doc = copy.deepcopy(dambreak)
        _entry(doc)["run"] = {key: value}
        with pytest.raises(YmfReferenceError, match="%s: it restarts a run, and hot_start is not true" % key):
            resolve(doc)
    doc = copy.deepcopy(dambreak)
    _entry(doc)["run"] = {"hot_start": False, "state": "a.h5"}
    with pytest.raises(YmfReferenceError, match="hot_start is not true"):
        resolve(doc)


def test_a_fixed_step_is_not_a_cfl_step(dambreak):
    doc = copy.deepcopy(dambreak)
    _entry(doc)["step_control"] = {"type": "min_cfl", "dt_fixed": 1e-3}
    with pytest.raises(YmfReferenceError, match="a fixed step goes with step_control.type fixed"):
        resolve(doc)
    doc = copy.deepcopy(dambreak)
    _entry(doc)["step_control"] = {"cfl": 0.25, "dt_fixed": 1e-3}
    with pytest.raises(YmfReferenceError, match="dt_fixed and cfl both set the step"):
        resolve(doc)
    doc = copy.deepcopy(dambreak)
    _entry(doc)["step_control"] = {"type": "fixed", "dt_fixed": 1e-3, "dt_init": 1e-4}
    resolve(doc)


def test_a_subproblem_solver_states_its_own_tolerances(dambreak):
    doc = copy.deepcopy(dambreak)
    sub = _entry(doc)["subproblems"][0]
    sub["solver"] = dict(sub.get("solver") or {}, nonlinear_atol=-1.0)
    with pytest.raises(YmfReferenceError, match=r"subproblems\[%s\]\.solver\.nonlinear_atol" % sub["name"]):
        resolve(doc)


def test_the_run_block_is_not_part_of_an_output_key(dambreak):
    entry = _entry(dambreak)
    name = entry["name"]
    realization = {"h": 0.0322}
    before = closure.input_digest(dambreak, name, realization)
    doc = copy.deepcopy(dambreak)
    _entry(doc)["run"] = dict(RUN)
    assert closure.input_digest(doc, name, realization) == before
    # but a time-step or tolerance word changes what is computed, so it is
    doc = copy.deepcopy(dambreak)
    _entry(doc)["step_control"] = dict(_entry(doc).get("step_control") or {}, dt_init=1e-3)
    assert closure.input_digest(doc, name, realization) != before


def test_the_block_round_trips_through_an_archive(tmp_path):
    text = (TWO_PHASE / "dambreak.ymf").read_text(encoding="utf-8")
    marker = "      step_control: {type: min_cfl, cfl: 0.25, step_exact: true}\n"
    block = ("      run: {hot_start: true, hot_start_time: 2.5, hot_start_mode: restart, state: out/a.h5, "
             "wall_limit: '01:30:00', archive_all_steps: true, petsc_file: petsc.options, partition_type: element}\n")
    (tmp_path / "two_phase_level_set.ymf").write_text(
        (TWO_PHASE / "two_phase_level_set.ymf").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "d.ymf").write_text(text.replace(marker, marker + block, 1), encoding="utf-8")
    spec, _, _ = closure.load(tmp_path / "d.ymf")
    archive = tmp_path / "d.archive.ymf"
    closure.write(archive, spec, {})
    again, _, _ = closure.load(archive)
    run = [e for e in again["solution_paths"]["discretizations"] if e.get("run")][0]["run"]
    assert dict(run) == {"hot_start": True, "hot_start_time": 2.5, "hot_start_mode": "restart",
                         "state": "out/a.h5", "wall_limit": "01:30:00", "archive_all_steps": True,
                         "petsc_file": "petsc.options", "partition_type": "element"}


def test_run_keys_name_one_proteus_option_each():
    assert {k for k in v.RUN_KEYS if k.startswith("run.")} == {"run." + k for k in RUN}
    assert all(spec["proteus"] and spec["type"] for spec in v.RUN_KEYS.values())
