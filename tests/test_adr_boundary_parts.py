"""A state on part of a boundary, and on one Cartesian component, in one ADR system (C42 round 9).

``adr_problem`` refused ``part`` and a Cartesian ``component`` ("runs in a split discretization's solver"); the split
path has carried both since round 7. They now reach the plain data the same way: an entry gains ``part`` (boolean code
using ``tol``) when its condition has one, ``excluding`` (a list of codes) when it has none and other conditions on
its variable (on an overlapping component) claim parts of its region, and a vector's Cartesian component gives the
entry for that component alone, with a scalar value. An entry of a spec without either has exactly the keys it had.
"""

from pathlib import Path

import pytest

pytest.importorskip("sympy")
pytest.importorskip("strictyaml")

from ymf.compose import YmfCompositionError  # noqa: E402
from ymf.references import YmfReferenceError, resolve  # noqa: E402
from ymf.schema import load_ymf  # noqa: E402
from ymf.symbolic import SymbolicError, adr_problem  # noqa: E402

EXAMPLES = Path(__file__).parent.parent / "examples"
PART = "x = 0 and 0.25 ≤ y ≤ 0.75"
CODE = "(abs(x) <= tol and 0.25 - y <= tol and y - 0.75 <= tol)"


def _poisson(*conditions):
    doc = load_ymf(EXAMPLES / "poisson.ymf")
    doc["model"]["strong_form"]["boundary_conditions"] = list(conditions)
    return doc


def _stokes(*conditions):
    doc = load_ymf(EXAMPLES / "kovasznay_flow.ymf")
    doc["model"]["strong_form"]["boundary_conditions"] = list(conditions)
    return doc


def _bc(variable="u", type="dirichlet", **more):
    return dict({"region": "outer" if variable == "v" else "all_boundaries", "variable": variable, "type": type}, **more)


def test_a_dirichlet_value_on_part_of_a_side_carries_the_part_and_the_rest_excludes_it():
    problem = adr_problem(_poisson(_bc(part=PART, formula="cos(πy)"), _bc(type="neumann", value=0.0)))
    (dirichlet,) = problem["dirichlet"]
    (neumann,) = problem["neumann"]
    assert dirichlet == {"component": "u", "region": "all_boundaries", "where": None, "part": CODE,
                         "value": "numpy.cos(numpy.pi*y)"}
    assert neumann == {"component": "u", "region": "all_boundaries", "where": None, "excluding": [CODE],
                       "value": "0.0"}


def test_the_part_is_carved_from_the_region_it_is_in():
    doc = _poisson(_bc(part="y = 1", value=0.0))
    doc["model"]["strong_form"]["boundary_regions"] = [{"name": "all_boundaries", "where": "x = 0 or y = 1"}]
    (entry,) = adr_problem(doc)["dirichlet"]
    assert entry["part"] == "(abs(y - 1) <= tol)"
    assert entry["where"] == "(abs(x) <= tol) or (abs(y - 1) <= tol)"


def test_two_parts_exclude_each_other_from_a_whole_region_condition():
    problem = adr_problem(_poisson(_bc(part="x = 0", value=1.0), _bc(part="x = 1", value=2.0),
                                   _bc(type="neumann", value=0.0)))
    assert [e["part"] for e in problem["dirichlet"]] == ["(abs(x) <= tol)", "(abs(x - 1) <= tol)"]
    assert all("excluding" not in e for e in problem["dirichlet"])
    assert problem["neumann"][0]["excluding"] == ["(abs(x) <= tol)", "(abs(x - 1) <= tol)"]


def test_a_robin_condition_may_have_a_part():
    problem = adr_problem(_poisson(
        _bc(type="robin", part="x = 1", alpha="1", beta="1", value=0.0), _bc(value=0.0)))
    assert problem["robin"][0]["part"] == "(abs(x - 1) <= tol)"
    assert problem["dirichlet"][0]["excluding"] == ["(abs(x - 1) <= tol)"]


def test_a_weak_condition_on_a_part_says_both():
    (entry,) = adr_problem(_poisson(_bc(part="x = 0", value=0.0, imposed="weak", penalty=4.0)))["dirichlet"]
    assert entry["part"] == "(abs(x) <= tol)" and entry["imposed"] == "weak" and entry["penalty"] == 4.0


def test_a_cartesian_component_is_the_entry_of_that_component_alone():
    problem = adr_problem(_stokes(
        _bc("v", component="y", value=0.0), _bc("v", part="x = 1", component="x", formula="1 + y")))
    entries = {(e["component"], e.get("part")): e for e in problem["dirichlet"]}
    assert set(entries) == {("v_1", None), ("v_0", "(abs(x - 1) <= tol)")}
    assert entries[("v_1", None)]["value"] == "0.0"
    assert entries[("v_0", "(abs(x - 1) <= tol)")]["value"] == "y + 1"
    # a component's condition does not exclude another component's (x and y differ), a whole-variable one excludes both
    assert "excluding" not in entries[("v_1", None)]


def test_a_whole_variable_value_is_excluded_from_a_part_of_one_component():
    problem = adr_problem(_stokes(_bc("v", value=0.0), _bc("v", part="x = 1", component="x", value=1.0)))
    whole = [e for e in problem["dirichlet"] if "excluding" in e]
    assert [e["component"] for e in whole] == ["v_0", "v_1"]
    assert all(e["excluding"] == ["(abs(x - 1) <= tol)"] for e in whole)


def test_a_tabulated_component_is_one_number_per_time():
    entry = adr_problem(_stokes(_bc("v", component="x", series=[[0.0, 1.0], [1.0, 2.0]]),
                                _bc("v", component="y", value=0.0)))["dirichlet"][0]
    assert entry["component"] == "v_0" and entry["series"]


@pytest.mark.parametrize("condition", [
    _bc("v", component="normal", value=0.0),
    _bc("v", component="tangential", value=0.0),
    _bc("v", type="neumann", component="normal", value=0.0),
])
def test_the_normal_and_tangential_parts_of_a_vector_are_refused_by_design(condition):
    with pytest.raises(SymbolicError, match="is refused in one ADR system, by design.*split_problem"):
        adr_problem(_stokes(condition))


@pytest.mark.parametrize("condition, reason", [
    (_bc("v", component="normal", value=0.0), "needs the boundary's normal"),
    (_bc("v", type="neumann", component="tangential", value=0.0), "needs the boundary's normal"),
    (_bc("v", only="inflow", value=0.0), "sign of v·n"),
    (_bc(trace={"via": "x", "at": "previous_step"}), "another sub-problem's boundary values"),
])
def test_each_refusal_says_why_and_points_at_split_problem(condition, reason):
    """C42 r10 (d), cekees's decision 5 (2026-12-16): trace, a normal or tangential component and ``only`` are refused in one
    system by design, each with its reason, and the message names the way out."""
    system = _poisson(condition) if "trace" in condition else _stokes(condition)
    with pytest.raises(SymbolicError, match="refused in one ADR system, by design: .*%s.*split_problem" % reason):
        adr_problem(system)


def test_a_trace_is_refused_by_design():
    """A trace is another sub-problem's boundary values; one system has no other sub-problem."""
    bc = _bc(trace={"via": "x", "at": "previous_step"})
    with pytest.raises(SymbolicError, match="another sub-problem's trace as its value is refused in one ADR system, by design"):
        adr_problem(_poisson(bc))


def test_what_a_part_needs_is_still_checked():
    with pytest.raises(YmfReferenceError, match="a x component is a vector's, and u is a scalar"):
        resolve(_poisson(_bc(component="x", value=0.0)))


def test_a_2d_vector_has_no_z_component():
    with pytest.raises(SymbolicError, match="a 2-dimensional vector has no z component"):
        adr_problem(_stokes(_bc("v", component="z", value=0.0)))


def test_a_part_that_does_not_parse_says_which_condition():
    with pytest.raises(SymbolicError, match="part 'x == 0'"):
        adr_problem(_poisson(_bc(part="x == 0", value=0.0)))


def _one_adr_system_examples():
    """The examples that are one ADR system, found at collection: the others are split discretizations, abstract
    models, or extend an archive that is not in the tree, and are no case of this test (so none is skipped)."""
    found = []
    for path in sorted(EXAMPLES.glob("*.ymf")) + sorted((EXAMPLES / "navier_stokes").glob("*.ymf")):
        try:
            found.append((path, adr_problem(load_ymf(path))))
        except (SymbolicError, YmfCompositionError, KeyError):
            pass
    return found


ONE_SYSTEM = _one_adr_system_examples()


def test_enough_examples_are_one_adr_system_to_make_the_next_test_mean_something():
    assert len(ONE_SYSTEM) >= 5, [p.name for p, _ in ONE_SYSTEM]


@pytest.mark.parametrize("path, problem", ONE_SYSTEM, ids=[p.name for p, _ in ONE_SYSTEM])
def test_a_spec_without_parts_or_axes_reads_as_before(path, problem):
    """No entry gains a key: the additive guarantee over every example that is one ADR system."""
    for kind in ("dirichlet", "neumann", "robin"):
        for entry in problem[kind]:
            assert "part" not in entry and "excluding" not in entry
