"""A weakly imposed Dirichlet condition and a stated quadrature degree, end to end.

``imposed: weak`` (with ``penalty`` and ``form``) on a Dirichlet condition reaches the plain-data ADR problem as keys
of the condition's entry, so a solver reads from the spec how the value is enforced; a strongly imposed condition
reads exactly as before (no new keys). ``quadrature: {degree: n}`` on a discretization is validated, is part of the
output's key, and is read back by ``quadrature_degree``.
"""

import pytest
import yaml

pytest.importorskip("sympy")
pytest.importorskip("strictyaml")

from _formulation import roundtrip  # noqa: E402
from ymf import closure  # noqa: E402
from ymf.discretizations import quadrature_degree  # noqa: E402
from ymf.symbolic import SymbolicError, adr_problem  # noqa: E402


def _spec(*conditions, discretization=None):
    doc = {
        "ymf_state": "discretized",
        "model": {
            "name": "Poisson, unit square",
            "physical_model": {"provenance": "human_specified", "processes": ["diffusion"],
                               "assumptions": ["steady"]},
            "strong_form": {
                "provenance": "human_specified",
                "unknowns": ["u"],
                "equation_formulation": "isotropic diffusion with constant source",
                "equations": ["∇·(−a∇u) + r = 0  in Ω"],
                "domain": "Ω = [0, 1] × [0, 1]",
                "boundary_regions": [{"name": "boundary", "where": "∂Ω"}],
                "boundary_conditions": list(conditions) or [
                    {"region": "boundary", "variable": "u", "type": "dirichlet", "value": 0.0}],
                "coefficients": {"a": 1.0, "r": {"formula": "16π sin(4πx) sin(4πy)"}},
            },
        },
        "solution_paths": {
            "analytical": [{"name": "sines", "provenance": "human_specified", "method": "closed_form",
                            "solution": {"formula": "u = −sin(4πx) sin(4πy)/(2π)"}}],
            "discretizations": [dict({
            "name": "P1", "provenance": "human_specified",
            "finite_element": {"fields": {"family": "CG", "order": 1}},
            "mesh": {"cells": [20, 40]},
            "solver": {"type": "nonlinear", "nonlinear_solver": "newton", "linear_solver": "superlu",
                       "tolerance": 1.0e-12}}, **(discretization or {}))]},
    }
    return doc


def _dirichlet(**more):
    return dict({"region": "boundary", "variable": "u", "type": "dirichlet", "value": 0.0}, **more)


def test_a_weak_condition_reaches_the_problem_with_its_penalty_and_form():
    problem = adr_problem(_spec(_dirichlet(imposed="weak", penalty=10.0, form="symmetric")))
    (entry,) = problem["dirichlet"]
    assert entry["imposed"] == "weak" and entry["penalty"] == 10.0 and entry["form"] == "symmetric"
    assert entry["component"] == "u" and entry["value"] == "0.0"


def test_nothing_is_defaulted_for_a_weak_condition_that_states_less():
    (entry,) = adr_problem(_spec(_dirichlet(imposed="weak")))["dirichlet"]
    assert entry["imposed"] == "weak" and "penalty" not in entry and "form" not in entry


@pytest.mark.parametrize("stated", [{}, {"imposed": "strong"}])
def test_a_strong_condition_reads_exactly_as_before(stated):
    (entry,) = adr_problem(_spec(_dirichlet(**stated)))["dirichlet"]
    assert set(entry) == {"component", "region", "value"} | (set(entry) & {"flags", "where", "tags", "coordinate"}), entry
    assert "imposed" not in entry


def test_a_weak_condition_carries_a_formula_and_each_of_its_regions():
    doc = _spec({"region": "left", "variable": "u", "type": "dirichlet", "formula": "sin(πy)",
                 "imposed": "weak", "penalty": 20.0, "form": "nonsymmetric"},
                {"region": "right", "variable": "u", "type": "dirichlet", "value": 1.0})
    doc["model"]["strong_form"]["boundary_regions"] = [
        {"name": "left", "where": "x = 0"}, {"name": "right", "where": "x = 1"}]
    left, right = adr_problem(doc)["dirichlet"]
    assert left["imposed"] == "weak" and left["form"] == "nonsymmetric" and left["penalty"] == 20.0
    assert "imposed" not in right


def test_only_a_dirichlet_condition_can_be_weak():
    with pytest.raises(SymbolicError, match="a neumann condition cannot be imposed weakly"):
        adr_problem(_spec({"region": "boundary", "variable": "u", "type": "neumann", "value": 0.0,
                           "imposed": "weak"}))


def test_a_restricted_condition_still_runs_in_a_split_discretization():
    with pytest.raises(SymbolicError, match="only on inflow \\(expanded from inflow\\) is refused in one ADR system, by design"):
        adr_problem(_spec({"region": "boundary", "variable": "u", "type": "inflow", "value": 0.0,
                           "imposed": "weak"}))


def _load(tmp_path, doc, name="spec.ymf"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return closure.load(str(path))[0], str(path)


def _keys(doc):
    return {r["cells"]: k for k, _, r in closure.planned_outputs(doc)}


def test_how_a_value_is_imposed_is_part_of_the_input_and_survives_the_archive(tmp_path):
    weak, path = _load(tmp_path, _spec(_dirichlet(imposed="weak", penalty=10.0, form="symmetric")))
    strong, _ = _load(tmp_path, _spec(), "strong.ymf")
    assert set(_keys(weak).values()).isdisjoint(_keys(strong).values())
    spec, again, _ = roundtrip(tmp_path, path, "P1", {"cells": 20})
    (entry,) = adr_problem(again)["dirichlet"]
    assert entry["penalty"] == 10.0 and entry["form"] == "symmetric"


def test_a_quadrature_degree_is_part_of_the_input_and_is_read_back(tmp_path):
    plain, _ = _load(tmp_path, _spec())
    stated, path = _load(tmp_path, _spec(discretization={"quadrature": {"degree": 3}}), "q3.ymf")
    other, _ = _load(tmp_path, _spec(discretization={"quadrature": {"degree": 4}}), "q4.ymf")
    assert quadrature_degree(stated["solution_paths"]["discretizations"][0]) == 3
    assert quadrature_degree(plain["solution_paths"]["discretizations"][0]) is None
    assert len({*_keys(plain).values(), *_keys(stated).values(), *_keys(other).values()}) == 6
    spec, again, _ = roundtrip(tmp_path, path, "P1", {"cells": 20})
    assert quadrature_degree(again["solution_paths"]["discretizations"][0]) == 3


@pytest.mark.parametrize("degree", [0, -2, "three"])
def test_a_quadrature_degree_is_a_positive_integer(tmp_path, degree):
    with pytest.raises(Exception, match="degree|quadrature"):
        _load(tmp_path, _spec(discretization={"quadrature": {"degree": degree}}))


def test_only_the_mesh_method_has_a_quadrature(tmp_path):
    with pytest.raises(Exception, match="only the mesh method integrates by quadrature"):
        _load(tmp_path, _spec(discretization={"method": "neural", "quadrature": {"degree": 3}}))
