"""Boundary values as functions of x, y, z and t, in both readers that take a spec (C5 R2): the split sub-problem data
(`split_problem`) and the UFL emitter, for Dirichlet, Neumann and Robin data, scalar and vector, and a tabulated
`series` (piecewise linear in t, end values held) read by UFL as an expression of t, as `split_problem` already
passes it as data."""

import copy
import math
from pathlib import Path

import pytest

pytest.importorskip("strictyaml")
pytest.importorskip("sympy")
ufl = pytest.importorskip("ufl")

import numpy  # noqa: E402

from ymf.compose import load_composed  # noqa: E402
from ymf.symbolic.language import SymbolicError  # noqa: E402
from ymf.symbolic.problem import adr_problem  # noqa: E402
from ymf.symbolic.split import split_problem  # noqa: E402
from ymf.symbolic.ufl import forms, series_expression  # noqa: E402

UFLDIR = Path(__file__).parent / "fixtures" / "ufl"
MIXED = UFLDIR / "poisson_mixed_bc.ymf"
TRACER = UFLDIR / "split_flow_tracer.ymf"


def _text(path, *swaps):
    text = path.read_text(encoding="utf-8")
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text


def _load(tmp_path, path, *swaps):
    target = tmp_path / path.name
    target.write_text(_text(path, *swaps), encoding="utf-8")
    return load_composed(target)


def _eval(code, **names):
    return float(eval(code, {"numpy": numpy}, names))


def test_x_and_t_in_dirichlet_neumann_and_robin_data_reach_ufl_and_adr_problem(tmp_path):
    doc = _load(tmp_path, MIXED,
                ('formula: "1 + x + x² y"}', 'formula: "1 + x + x² y + sin(t) x"}'),
                ('formula: "-(1 + 2 x y)"', 'formula: "-(1 + 2 x y) t"'),
                ('formula: "3 (1 + x + x² y) - 2 x²"', 'formula: "3 (1 + x + t) - 2 x² y"'))
    f = forms(doc, "P2")
    code = f.dirichlet[0]["code"]
    assert _eval(code, x=0.5, y=0.25, t=2.0) == pytest.approx(1 + 0.5 + 0.25 * 0.25 + math.sin(2.0) * 0.5)
    constants = {c.ufl_shape for c in ufl.algorithms.analysis.extract_type(f.F, ufl.Constant)}
    assert () in constants                              # t is a UFL Constant of F, filled by the driver per step
    problem = adr_problem(doc)
    assert "t" in problem["dirichlet"][0]["value"] and "t" in problem["neumann"][0]["value"]


def test_x_and_t_in_a_vector_value_reach_split_problem_and_ufl(tmp_path):
    doc = _load(tmp_path, TRACER,
                ('formula: "(y (1 − y), 0)"', 'formula: "(y (1 − y) sin(π t), x t)"'),
                ("variable: c, type: dirichlet, value: 1.0", 'variable: c, type: dirichlet, formula: "1 + x t"'))
    sub = {s["name"]: s for s in split_problem(doc, "split")["subproblems"]}
    value = sub["flow"]["boundary_conditions"][0]["value"]
    assert _eval(value["v_0"], x=0.1, y=0.5, t=0.5) == pytest.approx(0.25)
    assert _eval(value["v_1"], x=0.4, y=0.5, t=2.0) == pytest.approx(0.8)
    assert _eval(sub["tracer"]["boundary_conditions"][0]["value"], x=0.2, y=0.0, t=3.0) == pytest.approx(1.6)
    flow, tracer = forms(doc, "split", subproblem="flow"), forms(doc, "split", subproblem="tracer")
    assert [d["code"] for d in flow.dirichlet] == [value["v_0"], value["v_1"]]
    assert _eval(tracer.dirichlet[0]["code"], x=0.2, y=0.0, t=3.0) == pytest.approx(1.6)


def test_a_boundary_value_that_names_an_unknown_is_still_refused(tmp_path):
    doc_path = tmp_path / "bad.ymf"
    doc_path.write_text(_text(MIXED, ('formula: "1 + x + x² y"}', 'formula: "1 + u t"}')), encoding="utf-8")
    with pytest.raises(SymbolicError, match="depends on the unknowns"):
        adr_problem(load_composed(doc_path))


SERIES = [[0.0, 1.0], [1.0, 3.0], [2.0, 2.0]]


@pytest.mark.parametrize("t, value", [(-1.0, 1.0), (0.0, 1.0), (0.5, 2.0), (1.0, 3.0), (1.5, 2.5), (2.0, 2.0), (9.0, 2.0)])
def test_a_series_is_a_piecewise_linear_function_of_t(t, value):
    from ymf.symbolic.adr import to_code
    assert _eval(to_code(series_expression(SERIES, "x")), t=t) == pytest.approx(value)


def test_a_series_is_a_ufl_value_for_dirichlet_and_neumann_data(tmp_path):
    doc = _load(tmp_path, MIXED,
                ('formula: "1 + x + x² y"}', "series: [[0, 1], [1, 3], [2, 2]]}"),
                ('formula: "-(1 + 2 x y)"', "series: [[0, 0], [1, 5]]"))
    f = forms(doc, "P2")
    assert _eval(f.dirichlet[0]["code"], t=1.5) == pytest.approx(2.5)
    assert any(_eval(d["code"], t=0.5) == pytest.approx(2.0) for d in f.dirichlet)
    assert f.F is not None and f.J is not None


def test_a_series_in_a_split_sub_problem_and_on_a_vector_component(tmp_path):
    doc = _load(tmp_path, TRACER, ("variable: c, type: dirichlet, value: 1.0",
                                   "variable: c, type: dirichlet, series: [[0, 0], [0.5, 1]]"))
    tracer = forms(doc, "split", subproblem="tracer")
    assert _eval(tracer.dirichlet[0]["code"], t=0.25) == pytest.approx(0.5)
    assert _eval(tracer.dirichlet[0]["code"], t=4.0) == pytest.approx(1.0)
    sub = {s["name"]: s for s in split_problem(doc, "split")["subproblems"]}
    assert sub["tracer"]["boundary_conditions"][0]["series"] == [[0.0, 0.0], [0.5, 1.0]]
    # one per component on a vector: a series on the whole vector is refused by name
    doc = _load(tmp_path, TRACER, ('formula: "(y (1 − y), 0)"', "series: [[0, 0], [1, 1]]"))
    with pytest.raises(SymbolicError, match="series is one number per time"):
        split_problem(doc, "split")


def test_a_series_needs_two_samples_and_rising_times():
    with pytest.raises(SymbolicError, match="at least two samples with increasing times"):
        series_expression([[0.0, 1.0]], "w")
    with pytest.raises(SymbolicError, match="at least two samples with increasing times"):
        series_expression([[0.0, 1.0], [0.0, 2.0]], "w")
