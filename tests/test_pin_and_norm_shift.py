"""C42 round 10 (c): the two statements proteus's RDLS makes that the spec could not: the interface pin (``pin: {unknown,
within}``, dofs held at their starting value) and the ``1e-12`` of its Jacobian's denominator (``regularize: {norm: {by:
derivative_shift, width: 1e-12}}``: the norm keeps its value, its derivative is v/(norm(v) + 1e-12))."""

import copy

import pytest

pytest.importorskip("strictyaml")
sympy = pytest.importorskip("sympy")

from _formulation import TWO_PHASE, subproblem  # noqa: E402
from ymf import closure  # noqa: E402
from ymf.references import YmfReferenceError  # noqa: E402
from ymf.references import resolve as check_references  # noqa: E402
from ymf.schema import load_ymf  # noqa: E402
from ymf.symbolic import split_problem  # noqa: E402
from ymf.symbolic.language import SymbolicError  # noqa: E402

POROUS = TWO_PHASE / "dambreak_porous.ymf"
DISC = "level_set_five"


def _doc(pin=None, norm=None):
    doc = load_ymf(POROUS)
    sub = subproblem(doc, DISC, "rdls")
    if pin is not None:
        sub["pin"] = pin
    if norm is not None:
        sub["regularize"] = dict(sub["regularize"], norm=norm)
    return doc


def _split(doc):
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISC)
    entry["subproblems"] = [s for s in entry["subproblems"] if s["name"] != "flow"]
    return {s["name"]: s for s in split_problem(doc, DISC)["subproblems"]}


def test_a_pin_is_plain_data_and_leaves_the_equation_alone():
    plain = _split(load_ymf(POROUS))["rdls"]
    pinned = _split(_doc(pin={"unknown": "φ", "within": "εr"}))["rdls"]
    assert pinned["pin"] == {"unknown": "φ", "within": "0.75*h", "to": "start_value"}
    assert pinned["adr"] == plain["adr"] and "pin" not in plain


def test_a_pin_names_a_scalar_unknown_the_sub_problem_solves():
    with pytest.raises(YmfReferenceError, match="pin.unknown"):
        check_references(_doc(pin={"unknown": "nonsense", "within": "εr"}))
    with pytest.raises(SymbolicError, match="does not solve"):
        _split(_doc(pin={"unknown": "χh", "within": "εr"}))      # a model unknown, solved by another sub-problem
    with pytest.raises(SymbolicError, match="pin.within"):
        _split(_doc(pin={"unknown": "φ", "within": "2 nonsense"}))


def test_the_shifted_norm_keeps_the_value_and_shifts_the_derivative():
    """H = S |∇φ| - S and dH = S ∇φ / (|∇φ| + 1e-12): proteus's RDLSCoefficients; ymf's plain derivative has none."""
    plain = _split(load_ymf(POROUS))["rdls"]["adr"]["equations"][0]["hamiltonian"]
    shifted = _split(_doc(norm={"by": "derivative_shift", "width": "1e-12"}))["rdls"]["adr"]["equations"][0]["hamiltonian"]
    assert "+ 1e-12" in shifted["dH"]["φ"][0] and "+ 1e-12" not in plain["dH"]["φ"][0]


def test_the_shifted_norm_evaluates_as_proteus_does():
    """Equal to the plain derivative away from a vanishing gradient, finite at it (numpy: not in ymf[symbolic] alone)."""
    numpy = pytest.importorskip("numpy")
    plain = _split(load_ymf(POROUS))["rdls"]["adr"]["equations"][0]["hamiltonian"]
    shifted = _split(_doc(norm={"by": "derivative_shift", "width": "1e-12"}))["rdls"]["adr"]["equations"][0]["hamiltonian"]
    env = {"numpy": numpy, "φs": 0.3, "h": 0.1, "grad_φ_0": 0.6, "grad_φ_1": 0.8}
    a, b = (eval(code, {}, env) for code in (plain["dH"]["φ"][0], shifted["dH"]["φ"][0]))
    assert abs(a - b) < 1e-11 * abs(a)
    h1, h2 = (eval(code, {}, env) for code in (plain["H"], shifted["H"]))
    assert abs(h1 - h2) < 1e-15 * abs(h1)                   # the value is the plain norm's (terms may come in another order)
    env.update(grad_φ_0=0.0, grad_φ_1=0.0)
    assert eval(shifted["dH"]["φ"][0], {}, env) == 0.0
    with numpy.errstate(all="ignore"):
        assert numpy.isnan(eval(plain["dH"]["φ"][0], {}, env))


def test_the_record_says_the_norm_is_regularized():
    r = _split(_doc(norm={"by": "derivative_shift", "width": "1e-12"}))["rdls"]
    assert r["regularized"]["norm"] == {"by": "derivative_shift", "width": "1e-12"}
    assert "norm" not in _split(load_ymf(POROUS))["rdls"]["regularized"]


def test_the_shift_needs_a_width_and_a_known_word():
    with pytest.raises(SymbolicError, match="needs a width"):
        _split(_doc(norm={"by": "derivative_shift"}))
    with pytest.raises(SymbolicError, match="norm is regularized by 'wet_dry_cutoff'"):
        _split(_doc(norm={"by": "wet_dry_cutoff", "width": "1"}))


def test_both_survive_the_archive(tmp_path):
    doc = _doc(pin={"unknown": "φ", "within": "εr"}, norm={"by": "derivative_shift", "width": "1e-12"})
    path = tmp_path / "pin.ymf"
    closure.write(path, doc, {})
    again, _, _ = closure.load(path)
    sub = subproblem(again, DISC, "rdls")
    assert sub["pin"] == {"unknown": "φ", "within": "εr"}
    assert sub["regularize"]["norm"] == {"by": "derivative_shift", "width": "1e-12"}
    realization = {"h": 0.0322}
    assert closure.input_digest(again, DISC, realization) == closure.input_digest(doc, DISC, realization)
    assert closure.input_digest(load_ymf(POROUS), DISC, realization) != closure.input_digest(doc, DISC, realization)
