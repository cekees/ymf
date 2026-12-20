"""The two RDLS words (C18): ``interface_dirichlet`` (proteus freezeLevelSet = 0, the weak Dirichlet term that holds the
level set to its start value on the interface band) and ``elliptic_redistancing`` (ELLIPTIC_REDISTANCING 1, 2, 3, the
eikonal row replaced by an elliptic one). Both are recorded by ``split_problem`` as plain data, as ``pin`` and
``background_diffusion`` are, and are not terms of the ADR form: a spec without them splits exactly as before."""

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("strictyaml")
pytest.importorskip("sympy")

from ymf.references import YmfReferenceError, resolve  # noqa: E402
from ymf.schema import load_ymf  # noqa: E402
from ymf.symbolic.language import SymbolicError  # noqa: E402
from ymf.symbolic.split import split_problem  # noqa: E402

TWO_PHASE = Path(__file__).parent / "fixtures" / "two_phase"

IFACE = {"reference": "φs", "width": "εr", "factor": 10.0}
ELLIPTIC = {"mode": "linear_reconstruction", "of": "φs", "width": "εr"}


@pytest.fixture
def dambreak():
    return load_ymf(TWO_PHASE / "dambreak.ymf")


def _rdls(doc):
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == "level_set_five")
    return entry, next(s for s in entry["subproblems"] if s["name"] == "rdls")


def _record(doc, name="rdls"):
    return next(s for s in split_problem(doc, "level_set_five")["subproblems"] if s["name"] == name)


def test_a_spec_without_the_words_splits_as_before(dambreak):
    record = _record(dambreak)
    assert "interface_dirichlet" not in record and "elliptic_redistancing" not in record
    # the ADR form is the eikonal row; stating the words does not change it
    doc = copy.deepcopy(dambreak)
    _rdls(doc)[1]["interface_dirichlet"] = dict(IFACE)
    _rdls(doc)[1]["elliptic_redistancing"] = dict(ELLIPTIC)
    again = _record(doc)
    assert again["adr"] == record["adr"] and again["reads"] == record["reads"]


def test_the_interface_dirichlet_term_is_recorded_with_its_coefficient_and_switch(dambreak):
    doc = copy.deepcopy(dambreak)
    _rdls(doc)[1]["interface_dirichlet"] = dict(IFACE)
    block = _record(doc)["interface_dirichlet"]
    assert block["unknown"] == "φ" and block["reference"] == "φs" and block["factor"] == 10.0
    assert block["dirac"] == {"name": "D_φs", "of": "φs", "width": block["width"], "by": "smoothed_heaviside_derivative"}
    assert "0.75" in block["width"] and block["mesh_symbols"] == ["h_phi"]
    assert block["coefficient"] == "10.0*D_φs/h_phi"
    assert block["switch"]["set_by"] == "driver" and (block["switch"]["on"], block["switch"]["off"]) == (1, 0)
    assert block["terms"]["jacobian"].startswith("-S*coefficient")
    json.dumps(block)                                          # plain data


@pytest.mark.parametrize("mode, number", [("nonlinear_potential", 1), ("linear_reconstruction", 2),
                                          ("nonlinear_reconstruction", 3)])
def test_each_elliptic_mode_is_recorded(dambreak, mode, number):
    doc = copy.deepcopy(dambreak)
    _rdls(doc)[1]["elliptic_redistancing"] = dict(ELLIPTIC, mode=mode)
    block = _record(doc)["elliptic_redistancing"]
    assert block["mode"] == mode and block["proteus"] == number and block["unknown"] == "φ"
    assert block["penalty"] == 1e9 and block["pins_interface"] is False
    assert block["background_dissipation"] == {"factor": 1.0, "coefficient": "1.0*h_e"}
    assert block["mesh_symbols"] == ["h_e"] and block["delta"]["of"] == "φs"
    if mode == "nonlinear_potential":
        assert block["diffusivity"]["coefficient"] == "1 - 1/norm_grad_u"
        assert block["diffusivity"]["jacobian"]["coeff2"] == "1/norm_grad_u**3" and "reads" not in block
    else:
        assert block["diffusivity"] == {"coefficient": "1", "reconstruction": "q"}
        assert sorted(block["reads"]) == ["q_x", "q_y"] and block["reads"]["q_x"]["via"] == "driver"


def test_the_double_potential_and_an_infinite_penalty(dambreak):
    doc = copy.deepcopy(dambreak)
    _rdls(doc)[1]["elliptic_redistancing"] = dict(ELLIPTIC, mode="nonlinear_potential", potential="double", penalty="inf",
                                                  background_dissipation=0.5)
    block = _record(doc)["elliptic_redistancing"]
    assert block["diffusivity"]["coefficient"] == "1 + 2*norm_grad_u**2 - 3*norm_grad_u"
    assert block["diffusivity"]["jacobian"]["coeff1"].startswith("numpy.maximum(1e-10")
    assert block["penalty"] == "inf" and block["pins_interface"] is True
    assert block["background_dissipation"]["factor"] == 0.5


@pytest.mark.parametrize("key, block, message", [
    ("elliptic_redistancing", dict(ELLIPTIC, mode="parabolic"), "elliptic mode parabolic: ymf knows nonlinear_potential"),
    ("elliptic_redistancing", dict(ELLIPTIC, potential="double"), "potential is the nonlinear diffusivity of mode nonlinear_potential"),
    ("elliptic_redistancing", dict(ELLIPTIC, mode="nonlinear_potential", potential="triple"), "potential triple: ymf knows single, double"),
    ("elliptic_redistancing", dict(ELLIPTIC, penalty="big"), "penalty: a number of 0 or more, or inf"),
    ("elliptic_redistancing", dict(ELLIPTIC, background_dissipation=-1.0), "background_dissipation: a number of 0 or more"),
    ("interface_dirichlet", dict(IFACE, factor=0.0), "factor: a number above 0"),
    ("interface_dirichlet", dict(IFACE, active="always"), "active: driver"),
])
def test_a_bad_word_is_refused_on_load_by_name(dambreak, key, block, message):
    doc = copy.deepcopy(dambreak)
    _rdls(doc)[1][key] = block
    with pytest.raises(YmfReferenceError, match=message):
        resolve(doc)


@pytest.mark.parametrize("key, block, message", [
    ("interface_dirichlet", dict(IFACE, reference="ψ"), "interface_dirichlet.reference is 'ψ', which the sub-problem does not read"),
    ("interface_dirichlet", dict(IFACE, unknown="χh"), "interface_dirichlet.unknown is 'χh', which the sub-problem does not solve"),
    ("interface_dirichlet", dict(IFACE, width="nope"), "interface_dirichlet.width"),
    ("elliptic_redistancing", dict(ELLIPTIC, of="ψ"), "elliptic_redistancing.of is 'ψ', which the sub-problem does not read"),
    ("elliptic_redistancing", dict(ELLIPTIC, reference="ψ"), "elliptic_redistancing.reference is 'ψ'"),
    ("elliptic_redistancing", dict(ELLIPTIC, width="nope"), "elliptic_redistancing.width"),
])
def test_a_field_the_sub_problem_does_not_read_is_refused_when_it_is_split(dambreak, key, block, message):
    doc = copy.deepcopy(dambreak)
    _rdls(doc)[1][key] = block
    resolve(doc)
    with pytest.raises(SymbolicError, match=message):
        split_problem(doc, "level_set_five")


def test_elliptic_redistancing_needs_a_redistancing(dambreak):
    doc = copy.deepcopy(dambreak)
    entry = _rdls(doc)[0]
    next(s for s in entry["subproblems"] if s["name"] == "vof")["elliptic_redistancing"] = dict(ELLIPTIC)
    with pytest.raises(YmfReferenceError, match="the sub-problem enforces norm"):
        resolve(doc)


def test_the_ufl_emitter_refuses_them_by_name(dambreak):
    pytest.importorskip("ufl")
    from ymf.symbolic.ufl import UFLRefusal, forms
    for key, block, word in (("interface_dirichlet", IFACE, "freezeLevelSet = 0"),
                             ("elliptic_redistancing", ELLIPTIC, "ELLIPTIC_REDISTANCING")):
        doc = copy.deepcopy(dambreak)
        _rdls(doc)[1][key] = dict(block)
        with pytest.raises(UFLRefusal, match="sub-problem rdls states %s .*%s" % (key, word)):
            forms(doc, "level_set_five", subproblem="rdls")
