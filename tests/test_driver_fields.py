"""C19 row E: two words a generator's inputs used to construct by hand. ``lags: {θ: {via: driver, at: current_step}}``: a coefficient the
solver supplies at each point (proteus's ``q_porosity``) in place of its formula; ``regularize: {sign: {by: exact_cut_cells}}``: the sharp
function of a field the sub-problem reads, integrated exactly over the cut elements, a per-point field ``H_<field>`` the solver supplies."""

import copy

import pytest

pytest.importorskip("strictyaml")
pytest.importorskip("sympy")

from _formulation import TWO_PHASE, roundtrip, subproblem  # noqa: E402
from ymf.references import YmfReferenceError  # noqa: E402
from ymf.schema import load_ymf  # noqa: E402
from ymf.symbolic import split_problem  # noqa: E402
from ymf.symbolic.language import SymbolicError  # noqa: E402

POROUS = TWO_PHASE / "dambreak_porous.ymf"
DISC = "level_set_five"


def _driven(doc, subs=("vof", "mcorr")):
    for name in subs:
        subproblem(doc, DISC, name).setdefault("lags", {})["θ"] = {"via": "driver", "at": "current_step"}
    return doc


def _split(doc):
    """The split without the flow sub-problem (the slow one, a minute of sympy; no test here reads it)."""
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISC)
    entry["subproblems"] = [s for s in entry["subproblems"] if s["name"] != "flow"]
    return {s["name"]: s for s in split_problem(doc, DISC)["subproblems"]}


def test_a_driver_porosity_is_a_field_the_sub_problem_reads():
    doc = _driven(load_ymf(POROUS))
    vof = _split(doc)["vof"]
    assert vof["reads"]["θ"] == {"at": "current_step", "via": "driver", "components": ["θ"]}
    assert vof["reads"]["v"]["via"] == "flow"
    m = vof["adr"]["equations"][0]["mass"]
    assert m["m"] == "χh*θ" and m["dm"] == {"χh": "θ"}                  # not the formula's heaviside of x
    assert vof["adr"]["equations"][0]["advection"]["df"] == {"χh": ["v_0*θ", "v_1*θ"]}
    assert vof["coefficient_roles"] == {"porosity": "θ"}


def test_the_driver_porosity_is_mcorrs_too_and_the_formula_is_left_alone_elsewhere():
    doc = _driven(load_ymf(POROUS))
    split = _split(doc)
    assert split["mcorr"]["reads"]["θ"]["via"] == "driver"
    assert "θ" not in split["ncls"]["reads"]
    plain = _split(load_ymf(POROUS))
    assert "θ" not in plain["vof"]["reads"]                              # the formula stays what a sub-problem that does not say reads


def test_a_driver_coefficient_that_is_not_a_coefficient_is_refused_on_load():
    doc = load_ymf(POROUS)
    subproblem(doc, DISC, "vof").setdefault("lags", {})["φ"] = {"via": "driver", "at": "current_step"}
    from ymf.references import resolve as check_references
    with pytest.raises(YmfReferenceError, match="via driver names a coefficient of the model"):
        check_references(doc)


def test_a_driver_coefficient_survives_the_archive(tmp_path):
    from ymf import closure
    doc = _driven(load_ymf(POROUS))
    path = tmp_path / "driven.ymf"
    closure.write(path, doc, {})
    again, _, _ = closure.load(path)
    assert subproblem(again, DISC, "vof")["lags"]["θ"] == {"via": "driver", "at": "current_step"}
    realization = {"h": 0.0322}
    assert closure.input_digest(again, DISC, realization) == closure.input_digest(doc, DISC, realization)
    assert closure.input_digest(load_ymf(POROUS), DISC, realization) != closure.input_digest(doc, DISC, realization)


def _exact(doc, width=None):
    rule = {"by": "exact_cut_cells"}
    if width:
        rule["width"] = width
    subproblem(doc, DISC, "rdls")["regularize"] = {"sign": rule}
    return doc


def test_exact_cut_cells_makes_the_sign_of_a_read_field_a_driver_field():
    split = _split(_exact(load_ymf(POROUS)))["rdls"]
    assert split["reads"]["H_φs"] == {"at": "current_step", "via": "driver", "of": "φs", "components": ["H_φs"]}
    assert split["regularized"] == {"sign": {"by": "exact_cut_cells"}}
    r = split["adr"]["equations"][0]["reaction"]["r"]
    assert r == "1 - 2*H_φs"                             # 2 H - 1, no width
    assert "numpy.select" in _split(load_ymf(POROUS))["rdls"]["adr"]["equations"][0]["reaction"]["r"]


def test_the_width_of_exact_cut_cells_is_optional_and_ignored():
    with_width = _split(_exact(load_ymf(POROUS), "0.75*h"))["rdls"]
    assert with_width["adr"] == _split(_exact(load_ymf(POROUS)))["rdls"]["adr"]


def _mcorr_exact(sharp="heaviside", equation=None):
    doc = _driven(load_ymf(POROUS))
    sub = subproblem(doc, DISC, "mcorr")
    sub["regularize"] = {sharp: {"by": "exact_cut_cells"}}
    if equation:
        sub["equation"] = equation
    return doc


def test_exact_cut_cells_of_a_field_plus_the_unknown_is_two_fields_and_the_chain_rule():
    """C42 r10 (a): MCorr's useExact. The Heaviside of the iterate phi + phic is a per-point H, its derivative along the
    argument a per-point surface Dirac D, and dr = theta D by the chain rule (the 12-12 generator input wrote this by hand)."""
    split = _split(_mcorr_exact())["mcorr"]
    eq = split["adr"]["equations"][0]
    assert eq["reaction"]["r"] == "(-χh + H_φ_φc)*θ"
    assert eq["reaction"]["dr"] == {"φc": "D_φ_φc*θ"}
    assert eq["reaction"]["depends_on"] == {"φc": "linear"}
    assert split["reads"]["H_φ_φc"] == {"at": "current_step", "via": "driver", "of": "φc + φ", "components": ["H_φ_φc"]}
    assert split["reads"]["D_φ_φc"] == {"at": "current_step", "via": "driver", "of": "φc + φ", "components": ["D_φ_φc"],
                                        "derivative_of": "H_φ_φc"}
    assert "H_φ" not in split["reads"]                    # χh = heaviside(φ) is another sub-problem's, not read here
    assert split["regularized"] == {"heaviside": {"by": "exact_cut_cells", "derivative": "surface_dirac", "of": "φc + φ"}}


def test_the_exact_sign_of_the_iterate_is_two_h_minus_one():
    split = _split(_mcorr_exact("sign", "θ sign(φ + φc) − ∇·(εd ∇φc) = 0"))["mcorr"]
    reaction = split["adr"]["equations"][0]["reaction"]
    assert reaction["r"] == "(2*H_φ_φc - 1)*θ" and reaction["dr"] == {"φc": "2*D_φ_φc*θ"}


def test_the_exact_heaviside_of_the_iterate_leaves_the_other_sub_problems_alone():
    split = _split(_mcorr_exact())
    assert "H_φ_φc" not in str(split["vof"]["reads"]) and split["rdls"]["regularized"] == _split(_driven(load_ymf(POROUS)))["rdls"]["regularized"]


@pytest.mark.parametrize("argument, why", [
    ("φ + φc^2", "not linear in φc"),
    ("φ + x φc", "not linear in φc"),
    ("φ + x", "coordinate"),
    ("φ + φc φ", "a product with a field"),
])
def test_exact_cut_cells_refuses_an_argument_it_cannot_fit(argument, why):
    doc = _mcorr_exact(equation="θ (heaviside(%s) − χh) − ∇·(εd ∇φc) = 0" % argument)
    with pytest.raises(SymbolicError, match="exact_cut_cells, whose argument must be a known field"):
        _split(doc)


def test_exact_cut_cells_of_a_known_sum_is_one_field_without_a_dirac():
    doc = _mcorr_exact(equation="θ (heaviside(φ + χh) − χh) − ∇·(εd ∇φc) = 0")
    split = _split(doc)["mcorr"]
    assert "H_φ_χh" in split["reads"] and not any(k.startswith("D_") for k in split["reads"])
    assert "derivative" not in split["regularized"]["heaviside"]


def test_a_width_is_still_needed_by_the_smoothed_words():
    doc = load_ymf(POROUS)
    subproblem(doc, DISC, "rdls")["regularize"] = {"sign": {"by": "smoothed_sign"}}
    with pytest.raises(SymbolicError, match="needs a width"):
        _split(doc)


def test_exact_cut_cells_survives_the_archive_and_is_a_known_word(tmp_path):
    from ymf.vocabulary import REGULARIZATIONS, VocabularyError, check
    assert "exact_cut_cells" in REGULARIZATIONS
    doc = _exact(load_ymf(POROUS))
    check(doc)
    spec, again, digest = roundtrip(tmp_path, POROUS, DISC, {"h": 0.0322})
    bad = copy.deepcopy(doc)
    subproblem(bad, DISC, "rdls")["regularize"] = {"sign": {"by": "exact_cut"}}
    with pytest.raises(VocabularyError):
        check(bad)
