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


def test_exact_cut_cells_of_an_unknown_is_refused():
    doc = _driven(load_ymf(POROUS))
    subproblem(doc, DISC, "mcorr")["regularize"] = {"heaviside": {"by": "exact_cut_cells"}}
    with pytest.raises(SymbolicError, match="exact_cut_cells, whose argument must be a field the sub-problem reads"):
        _split(doc)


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
