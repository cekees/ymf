"""C42 round 10 (b): ``stabilization: {background_diffusion: {factor, of, beyond}}``, proteus's RDLS background diffusion
(``backgroundDiffusionFactor h_e`` where ``|phi| > 2 eps``), which a kernel generator used to write by editing the split's JSON
(``make_inputs.rdls_proteus``)."""

import copy

import pytest

pytest.importorskip("strictyaml")
pytest.importorskip("sympy")

from _formulation import TWO_PHASE, subproblem  # noqa: E402
from ymf import closure  # noqa: E402
from ymf.schema import load_ymf  # noqa: E402
from ymf.stabilization import StabilizationError, resolve  # noqa: E402
from ymf.symbolic import split_problem  # noqa: E402
from ymf.symbolic.language import SymbolicError  # noqa: E402
from ymf.vocabulary import VocabularyError, check  # noqa: E402

POROUS = TWO_PHASE / "dambreak_porous.ymf"
DISC = "level_set_five"
BLOCK = {"factor": 0.01, "of": "φs", "beyond": "2 εr"}
RDLS = {"shock_capturing": {"factor": 0.9, "beta": 1.0, "lagged": False}, "background_diffusion": BLOCK}


def _doc(block=RDLS):
    doc = load_ymf(POROUS)
    subproblem(doc, DISC, "rdls")["stabilization"] = copy.deepcopy(block)
    return doc


def _split(doc):
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == DISC)
    entry["subproblems"] = [s for s in entry["subproblems"] if s["name"] != "flow"]
    return {s["name"]: s for s in split_problem(doc, DISC)["subproblems"]}


def test_the_block_is_resolved_and_a_block_with_only_it_has_no_method():
    assert resolve(RDLS) == {"method": "none", "shock_capturing": {"factor": 0.9, "beta": 1.0, "lagged": False},
                             "background_diffusion": {"factor": 0.01, "of": "φs", "beyond": "2 εr"}}
    assert resolve({"background_diffusion": BLOCK}) == {"method": "none", "background_diffusion": BLOCK}
    assert resolve({"method": "SUPG", "background_diffusion": BLOCK})["background_diffusion"] == BLOCK


@pytest.mark.parametrize("block, message", [
    ({"factor": 0.01, "of": "φs"}, "beyond is required"),
    ({"of": "φs", "beyond": "2 εr"}, "factor is required"),
    ({"factor": -1, "of": "φs", "beyond": "1"}, "negative"),
    ({"factor": 0.01, "of": "φs", "beyond": "1", "width": 2}, "no key width"),
    ({"factor": "x", "of": "φs", "beyond": "1"}, "not a number"),
    ("0.01", "a block of factor, of, beyond"),
])
def test_a_background_diffusion_that_does_not_make_sense_is_refused(block, message):
    with pytest.raises(StabilizationError, match=message):
        resolve({"background_diffusion": block})


def test_the_graph_and_entropy_methods_do_not_read_it():
    with pytest.raises(StabilizationError, match="does not read background_diffusion"):
        resolve({"method": "entropy_viscosity", "background_diffusion": BLOCK})


def test_the_split_states_the_viscosity_as_the_generator_wrote_it():
    stab = _split(_doc())["rdls"]["stabilization"]
    assert stab["background_diffusion"] == {
        "factor": 0.01, "of": "φs", "beyond": "2 εr", "mesh_symbols": ["h_e"],
        "coefficient": "0.01*h_e*numpy.select([numpy.less(1.5*h, numpy.absolute(φs)),True], [1,0], default=numpy.nan)"}
    assert stab["method"] == "none" and stab["shock_capturing"]["factor"] == 0.9
    assert "background_diffusion" not in _split(load_ymf(POROUS))["rdls"].get("stabilization", {})


def test_the_field_must_be_one_the_sub_problem_reads():
    with pytest.raises(SymbolicError, match="background_diffusion.of is 'ψ'"):
        _split(_doc({"background_diffusion": dict(BLOCK, of="ψ")}))


def test_the_band_is_an_expression_of_the_binds():
    with pytest.raises(SymbolicError, match="background_diffusion.beyond"):
        _split(_doc({"background_diffusion": dict(BLOCK, beyond="2 nonsense")}))


def test_the_word_is_checked_on_load_and_survives_the_archive(tmp_path):
    doc = _doc()
    check(doc)
    path = tmp_path / "bd.ymf"
    closure.write(path, doc, {})
    again, _, _ = closure.load(path)
    assert subproblem(again, DISC, "rdls")["stabilization"]["background_diffusion"] == BLOCK
    realization = {"h": 0.0322}
    assert closure.input_digest(again, DISC, realization) == closure.input_digest(doc, DISC, realization)
    assert closure.input_digest(load_ymf(POROUS), DISC, realization) != closure.input_digest(doc, DISC, realization)
    bad = _doc({"background_diffusion": dict(BLOCK, extra=1)})
    with pytest.raises(Exception, match="extra|background"):
        check(bad)


def test_ufl_names_the_refusal():
    pytest.importorskip("ufl")
    from ymf.symbolic.ufl import UFLRefusal, forms
    with pytest.raises(UFLRefusal, match="background_diffusion|split"):
        forms(_doc(), DISC)
