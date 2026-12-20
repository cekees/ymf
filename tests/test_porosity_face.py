"""The porosity convention of a Dirichlet face term (C18/C5): ``porosity_face: omitted | included`` on a condition.

A porous momentum equation with ``theta grad p`` integrates by parts to ``theta p n`` on the boundary, so the consistent face
term of a pressure condition is ``theta n (p_bc - p)``; Proteus's kernels (and the engine, whose ``vms_faces.h`` divides by
theta to match) use ``n (p_bc - p)``. The spec states it: ``omitted`` (the default) or ``included``."""

import copy
from pathlib import Path

import pytest

pytest.importorskip("strictyaml")
pytest.importorskip("sympy")

from ymf.references import YmfReferenceError, resolve  # noqa: E402
from ymf.schema import load_ymf  # noqa: E402
from ymf.symbolic.split import split_problem  # noqa: E402

TWO_PHASE = Path(__file__).parent / "fixtures" / "two_phase"


def _load(name):
    from ymf.compose import load_composed
    return load_composed(TWO_PHASE / name)


def _dirichlet(doc, sub):
    split = split_problem(doc, "level_set_five")
    record = next(s for s in split["subproblems"] if s["name"] == sub)
    return [bc for bc in record["boundary_conditions"] if bc["type"] == "dirichlet"]


def _pressure(doc):
    """The pressure condition of the atmosphere set, which the tank's top applies."""
    return next(bc for bc in doc["model"]["strong_form"]["condition_sets"]["atmosphere"]
                if bc["variable"] == "p" and bc["type"] == "dirichlet")


def test_a_porous_sub_problem_states_the_default_on_every_dirichlet_face():
    doc = _load("dambreak_porous.ymf")
    flow = _dirichlet(doc, "flow")
    assert flow and all(bc["porosity_face"] == "omitted" for bc in flow)


def test_a_model_without_porosity_is_unchanged():
    doc = _load("dambreak.ymf")
    assert all("porosity_face" not in bc for sub in ("flow", "vof") for bc in _dirichlet(doc, sub))


def test_included_is_carried_to_the_condition_it_names():
    doc = _load("dambreak_porous.ymf")
    _pressure(doc)["porosity_face"] = "included"
    resolve(doc)
    flow = _dirichlet(doc, "flow")
    assert [bc["porosity_face"] for bc in flow if bc["variable"] == "p"] == ["included"]
    assert all(bc["porosity_face"] == "omitted" for bc in flow if bc["variable"] != "p")


def test_a_word_that_is_not_one_is_refused_by_name():
    doc = _load("dambreak_porous.ymf")
    _pressure(doc)["porosity_face"] = "weighted"
    with pytest.raises(YmfReferenceError, match="porosity_face weighted is not one of omitted, included"):
        resolve(doc)


def test_it_is_refused_without_a_porosity_and_on_a_condition_that_imposes_no_value():
    doc = _load("dambreak.ymf")
    _pressure(doc)["porosity_face"] = "included"
    with pytest.raises(YmfReferenceError, match="model has no coefficient with role porosity"):
        resolve(doc)
    doc = _load("dambreak_porous.ymf")
    sets = doc["model"]["strong_form"]["condition_sets"]
    bc = next(bc for members in sets.values() for bc in members if bc["type"] in ("neumann", "open"))
    bc["porosity_face"] = "omitted"
    with pytest.raises(YmfReferenceError, match="weights the face term of a Dirichlet condition"):
        resolve(doc)
