"""C51: a weak form states its stabilization as terms (``stabilization:`` on a weak form), additive to the schema, and
a runner's archive (``closure.write(..., weak_forms=True)``) is not ``closed`` while an output built from an ADR form
records no weak form."""

import re
from pathlib import Path

import pytest

pytest.importorskip("strictyaml")

from ymf import closure  # noqa: E402
from ymf.compose import load_composed  # noqa: E402
from ymf.schema import load_ymf  # noqa: E402
from ymf.references import YmfReferenceError  # noqa: E402
from ymf.state import STATES, owes_weak_form, reached  # noqa: E402
from ymf.stabilization import StabilizationError, of_weak_form, weak_check  # noqa: E402

EXAMPLES = Path(__file__).parent.parent / "examples"
KOVASZNAY = (EXAMPLES / "kovasznay_flow.ymf").read_text(encoding="utf-8")

#: what pro weak writes for a velocity-pressure SUPG/PSPG form (proteus.cli.weak)
ASGS = {
    "method": "ASGS", "tau": "element_size", "lagged": False, "shock_capturing": "none",
    "tau_formulas": {"tau_v": "1/(c_nu μ/h² + c_a ρ|v|/h + |ρ_t|)", "tau_p": "c_nu μ + c_a ρ|v| h + |ρ_t| h²"},
    "constants": {"c_nu": 4.0, "c_a": 2.0, "hFactor": 1.0},
    "symbols": {"h": "hFactor h_K, h_K the element diameter"},
    "terms": {"supg_pspg": "Σ_K τ_v ∫K R_m·(ρ (v·∇)w + ∇q) dx"},
}


def _kovasznay_with(block_text):
    """The Kovasznay example whose SUPG/PSPG weak form also states ``block_text`` (indented as a key of it)."""
    anchor = '      stabilization_method: "SUPG/PSPG"\n'
    assert anchor in KOVASZNAY
    return KOVASZNAY.replace(anchor, anchor + block_text)


STABILIZATION_TEXT = """      stabilization:
        method: ASGS
        tau: element_size
        lagged: false
        shock_capturing: none
        tau_formulas:
          tau_v: "1/(c_nu μ/h² + c_a ρ|v|/h + |ρ_t|)"
        constants:
          c_nu: 4.0
          c_a: 2.0
        symbols:
          h: "hFactor h_K"
        terms:
          supg_pspg: "Σ_K τ_v ∫K R_m·(ρ (v·∇)w + ∇q) dx"
"""


def _load(tmp_path, text):
    path = tmp_path / "k.ymf"
    path.write_text(text, encoding="utf-8")
    return load_composed(path, check_state=False)


def test_every_existing_weak_form_still_validates(tmp_path):
    for example in sorted(EXAMPLES.rglob("*.ymf")):
        text = example.read_text(encoding="utf-8")
        if "weak_forms:" in text:
            load_ymf(example)        # the schema, as before


def test_a_weak_form_may_state_its_stabilization_as_terms(tmp_path):
    doc = _load(tmp_path, _kovasznay_with(STABILIZATION_TEXT))
    weak = {w["label"]: w for w in doc["model"]["weak_forms"]}["stabilized_equal_order"]
    assert weak["stabilization"]["method"] == "ASGS"
    assert weak["stabilization"]["constants"] == {"c_nu": 4.0, "c_a": 2.0}
    # what the kernel generator reads is the stabilization block's own keys
    assert of_weak_form(weak) == {"method": "ASGS", "tau": "element_size", "lagged": False, "shock_capturing": None}


def test_a_weak_form_without_one_has_none():
    assert of_weak_form({"label": "x"}) is None


def test_weak_check_resolves_the_stabilization_block_and_returns_it():
    assert weak_check(ASGS) == {"method": "ASGS", "tau": "element_size", "lagged": False, "shock_capturing": None}
    shock = dict(ASGS, shock_capturing={"factor": 0.5, "beta": 1.5, "reference": 1.0, "lagged": True})
    assert weak_check(shock)["shock_capturing"] == {"factor": 0.5, "beta": 1.5, "reference": 1.0, "lagged": True}


@pytest.mark.parametrize("change, message", [
    ({"method": "GLS"}, "stabilization GLS: ymf knows"),
    ({"tau": "h"}, "tau: h is not one of metric, element_size"),
    ({"lagged": "maybe"}, "'maybe' is not true or false"),
    ({"shock_capturing": {"factor": -1.0}}, "factor: -1 is negative"),
    ({"terms": {}}, "adds terms to the bilinear form"),
    ({"terms": {"t": " "}}, "terms.*is empty"),
    ({"tau_formulas": {"tau": ""}}, "tau_formulas.*is empty"),
    ({"constants": {"c": "two"}}, "'two' is not a number"),
    ({"symbols": {"h": ""}}, "symbols.*is empty"),
])
def test_a_stabilization_that_does_not_make_sense_is_refused(change, message):
    with pytest.raises(StabilizationError, match=message):
        weak_check(dict(ASGS, **change))


def test_galerkin_states_none_and_no_terms():
    assert weak_check({"method": "none"}) == {"method": "none"}
    with pytest.raises(StabilizationError, match="none does not read tau"):
        weak_check({"method": "none", "tau": "element_size"})


def test_the_loader_refuses_a_block_that_does_not_make_sense(tmp_path):
    bad = STABILIZATION_TEXT.replace("method: ASGS", "method: GLS")
    path = tmp_path / "k.ymf"
    path.write_text(_kovasznay_with(bad), encoding="utf-8")
    with pytest.raises(YmfReferenceError, match=r"weak_forms\[stabilized_equal_order\].stabilization.method: stabilization GLS"):
        load_composed(path)


def test_the_schema_refuses_an_unknown_key_in_the_block(tmp_path):
    bad = STABILIZATION_TEXT + "        zeta: 3\n"
    path = tmp_path / "k.ymf"
    path.write_text(_kovasznay_with(bad), encoding="utf-8")
    with pytest.raises(Exception, match="zeta|unexpected key"):
        load_ymf(path)


# --- the state a runner writes -----------------------------------------------------------------------------------


def _spec_with_outputs(tmp_path, weak, first="adr_to_discrete"):
    """The Kovasznay spec closed with a fake output per planned key; ``weak`` puts a weak form on each; ``first`` is
    the step that says how it was discretized (a split discretization's is ``dispatch``)."""
    spec = load_composed(_write(tmp_path, KOVASZNAY), check_state=False)
    outputs = {}
    for key, name, realization in closure.planned_outputs(spec):
        steps = {"strong_to_adr": {"by": "x"}, first: {"by": "x"}}
        if weak:
            steps["discrete_to_weak"] = {"by": "x", "weak_form": {"label": "w"}}
        outputs[key] = {"realization": realization, "transformations": steps}
    return spec, outputs


def _write(tmp_path, text):
    path = tmp_path / "k.ymf"
    path.write_text(text, encoding="utf-8")
    return path


def test_an_output_owes_a_weak_form_when_it_solved_an_adr_form_and_records_none():
    assert owes_weak_form({"transformations": {"adr_to_discrete": {}}})
    assert not owes_weak_form({"transformations": {"adr_to_discrete": {}, "discrete_to_weak": {}}})
    assert owes_weak_form({"transformations": {"dispatch": {}}})          # a split output owes it too (C51 round 2)
    assert not owes_weak_form({"transformations": {"dispatch": {}, "discrete_to_weak": {}}})
    assert not owes_weak_form({})


def test_a_runner_does_not_claim_closed_without_the_weak_form(tmp_path):
    spec, outputs = _spec_with_outputs(tmp_path, weak=False)
    document = dict(spec, outputs=outputs)
    # a loader reads an archive from before the record as it declares itself ...
    assert reached(document)[0] == "closed"
    # ... a runner asks for the weak form, and the output without one keeps the archive at discretized
    state, why = reached(document, weak_forms=True)
    assert state == "discretized"
    assert "records no weak form (transformations.discrete_to_weak)" in why
    path = tmp_path / "a.archive.ymf"
    closure.write(path, spec, outputs)                            # a writer that does not record it: as before
    assert re.search(r"^ymf_state: closed$", path.read_text(encoding="utf-8"), re.M)
    closure.write(path, spec, outputs, weak_forms=True)           # a runner that does
    assert re.search(r"^ymf_state: discretized$", path.read_text(encoding="utf-8"), re.M)


@pytest.mark.parametrize("first", ["adr_to_discrete", "dispatch"])
def test_a_split_discretizations_output_owes_its_weak_form_as_an_adr_one_does(tmp_path, first):
    spec, outputs = _spec_with_outputs(tmp_path, weak=False, first=first)
    assert reached(dict(spec, outputs=outputs), weak_forms=True)[0] == "discretized"
    spec, outputs = _spec_with_outputs(tmp_path, weak=True, first=first)
    assert reached(dict(spec, outputs=outputs), weak_forms=True) == ("closed", "")


def test_with_its_weak_form_the_archive_is_closed(tmp_path):
    spec, outputs = _spec_with_outputs(tmp_path, weak=True)
    assert reached(dict(spec, outputs=outputs), weak_forms=True) == ("closed", "")
    path = tmp_path / "a.archive.ymf"
    closure.write(path, spec, outputs, weak_forms=True)
    assert re.search(r"^ymf_state: closed$", path.read_text(encoding="utf-8"), re.M)
    _, kept, _ = closure.load(path)
    assert set(kept) == set(outputs)


def test_an_old_archive_that_declares_closed_still_loads(tmp_path):
    spec, outputs = _spec_with_outputs(tmp_path, weak=False)
    path = tmp_path / "old.archive.ymf"
    closure.write(path, spec, outputs, weak_forms=True)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("ymf_state: discretized", "ymf_state: closed"), encoding="utf-8")
    _, kept, _ = closure.load(path)              # the loader's check does not ask for the weak form
    assert set(kept) == set(outputs)


def test_the_states_are_unchanged():
    assert STATES == ("abstract", "well-posed", "discretized", "closed")
