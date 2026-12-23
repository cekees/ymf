"""The captured legacy models (src/ymf/library/legacy, C50 capture round) read and classify.

Each spec is the strong form of one hand-written proteus coefficient class. Here: it parses, it has the header naming the
class it was captured from, and ymf turns it into an ADR form whose equations are the spec's unknowns in order. What the
spec *means* is checked in proteus (``test/capture``), where the legacy routine it was read from is evaluated on the same
random states while that code still exists.
"""
import os

import pytest

sympy = pytest.importorskip("sympy")
yaml = pytest.importorskip("yaml")

from ymf.library import legacy_specs  # noqa: E402
from ymf.symbolic.adr import adr_form  # noqa: E402
from ymf.symbolic.problem import strong_form_equations  # noqa: E402

SPECS = legacy_specs()


def test_the_library_is_not_empty():
    assert SPECS


@pytest.mark.parametrize("name", sorted(SPECS))
def test_the_spec_names_its_legacy_class(name):
    with open(SPECS[name], encoding="utf-8") as handle:
        header = [line for line in handle if line.startswith("#")]
    text = "".join(header)
    assert "legacy" in text.lower() and "f2cec7b6" in text, "%s: the header says which class and commit" % name


@pytest.mark.parametrize("name", sorted(SPECS))
def test_the_spec_classifies(name):
    with open(SPECS[name], encoding="utf-8") as handle:
        doc = yaml.safe_load(handle)
    strong = doc["model"]["strong_form"]
    space, residuals = strong_form_equations(doc)
    adr = adr_form(residuals, space)
    unknowns = [u["name"] if isinstance(u, dict) else u for u in strong["unknowns"]]
    assert adr["components"] == unknowns
    assert len(adr["equations"]) == len(unknowns)
    assert all(text.rstrip().endswith("= 0  in Ω") for text in strong["equations"]), \
        "equations end in '= 0  in Ω' (the proteus solve tests rewrite the tail)"
    terms = {key for eq in adr["equations"] for key in eq if key != "component"}
    assert terms, "%s classifies to no term at all" % name
