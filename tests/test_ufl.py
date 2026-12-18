"""C53: a spec's ADR classification emitted as UFL forms (``ymf.symbolic.ufl``).

Pure Python: ``fenics-ufl`` builds and differentiates the forms, and the taus are evaluated by substituting numbers for
the geometry. Solving them (dolfinx) is outside CI; the numbers are in the pull request that added this.
"""

import copy
from pathlib import Path

import pytest

pytest.importorskip("ufl")
pytest.importorskip("sympy")
pytest.importorskip("strictyaml")

import numpy as np  # noqa: E402
import ufl  # noqa: E402
from ufl.algorithms import compute_form_data  # noqa: E402
from ufl.algorithms.analysis import extract_coefficients, extract_constants  # noqa: E402

from ymf.compose import load_composed  # noqa: E402
from ufl.algorithms.analysis import extract_type  # noqa: E402
from ufl.geometry import FacetArea  # noqa: E402

from ymf.symbolic.language import SymbolicError  # noqa: E402
from ymf.symbolic.ufl import CONSTANTS, UFLRefusal, finite_elements, forms  # noqa: E402

HERE = Path(__file__).parent
EXAMPLES = HERE.parent / "examples"
PE1000 = HERE / "fixtures" / "ufl" / "adr_supg_pe1000.ymf"
MIXED = HERE / "fixtures" / "ufl" / "poisson_mixed_bc.ymf"


def load(path):
    return load_composed(path)


def example(name):
    return load(EXAMPLES / (name + ".ymf"))


def lowered(form):
    """The form through UFL's own preprocessing (pullbacks, integral scaling): what a form compiler starts from."""
    return compute_form_data(form, do_apply_function_pullbacks=True, do_apply_integral_scaling=True,
                             do_apply_geometry_lowering=False)


FIVE = [
    ("poisson", EXAMPLES / "poisson.ymf", "P1_linear", False),
    ("heat_equation", EXAMPLES / "heat_equation.ymf", "P1_backward_euler", True),
    ("nonlinear_diffusion", EXAMPLES / "nonlinear_diffusion.ymf", "P1", False),
    ("adr_supg_pe1000", PE1000, "P1_supg", False),
    ("kovasznay_taylor_hood", EXAMPLES / "kovasznay_flow.ymf", "taylor_hood", False),
    ("kovasznay_supg_pspg", EXAMPLES / "kovasznay_flow.ymf", "equal_order_p1", False),
]


@pytest.mark.parametrize("label,path,discretization,transient", FIVE, ids=[c[0] for c in FIVE])
def test_the_forms_build_and_differentiate(label, path, discretization, transient):
    f = forms(load(path), discretization)
    assert [a.number() for a in f.F.arguments()] == [0]          # a residual: linear in the test function
    assert sorted(a.number() for a in f.J.arguments()) == [0, 1]  # its Jacobian: test and trial
    assert lowered(f.J).integral_data and lowered(f.F).integral_data
    constants = extract_constants(f.F)
    assert (f.dt in constants and f.u_n in extract_coefficients(f.F)) == transient
    assert (f.time is not None) == transient
    assert f.dirichlet, "every one of these has Dirichlet data"
    assert all(d["tags"] is None and d["where"] is None for d in f.dirichlet)   # the whole boundary
    assert all(isinstance(d["code"], str) for d in f.dirichlet)


def test_dirichlet_data_of_a_vector_unknown_is_per_component_with_its_subspace_path():
    f = forms(example("kovasznay_flow"), "taylor_hood")
    assert [(d["component"], d["path"]) for d in f.dirichlet] == [("v_0", [0, 0]), ("v_1", [0, 1])]
    assert f.unknowns == {"v": ["v_0", "v_1"], "p": ["p"]}
    assert f.up_to_constant == ["p"]
    assert [(e["unknown"], e["family"], e["order"]) for e in f.elements] == [("v", "CG", 2), ("p", "CG", 1)]
    assert set(f.exact) == {"v_0", "v_1", "p"}


def test_the_steady_form_has_no_mass_line_and_the_transient_one_does():
    steady = forms(example("poisson"), "P1_linear")
    assert f_constants(steady) == []
    heat = forms(example("heat_equation"), "P1_backward_euler")
    assert heat.dt in f_constants(heat) and heat.dt_value == 1.0 and heat.time == [0.0, 50.0]
    # Kovasznay writes rho dv/dt and is solved steadily: that term is dropped, not emitted with a dt
    kov = forms(example("kovasznay_flow"), "taylor_hood")
    assert f_constants(kov) == []


def f_constants(f):
    return list(extract_constants(f.F))


def test_the_galerkin_form_has_the_by_parts_boundary_term_of_the_advective_flux():
    f = forms(load(PE1000), "P1_supg")
    kinds = {i.integral_type() for i in f.F.integrals()}
    assert kinds == {"cell", "exterior_facet"}
    # no advection (poisson): no boundary integral at all
    assert {i.integral_type() for i in forms(example("poisson"), "P1_linear").F.integrals()} == {"cell"}


def test_neumann_and_robin_on_tagged_regions_integrate_over_their_own_facets_and_dirichlet_stays_data():
    f = forms(load(MIXED), "P2")
    assert [(d["component"], d["tags"], d["where"]) for d in f.dirichlet] == [("u", [1, 4], None)]
    facet_ids = sorted(i.subdomain_id() for i in f.F.integrals() if i.integral_type() == "exterior_facet")
    assert facet_ids == [2, 3]                    # the right (neumann) and the top (robin); nothing on the walls
    lowered(f.J)


def test_a_neumann_region_chosen_by_a_predicate_is_refused_with_the_way_out():
    doc = example("poisson")
    doc["model"]["strong_form"]["boundary_regions"] = [{"name": "all_boundaries", "where": "x = 0"}]
    doc["model"]["strong_form"]["boundary_conditions"][0]["type"] = "neumann"
    with pytest.raises(UFLRefusal, match="tags"):
        forms(doc, "P1_linear")


# --- the taus are the ones Proteus records ----------------------------------------------------------------------------


def _tau(f, name, values):
    K = ufl.JacobianInverse(f.mesh)
    h = ufl.CellDiameter(f.mesh)
    return float(ufl.replace(f.tau[name], {K: ufl.as_matrix(values["K"].tolist()), h: values["h"]}))


GEOMETRY = {"K": np.array([[2.0, 0.3], [0.1, 4.0]]), "h": 0.17}


def test_the_scalar_metric_tau_is_the_recorded_formula():
    """tau = 1/sqrt(vGv + CI nu^2 G:G + 4 r'^2 + 4 m_t'^2 + 1e-8), CI = 36^2 (proteus.ADRProblem._supg_record)."""
    f = forms(load(PE1000), "P1_supg")
    G = GEOMETRY["K"].T @ GEOMETRY["K"]
    b, nu = np.array([1.0, 0.5]), 1.0e-3
    expected = 1.0 / np.sqrt(b @ G @ b + 36.0 ** 2 * nu ** 2 * np.sum(G * G) + 1e-8)
    assert _tau(f, "tau", GEOMETRY) == pytest.approx(expected, rel=1e-12)
    assert CONSTANTS["CI"] == 36.0 ** 2


def test_the_metric_tau_depends_on_the_local_vertex_order_and_the_element_size_tau_does_not():
    """G = K^T K is the metric of the *reference* simplex, which is not equilateral: the same triangle with its vertices
    listed in another order has another G, so another tau (dolfinx and Firedrake number a mesh's local vertices
    differently: Pe 1000 SUPG P1 at 16 cells 2.631e-3 against 2.404e-3, and the same with ``tau: element_size``)."""
    f = forms(load(PE1000), "P1_supg")
    fh = forms(load(PE1000), "P1_supg", stabilization={"method": "SUPG", "tau": "element_size"})
    x = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.05]])
    taus, taus_h = [], []
    for order in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
        v = x[order]
        J = np.column_stack([v[1] - v[0], v[2] - v[0]])
        geometry = {"K": np.linalg.inv(J), "h": 0.1}
        taus.append(_tau(f, "tau", geometry))
        taus_h.append(_tau(fh, "tau", geometry))
    assert (max(taus) - min(taus)) / max(taus) > 1e-2
    assert max(taus_h) == min(taus_h)


def test_the_scalar_element_size_tau():
    f = forms(load(PE1000), "P1_supg", stabilization={"method": "SUPG", "tau": "element_size"})
    h, b, nu = GEOMETRY["h"], np.array([1.0, 0.5]), 1.0e-3
    expected = 1.0 / (2.0 * np.linalg.norm(b) / h + 4.0 * nu / h ** 2 + 1e-8)
    assert _tau(f, "tau", GEOMETRY) == pytest.approx(expected, rel=1e-12)


def _velocity_at(f, v):
    """The ASGS taus with the iterate's velocity put in (steady, so the pressure does not enter them)."""
    K = ufl.JacobianInverse(f.mesh)
    h = ufl.CellDiameter(f.mesh)
    swap = {K: ufl.as_matrix(GEOMETRY["K"].tolist()), h: GEOMETRY["h"], f.u: ufl.as_vector([v[0], v[1], 0.0])}
    return {k: float(ufl.replace(t, swap)) for k, t in f.tau.items()}


def test_the_velocity_pressure_metric_taus_are_the_recorded_formulas():
    """tau_v = 1/sqrt(Ct A0^2 + a.Ga + 1e-12 + Cd nu^2 G:G), tau_p = 1/(eps trG tau_v), a = rho v, A0 = 0 (steady)."""
    f = forms(example("kovasznay_flow"), "equal_order_p1")
    v = np.array([0.3, -0.2])
    rho, mu = 1.0, 0.025
    G = GEOMETRY["K"].T @ GEOMETRY["K"]
    tau_v = 1.0 / np.sqrt((rho * v) @ G @ (rho * v) + 1e-12 + CONSTANTS["Cd"] * mu ** 2 * np.sum(G * G))
    got = _velocity_at(f, v)
    assert got["tau_v"] == pytest.approx(tau_v, rel=1e-12)
    assert got["tau_p"] == pytest.approx(1.0 / (np.trace(G) * tau_v), rel=1e-12)
    assert (CONSTANTS["Ct"], CONSTANTS["Cd"], CONSTANTS["epsilon"]) == (4.0, 36.0, 1.0)


def test_the_velocity_pressure_element_size_taus():
    f = forms(example("kovasznay_flow"), "equal_order_p1", stabilization={"method": "ASGS", "tau": "element_size"})
    v = np.array([0.3, -0.2])
    h, rho, mu = GEOMETRY["h"], 1.0, 0.025
    got = _velocity_at(f, v)
    nrm = np.linalg.norm(v)
    assert got["tau_v"] == pytest.approx(1.0 / (4.0 * mu / h ** 2 + 2.0 * rho * nrm / h), rel=1e-12)
    assert got["tau_p"] == pytest.approx(4.0 * mu + 2.0 * rho * nrm * h, rel=1e-12)


def test_lagged_takes_the_advective_velocity_of_tau_from_the_previous_level():
    now = forms(load(PE1000), "P1_supg", stabilization={"method": "SUPG", "tau": "metric", "lagged": False})
    lag = forms(load(PE1000), "P1_supg", stabilization={"method": "SUPG", "tau": "metric", "lagged": True})
    # the advection here is linear, so v does not name u at all: the lag shows in the Navier-Stokes tau
    assert now.u not in extract_coefficients(now.tau["tau"])
    ns = forms(example("kovasznay_flow"), "equal_order_p1")
    ns_lag = forms(example("kovasznay_flow"), "equal_order_p1",
                   stabilization={"method": "ASGS", "tau": "metric", "lagged": True})
    assert ns.u in extract_coefficients(ns.tau["tau_v"])
    assert ns_lag.u not in extract_coefficients(ns_lag.tau["tau_v"])
    assert ns_lag.u_n in extract_coefficients(ns_lag.tau["tau_v"])
    assert lag.stabilization["lagged"] is True
    lowered(ns_lag.J)


def test_shock_capturing_adds_its_viscosity_and_still_differentiates():
    block = {"method": "SUPG", "tau": "metric",
             "shock_capturing": {"factor": 0.5, "beta": 1.5, "reference": 1.0, "lagged": False}}
    f = forms(load(PE1000), "P1_supg", stabilization=block)
    assert "nu_sc" in f.tau
    lowered(f.J)
    lagged = forms(load(PE1000), "P1_supg",
                   stabilization=dict(block, shock_capturing={"factor": 0.5, "lagged": True}))
    assert f.u_n not in extract_coefficients(f.F) and lagged.u_n in extract_coefficients(lagged.F)
    classical = forms(load(PE1000), "P1_supg", stabilization={"method": "SUPG", "tau": "element_size",
                                                              "shock_capturing": {"factor": 0.5}})
    lowered(classical.J)


def test_the_stabilization_is_read_from_the_spec():
    assert forms(load(PE1000), "P1_supg").stabilization["method"] == "SUPG"
    assert forms(example("kovasznay_flow"), "equal_order_p1").stabilization["method"] == "ASGS"   # prose SUPG/PSPG
    assert forms(example("kovasznay_flow"), "taylor_hood").stabilization["method"] == "none"
    galerkin = forms(load(PE1000), "P1_supg", stabilization="none")
    assert galerkin.tau == {} and galerkin.F is galerkin.F_galerkin


def test_the_boundary_conditions_robin_and_neumann_become_boundary_integrals():
    doc = example("poisson")
    doc["model"]["strong_form"]["boundary_conditions"] = [
        {"region": "all_boundaries", "variable": "u", "type": "robin", "alpha": "1.0", "beta": "1.0", "value": 0.0}]
    f = forms(doc, "P1_linear")
    assert {i.integral_type() for i in f.F.integrals()} == {"cell", "exterior_facet"}
    assert f.dirichlet == []
    doc["model"]["strong_form"]["boundary_conditions"][0].update(type="neumann")
    doc["model"]["strong_form"]["boundary_conditions"][0].pop("alpha")
    doc["model"]["strong_form"]["boundary_conditions"][0].pop("beta")
    assert {i.integral_type() for i in forms(doc, "P1_linear").F.integrals()} == {"cell", "exterior_facet"}


# --- what UFL cannot say is refused by name ---------------------------------------------------------------------------


def _with(doc, name, **changes):
    doc = copy.deepcopy(doc)
    entry = next(e for e in doc["solution_paths"]["discretizations"] if e["name"] == name)
    entry.update(changes)
    return doc


@pytest.mark.parametrize("method,word", [
    ("entropy_viscosity", "entropy viscosity"),
    ("graph_viscosity_smoothness", "graph viscosity"),
    ("graph_viscosity_entropy_residual", "graph viscosity"),
])
def test_algebraic_methods_are_refused_by_name(method, word):
    with pytest.raises(UFLRefusal, match=word):
        forms(load(PE1000), "P1_supg", stabilization={"method": method})
    with pytest.raises(UFLRefusal, match=word):
        forms(_with(load(PE1000), "P1_supg", stabilization={"method": method}), "P1_supg")


def test_fct_is_refused():
    doc = _with(load(PE1000), "P1_supg", scheme="graph_viscosity_convex_limiting")
    with pytest.raises(UFLRefusal, match="FCT"):
        forms(doc, "P1_supg")


def test_exact_cut_cells_are_refused():
    doc = _with(load(PE1000), "P1_supg", regularize={"heaviside": {"by": "exact_cut_cells"}})
    with pytest.raises(UFLRefusal, match="exact_cut_cells"):
        forms(doc, "P1_supg")


def test_a_split_discretization_is_refused_as_a_whole_and_the_coupling_is_named():
    doc = _with(load(PE1000), "P1_supg", subproblems=[{"name": "a"}, {"name": "b", "lags": {"v": {"via": "a"}}}])
    with pytest.raises(UFLRefusal, match=r"split into sub-problems \(a, b\).*b reads v via a.*coupling"):
        forms(doc, "P1_supg")
    with pytest.raises(UFLRefusal, match="not split"):
        forms(load(PE1000), "P1_supg", subproblem="a")


def test_a_handwritten_mprans_kernel_is_refused():
    doc = _with(load(PE1000), "P1_supg", proteus_modules={"physics": "proteus.mprans.RANS2P", "numerics": "proteus.mprans.RANS2P"})
    with pytest.raises(UFLRefusal, match="mprans"):
        forms(doc, "P1_supg")


def test_a_time_stepper_that_is_not_backward_euler_is_refused():
    doc = _with(example("heat_equation"), "P1_backward_euler",
                discretization={"time_integration": "ssp_rk3", "dt": 1.0})
    with pytest.raises(UFLRefusal, match="ssp_rk3"):
        forms(doc, "P1_backward_euler")


def test_supg_on_a_velocity_pressure_system_and_other_wiring_refusals():
    with pytest.raises(UFLRefusal, match="ASGS"):
        forms(example("kovasznay_flow"), "equal_order_p1", stabilization="SUPG")
    with pytest.raises(UFLRefusal, match="no diffusion|diffusion term"):
        doc = copy.deepcopy(load(PE1000))
        doc["model"]["strong_form"]["equations"] = ["∇·(b u) = f  in Ω"]
        forms(doc, "P1_supg")
    with pytest.raises(UFLRefusal, match="shock_capturing"):
        forms(example("kovasznay_flow"), "equal_order_p1",
              stabilization={"method": "ASGS", "shock_capturing": {"factor": 0.5}})


def test_a_discretization_without_an_element_says_so():
    doc = copy.deepcopy(example("poisson"))
    doc["solution_paths"]["discretizations"][0].pop("finite_element")
    with pytest.raises(UFLRefusal, match="finite_element"):
        forms(doc, "P1_linear")
    with pytest.raises(UFLRefusal, match="no discretization named"):
        finite_elements(example("poisson"), "nope")


# ------------------------------------------------------------------------------------------------------------------
# round 2: split sub-problems
# ------------------------------------------------------------------------------------------------------------------

TRACER = HERE / "fixtures" / "ufl" / "split_flow_tracer.ymf"


def test_each_sub_problem_has_its_own_form_and_the_known_field_is_a_coefficient():
    doc = load(TRACER)
    flow, tracer = forms(doc, "split", subproblem="flow"), forms(doc, "split", subproblem="tracer")
    assert flow.subproblem == "flow" and flow.known == {} and flow.reads == {}
    assert flow.up_to_constant == ["p"] and [d["component"] for d in flow.dirichlet] == ["v_0", "v_1"]
    assert flow.time == [0.0, 1.0] and flow.stabilization["method"] == "none"
    assert list(flow.unknowns) == ["v", "p"] and [e["order"] for e in flow.elements] == [2, 1]
    # the tracer's unknown is c alone; v is a Coefficient of its own (P1 vector) that F reads, J does not differentiate
    assert list(tracer.unknowns) == ["c"] and sorted(tracer.known) == ["v"]
    assert tracer.reads["v"]["via"] == "flow" and tracer.reads["v"]["at"] == "current_step"
    assert tracer.known["v"] in extract_coefficients(tracer.F)
    assert tracer.known["v"] not in [tracer.u, tracer.u_n]
    assert tracer.stabilization["method"] == "SUPG" and "tau" in tracer.tau
    assert [a.number() for a in tracer.F.arguments()] == [0]
    assert sorted(a.number() for a in tracer.J.arguments()) == [0, 1]
    assert lowered(tracer.J).integral_data and lowered(flow.J).integral_data
    assert len(extract_coefficients(tracer.J)) == len(extract_coefficients(tracer.F))


def test_a_driver_passes_the_known_field_it_has_and_a_stray_one_is_refused():
    doc = load(TRACER)
    domain = ufl.Mesh(_basix_free_vector_element())
    V = ufl.FunctionSpace(domain, _basix_free_vector_element())
    mine = ufl.Coefficient(V)
    f = forms(doc, "split", subproblem="tracer", known={"v": mine})
    assert f.known["v"] is mine and mine in extract_coefficients(f.F)
    with pytest.raises(UFLRefusal, match="reads v"):
        forms(doc, "split", subproblem="tracer", known={"v": mine, "q": mine})
    with pytest.raises(UFLRefusal, match="reads none"):
        forms(doc, "split", subproblem="flow", known={"v": mine})
    with pytest.raises(UFLRefusal, match="no sub-problem named"):
        forms(doc, "split", subproblem="nope")


def _basix_free_vector_element():
    from ymf.symbolic.ufl import _element
    return _element(ufl.Cell("triangle"), "CG", 1, (2,))


def test_a_sub_problem_form_has_the_equations_the_whole_problems_has_for_the_same_unknowns():
    # the tracer alone, as one problem: the split reader reads ymf's plain data back, the whole reader the sympy
    doc = load(TRACER)
    t = forms(doc, "split", subproblem="tracer")
    solo = copy.deepcopy(doc)
    sf = solo["model"]["strong_form"]
    sf["unknowns"] = [u for u in sf["unknowns"] if u["name"] == "c"]
    sf["equations"] = [e for e in sf["equations"] if e["name"] == "transport"]
    sf["boundary_conditions"] = [b for b in sf["boundary_conditions"] if b["variable"] == "c"]
    sf["coefficients"]["v"] = {"formula": "(1, 0)"}
    entry = solo["solution_paths"]["discretizations"][0]
    entry.pop("subproblems")
    entry["finite_element"] = {"fields": {"family": "CG", "order": 1}}
    entry["stabilization"] = {"method": "SUPG", "tau": "metric", "lagged": True}
    whole = forms(solo, "split")
    # same terms: both have the SUPG tau, one Dirichlet component, the mass line and the same arguments
    assert whole.stabilization == t.stabilization and set(whole.tau) == set(t.tau)
    assert [d["component"] for d in whole.dirichlet] == [d["component"] for d in t.dirichlet] == ["c"]
    assert whole.time == t.time


def test_what_is_the_coupling_between_sub_problems_is_refused_by_name():
    doc = load(TRACER)
    entry = doc["solution_paths"]["discretizations"][0]
    entry["subproblems"][1]["lags"] = {"v": {"via": "flow", "at": "current_step"}}
    doc["model"]["strong_form"]["boundary_conditions"].append(
        {"region": "inlet", "variable": "c", "type": "dirichlet", "trace": {"of": "c", "via": "flow", "at": "previous_step"}})
    doc["model"]["strong_form"]["boundary_conditions"].pop(1)
    with pytest.raises(UFLRefusal, match="trace of c via sub-problem flow.*coupling"):
        forms(doc, "split", subproblem="tracer")


def test_the_two_phase_dam_breaks_sub_problems_say_what_they_cannot_emit():
    doc = load(HERE / "fixtures" / "two_phase" / "dambreak.ymf")
    with pytest.raises(UFLRefusal, match="split into sub-problems \\(flow, vof, ncls, rdls, mcorr\\).*coupling"):
        forms(doc)
    with pytest.raises(UFLRefusal, match="component restriction|restriction"):
        forms(doc, subproblem="flow")           # free slip: a condition on the normal component only
    # the level-set sub-problems read the others' fields as known ones and are forms
    ncls = forms(doc, subproblem="ncls")
    assert sorted(ncls.known) == ["v"] and ncls.stabilization["method"] == "none"
    mcorr = forms(doc, subproblem="mcorr")
    assert set(mcorr.known) == {"χh", "φ"} and "φc" in mcorr.unknowns


# ------------------------------------------------------------------------------------------------------------------
# round 2: weak (Nitsche) Dirichlet
# ------------------------------------------------------------------------------------------------------------------


def weak_poisson(form=None, penalty=None, order=None):
    doc = example("poisson")
    bc = doc["model"]["strong_form"]["boundary_conditions"][0]
    bc["imposed"] = "weak"
    if form:
        bc["form"] = form
    if penalty is not None:
        bc["penalty"] = penalty
    if order:
        doc["solution_paths"]["discretizations"][0]["finite_element"]["fields"]["order"] = order
    return doc


def test_a_weak_dirichlet_condition_is_a_form_and_leaves_no_data_to_set():
    strong, weak = forms(example("poisson"), "P1_linear"), forms(weak_poisson(), "P1_linear")
    assert strong.dirichlet and not strong.weak
    assert weak.dirichlet == []
    (w,) = weak.weak
    assert (w["component"], w["form"], w["sigma"], w["penalty_factor"], w["path"]) == ("u", "symmetric", 1.0, 1.0, [])
    assert w["penalty"] == 2.0 and w["code"] == "0.0"          # the exterior flux's own constant for a Poisson problem
    assert extract_type(weak.F, FacetArea) and not extract_type(strong.F, FacetArea)       # penalty / h_f
    assert [a.number() for a in weak.F.arguments()] == [0] and sorted(a.number() for a in weak.J.arguments()) == [0, 1]
    assert lowered(weak.J).integral_data and weak.F != strong.F


def test_the_penalty_is_the_stated_constant_or_proteus_own_scaled_by_the_degree():
    stated = forms(weak_poisson("symmetric", 10.0), "P1_linear").weak[0]
    assert stated["penalty"] == 10.0 and stated["penalty_factor"] == 1.0
    # an unstated penalty is the exterior flux of the form: 2 (Diffusion_*IPG_exterior); with advection 100 (SIPG),
    # 10 (NIPG), 2 (IIPG): Advection_DiagonalUpwind_Diffusion_*IPG_exterior
    assert forms(weak_poisson("nonsymmetric"), "P1_linear").weak[0]["sigma"] == -1.0
    assert forms(weak_poisson("incomplete"), "P1_linear").weak[0]["sigma"] == 0.0
    from ymf.symbolic.ufl import WEAK_DEFAULT_PENALTY
    assert WEAK_DEFAULT_PENALTY[True] == {"symmetric": 100.0, "nonsymmetric": 10.0, "incomplete": 2.0}
    assert WEAK_DEFAULT_PENALTY[False] == {"symmetric": 2.0, "nonsymmetric": 2.0, "incomplete": 2.0}
    pe = _with(load(PE1000), "P1_supg")
    pe["model"]["strong_form"]["boundary_conditions"][0].update(imposed="weak")
    assert forms(pe, "P1_supg").weak[0]["penalty"] == 100.0
    # the diffusion-only exterior flux scales the penalty by the diffusion's largest entry, the advective ones do not
    # (scale_penalty=1 in Diffusion_*IPG_exterior, the wrapper's default 0 in Advection_DiagonalUpwind_Diffusion_*)
    assert forms(weak_poisson("symmetric", 10.0), "P1_linear").weak[0]["scaled_by_diffusion"] is True
    assert forms(pe, "P1_supg").weak[0]["scaled_by_diffusion"] is False
    # degrees up to 2 keep the constant, above it p**2 (NF_base.penaltyOrderFactor)
    assert forms(weak_poisson("symmetric", 10.0, 2), "P1_linear").weak[0]["penalty_factor"] == 1.0
    assert forms(weak_poisson("symmetric", 10.0, 3), "P1_linear").weak[0]["penalty_factor"] == 9.0


def test_the_nitsche_terms_have_the_kinds_the_form_names():
    # symmetric and nonsymmetric differ only in the adjoint term's sign, incomplete drops it: the three forms' F differ
    # pairwise, and the symmetric one's Jacobian is symmetric in its arguments' roles (Poisson, a linear problem)
    f = {k: forms(weak_poisson(k, 10.0), "P1_linear") for k in ("symmetric", "nonsymmetric", "incomplete")}
    assert len({str(x.F) for x in f.values()}) == 3
    # the adjoint term is the one that dots the normal with the gradient of the test function: the incomplete form has
    # the consistency term's normal alone, the other two have both
    count = {k: str(x.F).count("n[") for k, x in f.items()}
    assert count["incomplete"] < count["symmetric"] == count["nonsymmetric"]


def test_a_weak_condition_integrates_over_its_own_facets_only():
    doc = load(MIXED)
    bc = doc["model"]["strong_form"]["boundary_conditions"][0]
    bc.update(imposed="weak", penalty=10.0)
    f = forms(doc, "P1")
    ids = sorted(i.subdomain_id() for i in f.F.integrals() if i.integral_type() == "exterior_facet")
    assert set(ids) >= {1, 2, 3, 4}                       # the weak region's tags carry the Nitsche terms
    assert f.dirichlet == [] and {w["region"] for w in f.weak} == {"fixed"} and f.weak[0]["tags"] == [1, 4]


def test_a_velocity_pressure_weak_condition_builds_with_the_pressure_adjoint_and_both_upwind_fluxes():
    doc = example("kovasznay_flow")
    for bc in doc["model"]["strong_form"]["boundary_conditions"]:
        bc.update(imposed="weak", penalty=10.0)
    lf = forms(doc, "taylor_hood")
    gd = forms(doc, "taylor_hood", weak_upwind="godunov")
    assert [w["component"] for w in lf.weak] == ["v_0", "v_1"] and lf.dirichlet == []
    assert lf.up_to_constant == ["p"] and lf.weak[0]["path"] == [0, 0] and lf.weak[1]["path"] == [0, 1]
    assert str(lf.F) != str(gd.F)
    for f in (lf, gd):
        assert lowered(f.J).integral_data
    with pytest.raises(UFLRefusal, match="lax_friedrichs or godunov"):
        forms(doc, "taylor_hood", weak_upwind="central")


def test_weak_conditions_that_have_no_form_here_are_refused():
    doc = weak_poisson()
    doc["solution_paths"]["discretizations"][0]["finite_element"]["fields"]["family"] = "DG"
    with pytest.raises(UFLRefusal, match="discontinuous space"):
        forms(doc, "P1_linear")
    inflow = weak_poisson()
    inflow["model"]["strong_form"]["boundary_conditions"][0]["only"] = "inflow"
    with pytest.raises(SymbolicError, match="only on inflow"):
        forms(inflow, "P1_linear")


# ---------------------------------------------------------------------------
# advecting_velocity (D13a): the transposed term of the conservative flux's adjoint
# ---------------------------------------------------------------------------

def _asgs_form(word):
    block = {"method": "ASGS", "tau": "metric"}
    if word is not None:
        block["advecting_velocity"] = word
    return forms(example("kovasznay_flow"), "equal_order_p1", stabilization=block)


def test_advecting_velocity_current_adds_the_transposed_term_and_is_the_default():
    default, current = _asgs_form(None), _asgs_form("current")
    lagged, lagged_df = _asgs_form("lagged"), _asgs_form("lagged_divergence_free")
    import re

    def text(f):
        return re.sub(r"i_\{\d+\}", "i", re.sub(r"_\d+\b", "_N", re.sub(r"Mesh #\d+", "Mesh", str(f.F))))
    assert text(default) == text(current)
    assert text(current) != text(lagged)
    assert lagged.u_n in extract_coefficients(lagged.F)


def test_advecting_velocity_is_checked_on_load():
    from ymf.stabilization import StabilizationError, resolve
    assert resolve({"method": "ASGS", "advecting_velocity": "lagged"})["advecting_velocity"] == "lagged"
    with pytest.raises(StabilizationError, match="advecting_velocity"):
        resolve({"method": "ASGS", "advecting_velocity": "frozen"})
    with pytest.raises(StabilizationError, match="does not read advecting_velocity"):
        resolve({"method": "SUPG", "advecting_velocity": "current"})


def test_lagged_and_lagged_divergence_free_emit_the_same_ufl():
    """The strong residual is conservative, div(rho a (x) v): for a frozen a its adjoint has no div(a) term (the reaction
    half -rho div(a) w of the split cancels the advective half +rho div(a) w), so the two words differ only in what
    Proteus implements."""
    import re

    def text(f):
        return re.sub(r"i_\{\d+\}", "i", re.sub(r"_\d+\b", "_N", re.sub(r"Mesh #\d+", "Mesh", str(f.F))))
    assert text(_asgs_form("lagged")) == text(_asgs_form("lagged_divergence_free"))


def test_the_frozen_velocity_test_function_is_the_adjoint_of_the_conservative_operator():
    """int w_i d_j(rho a_j v_i) = int v_i (-rho a_j d_j w_i) up to a boundary term d_j(rho a_j v_i w_i): symbolically, for
    arbitrary a, v, w, rho, so the SUPG test function of a frozen a is rho a.grad w with no div(a) term."""
    import sympy
    x, y = sympy.symbols("x y")
    X = (x, y)
    rho = sympy.Function("rho")(x, y)
    a = [sympy.Function("a%d" % j)(x, y) for j in range(2)]
    v = [sympy.Function("v%d" % i)(x, y) for i in range(2)]
    w = [sympy.Function("w%d" % i)(x, y) for i in range(2)]
    lhs = sum(w[i] * sympy.diff(rho * a[j] * v[i], X[j]) for i in range(2) for j in range(2))
    test_side = sum(v[i] * (-rho * a[j] * sympy.diff(w[i], X[j])) for i in range(2) for j in range(2))
    boundary = sum(sympy.diff(rho * a[j] * v[i] * w[i], X[j]) for i in range(2) for j in range(2))
    assert sympy.expand(lhs - test_side - boundary) == 0


# ---------------------------------------------------------------------------
# metric: reference | equilateral (C53 close-out, b)
# ---------------------------------------------------------------------------

def _normal(f):
    import re
    return re.sub(r"i_\{\d+\}", "i", re.sub(r"_\d+\b", "_N", re.sub(r"Mesh #\d+", "Mesh", str(f.F))))


@pytest.mark.parametrize("stab", [{"method": "ASGS", "tau": "metric"}], ids=["asgs"])
def test_metric_reference_is_the_default_and_emits_the_same_ufl(stab):
    unstated = forms(example("kovasznay_flow"), "equal_order_p1", stabilization=stab)
    stated = forms(example("kovasznay_flow"), "equal_order_p1", stabilization=dict(stab, metric="reference"))
    equilateral = forms(example("kovasznay_flow"), "equal_order_p1", stabilization=dict(stab, metric="equilateral"))
    assert _normal(unstated) == _normal(stated)
    assert _normal(equilateral) != _normal(stated)


def test_metric_equilateral_scalar_supg_changes_tau_too():
    ref = forms(load(PE1000), "P1_supg", stabilization={"method": "SUPG", "tau": "metric", "metric": "reference"})
    eq = forms(load(PE1000), "P1_supg", stabilization={"method": "SUPG", "tau": "metric", "metric": "equilateral"})
    assert _normal(ref) != _normal(eq)


def test_metric_is_checked_on_load_and_read_by_supg_and_asgs_only():
    from ymf.stabilization import StabilizationError, resolve
    assert resolve({"method": "SUPG", "metric": "equilateral"})["metric"] == "equilateral"
    assert resolve({"method": "ASGS", "metric": "reference"})["metric"] == "reference"
    with pytest.raises(StabilizationError, match="metric"):
        resolve({"method": "ASGS", "metric": "right"})
    with pytest.raises(StabilizationError, match="does not read metric"):
        resolve({"method": "entropy_viscosity", "metric": "equilateral"})


def test_metric_equilateral_is_refused_off_simplices():
    cell = ufl.Cell("quadrilateral")
    from ymf.symbolic.ufl import _element
    domain = ufl.Mesh(_element(cell, "CG", 1, (2,)))
    with pytest.raises(UFLRefusal, match="equilateral"):
        forms(example("kovasznay_flow"), "equal_order_p1", domain=domain,
              stabilization={"method": "ASGS", "tau": "metric", "metric": "equilateral"})


@pytest.mark.parametrize("dim", [2, 3])
def test_equilateral_metric_does_not_depend_on_the_vertex_order(dim):
    """G = K^T R^T R K with K = J^-1 of the right simplex: a vertex permutation leaves it alone (reference: it moves),
    and G h^2 = I on an equilateral element of edge h. R is the edge matrix of proteus's SubgridError.EQUILATERAL_R."""
    import itertools
    from ymf.symbolic.ufl import _EQUILATERAL_R
    R = np.array(_EQUILATERAL_R[dim])
    if dim == 2:
        assert np.allclose(R, [[1.0, 0.5], [0.0, 3 ** 0.5 / 2]])
    rng = np.random.default_rng(7)
    X = np.vstack([np.zeros(dim), rng.uniform(0.2, 1.5, (dim, dim)) + np.eye(dim)])

    def G(order, equilateral):
        P = X[list(order)]
        J = (P[1:] - P[0]).T
        K = np.linalg.inv(J)
        if equilateral:
            K = R @ K
        return K.T @ K
    perms = list(itertools.permutations(range(dim + 1)))
    ref = [G(p, False) for p in perms]
    eq = [G(p, True) for p in perms]
    assert max(np.abs(g - eq[0]).max() for g in eq) < 1e-12 * np.abs(eq[0]).max()
    assert max(np.abs(g - ref[0]).max() for g in ref) > 1e-2 * np.abs(ref[0]).max()
    Q = np.vstack([np.zeros(dim), R.T])          # an equilateral cell of edge 3
    h = 3.0
    Pq = h * Q
    Gq = np.linalg.inv((Pq[1:] - Pq[0]).T)
    Gq = (R @ Gq).T @ (R @ Gq)
    assert np.allclose(Gq * h ** 2, np.eye(dim))


# ---------------------------------------------------------------------------
# quadrilateral and hexahedral cells, and parallel (C53 close-out, c)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cellname, spec, disc, dim", [
    ("quadrilateral", "kovasznay_flow", "taylor_hood", 2),
    ("quadrilateral", "kovasznay_flow", "equal_order_p1", 2),
    ("hexahedron", "poisson_3d", "P2_quadratic", 3),
])
def test_forms_build_on_quadrilaterals_and_hexahedra(cellname, spec, disc, dim):
    """The forms are cell-agnostic (dolfinx runs them on Q1/Q2 cells, the same on 1 and 4 ranks: docs/ufl.md); the
    pure-UFL element stands in for basix here."""
    from ymf.symbolic.ufl import _element
    doc = example(spec) if spec == "kovasznay_flow" else load(Path(__file__).parent / "fixtures" / "ufl" / (spec + ".ymf"))
    domain = ufl.Mesh(_element(ufl.Cell(cellname), "CG", 1, (dim,)))
    f = forms(doc, disc, domain=domain)
    assert f.dim == dim and f.J is not None and len(f.F.integrals()) >= 1


# ---------------------------------------------------------------------------
# N1curl order 0: curl(curl(u)) + u = f, the four specs Proteus's HcurlProblem reads (C53 close-out, d)
# ---------------------------------------------------------------------------

HCURL = HERE / "fixtures" / "ufl"


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("imposed", ["strong", "weak"])
def test_n1curl_forms_from_the_hcurl_specs(dim, imposed):
    f = forms(load(HCURL / ("hcurl_curl_curl_%dd_%s.ymf" % (dim, imposed))), "N1curl_0")
    assert f.dim == dim and f.element.pullback is ufl.pullback.covariant_piola
    assert list(f.unknowns) == ["u"] and list(f.exact) == ["u_%d" % i for i in range(dim)]
    assert f.elements == [{"unknown": "u", "rank": 1, "family": "N1curl", "order": 0}]
    if imposed == "strong":
        # the circulations of g on the boundary edges are the driver's data; nothing of the condition is in F
        assert len(f.dirichlet) == 1 and not f.weak and f.dirichlet[0]["tangential"] is True
        assert len(f.dirichlet[0]["code"]) == dim and not f.known
        assert {i.integral_type() for i in f.F.integrals()} == {"cell"}
    else:
        assert not f.dirichlet and len(f.weak) == 1 and f.weak[0]["penalty"] == 1000.0
        assert f.weak[0]["form"] == "symmetric" and f.known["g"] in extract_coefficients(f.F)
        assert {i.integral_type() for i in f.F.integrals()} == {"cell", "exterior_facet"}


def test_n1curl_refuses_what_it_does_not_wire():
    doc = load(HCURL / "hcurl_curl_curl_2d_strong.ymf")
    bad = copy.deepcopy(doc)
    bad["solution_paths"]["discretizations"][0]["finite_element"]["fields"]["order"] = 1
    with pytest.raises(Exception, match="order|N1curl"):
        forms(bad, "N1curl_0")
    other = copy.deepcopy(doc)
    other["model"]["strong_form"]["equations"] = ["curl(curl(u)) + 2 u = f  in Ω"]
    with pytest.raises(UFLRefusal, match="curl\\(curl"):
        forms(other, "N1curl_0")
    nontan = copy.deepcopy(doc)
    nontan["model"]["strong_form"]["boundary_conditions"][0]["component"] = "normal"
    with pytest.raises(UFLRefusal, match="tangential"):
        forms(nontan, "N1curl_0")
