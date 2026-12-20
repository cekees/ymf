"""The words a spec states and a solver maps: ymf's vocabulary for model
families, sub-problem roles, discretization options and coefficient roles.

A dispatcher (proteus's ``DispatchTable``) maps a spec onto modules and
flags. It used to coin the words it matched on -- a sub-problem's role, a
stabilization method, a time integration -- which meant the spec could not
say them and a second solver could not read them. They live here instead
(C42 round 3, cekees 2026-11-06, decision 16): the spec states them, ymf
checks them on load, the closed spec writes the ones it derives, and a
solver's table only maps them.

Each kind is a mapping ``{word: meaning}``. Where the dispatch table's word
was a solver's name for the thing (``vbdf``, ``SSP_RK3``, ``mannings``),
ymf's word replaces it and the old one is accepted as an alias
(:data:`ALIASES`): a spec using it still loads, and :func:`canonical` gives
ymf's word. Aliases are not rewritten on load or in the closed spec yet, so
that a reader keyed on the old word keeps working until it maps the new one.

What is here:

* :data:`FAMILIES` -- model families, by the ``physical_model`` processes and
  assumptions that identify them; :func:`family_of`.
* :data:`ROLES` -- what a sub-problem of a split discretization does, by
  family; :func:`role_of` reads it from the sub-problem's structure.
* :data:`TIME_INTEGRATION`, :data:`STABILIZATION`, :data:`SCHEMES`,
  :data:`STEP_CONTROL`, :data:`REGULARIZATIONS`, :data:`BINDING_MEANINGS`,
  :data:`WRITES_BACK`, :data:`INERTIA_FORMS` -- the discretization's words.
* :data:`LINEAR_SOLVERS` -- ``direct`` and ``iterative``, and the packages a
  spec may still name; :func:`linear_solver_kind`.
* :data:`COEFFICIENT_ROLES` -- what a coefficient means (``density``,
  ``gravity``, ``bed_elevation``), so a solver finds the density by its
  role, not by the name the family file gives it; :func:`coefficient_by_role`.

:func:`check` is called on load (ymf.references). Stdlib only, like the rest
of the spec core.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional

__all__ = ["FAMILIES", "ROLES", "TIME_INTEGRATION", "STABILIZATION", "TAU_FORMS", "ADVECTING_VELOCITY", "METRICS", "STABILIZATION_KEYS",
           "SHOCK_CAPTURING_KEYS", "BACKGROUND_DIFFUSION_KEYS", "LAG_WHEN", "SCHEMES",
           "STEP_CONTROL", "ELLIPTIC_MODES", "POTENTIALS", "HOT_START_MODES", "PARTITION_TYPES", "RUN_KEYS", "REGULARIZATIONS", "BINDING_MEANINGS", "WRITES_BACK",
           "INERTIA_FORMS", "LINEAR_SOLVERS", "COEFFICIENT_ROLES", "ALIASES",
           "canonical", "family_of", "role_of", "roles_of", "linear_solver_kind",
           "coefficient_by_role", "coefficient_roles", "check", "VocabularyError"]


class VocabularyError(ValueError):
    """A word the vocabulary does not have, or one used where it cannot be."""


# ---------------------------------------------------------------------------
# Model families
# ---------------------------------------------------------------------------

#: a model belongs to a family when its physical_model lists every process
#: and assumption the family names
FAMILIES: Dict[str, Dict[str, Any]] = {
    "two_phase_level_set": {
        "processes": ["incompressible_flow", "two_phase_flow", "interface_transport"],
        "means": "incompressible two-phase flow with a sharp interface carried by a level set",
    },
    "shallow_water": {
        "assumptions": ["hydrostatic", "depth_averaged", "nondispersive"],
        "means": "the hydrostatic shallow-water equations (Saint-Venant)",
    },
    # The dispersive model (Serre-Green-Naghdi) is depth averaged and not
    # hydrostatic. The dispatch table keyed it on "hyperbolic_relaxation",
    # which is how GN_SW2DCV discretizes it, not an assumption of the model;
    # that spelling is still recognized (FAMILY_ALIASES).
    "dispersive_shallow_water": {
        "assumptions": ["depth_averaged", "dispersive"],
        "means": "the dispersive (Serre-Green-Naghdi) shallow-water equations",
    },
}

#: older ways of identifying a family, still recognized
FAMILY_ALIASES: Dict[str, List[Dict[str, List[str]]]] = {
    "dispersive_shallow_water": [{"assumptions": ["depth_averaged", "hyperbolic_relaxation"]}],
}


def _physical(doc: Dict[str, Any]) -> Dict[str, Any]:
    return ((doc.get("model") or {}).get("physical_model") or {})


def _matches(needs: Dict[str, Any], have: Dict[str, set]) -> bool:
    return all(set(needs.get(key) or []) <= have[key] for key in ("processes", "assumptions"))


def families_of(doc: Dict[str, Any]) -> List[str]:
    """Every family the model's physical_model identifies, in table order."""
    physical = _physical(doc)
    have = {"processes": set(physical.get("processes") or []),
            "assumptions": set(physical.get("assumptions") or [])}
    return [name for name, needs in FAMILIES.items()
            if _matches(needs, have)
            or any(_matches(alt, have) for alt in FAMILY_ALIASES.get(name, []))]


def family_of(doc: Dict[str, Any]) -> Optional[str]:
    """The model's family: the one it states (``physical_model.family``), or
    the one its processes and assumptions identify; None if none does.
    Raises :class:`VocabularyError` if several do and the model states none."""
    stated = _physical(doc).get("family")
    if stated is not None:
        return str(stated)
    found = families_of(doc)
    if len(found) > 1:
        raise VocabularyError(
            "model.physical_model identifies the families %s; say which (family: ...)"
            % ", ".join(found))
    return found[0] if found else None


# ---------------------------------------------------------------------------
# Sub-problem roles
# ---------------------------------------------------------------------------

#: what a sub-problem does, by family. role_of reads it from what the
#: sub-problem solves, enforces, introduces and spins up.
ROLES: Dict[str, Dict[str, str]] = {
    "two_phase_level_set": {
        "velocity_pressure": "solves the equations for the velocity and the pressure together",
        "velocity": "solves the momentum equation alone (a projection scheme's velocity step)",
        "pressure_increment": "enforces a divergence-free velocity (the projection)",
        "pressure": "solves the continuity equation for the pressure alone (the pressure update)",
        "pressure_spin_up": "a spin-up solve for the initial pressure",
        "volume_fraction": "introduces a conservative carrier of heaviside(level set) and transports it",
        "level_set": "solves the interface equation for the level set",
        "level_set_redistanced": "solves the interface equation and enforces |∇(level set)| = 1 "
                                 "in one solve",
        "redistancing": "enforces |∇(level set)| = 1 to steady state, writing the level set back",
        "mass_correction": "introduces a correction of the level set so that heaviside(level set) "
                           "matches the carrier",
    },
    "shallow_water": {
        "shallow_water": "solves the mass and momentum equations together",
    },
    "dispersive_shallow_water": {
        "shallow_water": "solves the mass and momentum equations together",
    },
}

_HEAVISIDE = re.compile(r"^\s*heaviside\(\s*([^\s()]+)\s*\)\s*$")


def _strong(doc: Dict[str, Any]) -> Dict[str, Any]:
    return ((doc.get("model") or {}).get("strong_form") or {})


def _ranks(strong: Dict[str, Any]) -> Dict[str, int]:
    out = {}
    for u in strong.get("unknowns") or []:
        if isinstance(u, str):
            out[u] = 0
        elif isinstance(u, dict):
            out[u["name"]] = int(u.get("rank") or 0)
    return out


def heaviside_of(doc: Dict[str, Any]) -> Dict[str, str]:
    """``{coefficient: unknown}`` for each coefficient that is heaviside of an
    unknown (``χ := heaviside(φ)`` gives ``{χ: φ}``): a phase indicator."""
    strong = _strong(doc)
    ranks = _ranks(strong)
    out = {}
    for name, entry in (strong.get("coefficients") or {}).items():
        formula = entry.get("formula") if isinstance(entry, dict) else entry
        m = _HEAVISIDE.match(str(formula or ""))
        if m and m.group(1) in ranks:
            out[name] = m.group(1)
    return out


def _normal(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def _is_eikonal(enforces: Any, level_sets: Iterable[str]) -> bool:
    text = _normal(enforces)
    return any(text in ("norm(∇%s)=1" % phi, "|∇%s|=1" % phi) for phi in level_sets)


def _is_divergence_free(enforces: Any, ranks: Dict[str, int]) -> bool:
    text = _normal(enforces)
    return any(rank == 1 and text == "∇·%s=0" % name for name, rank in ranks.items())


def role_of(sub: Dict[str, Any], doc: Dict[str, Any],
            family: Optional[str] = None) -> Optional[str]:
    """What one sub-problem does (a word of :data:`ROLES`), read from its
    structure; None if no role of the family fits. ``family`` defaults to
    :func:`family_of`. A role the sub-problem states is not consulted: this
    is what its structure says (:func:`check` compares the two)."""
    family = family if family is not None else family_of(doc)
    strong = _strong(doc)
    ranks = _ranks(strong)
    equations = {e.get("name"): e for e in strong.get("equations") or [] if isinstance(e, dict)}
    solved = [equations[e].get("for") for e in sub.get("solves") or [] if e in equations]
    vectors = [u for u in solved if ranks.get(u) == 1]
    scalars = [u for u in solved if ranks.get(u) == 0]
    phase = heaviside_of(doc)
    level_sets = set(phase.values())
    new = sub.get("introduces") or {}
    enforces = sub.get("enforces")
    if family == "two_phase_level_set":
        if solved:
            if len(vectors) == 1 and len(scalars) == 1 and not set(scalars) & level_sets:
                return "velocity_pressure"
            if len(vectors) == 1 and not scalars:
                return "velocity"
            if not vectors and len(scalars) == 1 and scalars[0] in level_sets:
                return "level_set_redistanced" if _is_eikonal(enforces, level_sets) else "level_set"
            if not vectors and len(scalars) == 1:
                return "pressure"
            return None
        if new.get("approximates") in phase:
            return "volume_fraction"
        if new.get("correction_of") in level_sets:
            return "mass_correction"
        if _is_eikonal(enforces, level_sets):
            return "redistancing"
        if _is_divergence_free(enforces, ranks):
            return "pressure_increment"
        if sub.get("spin_up"):
            return "pressure_spin_up"
        return None
    if family in ("shallow_water", "dispersive_shallow_water"):
        if solved and set(solved) == set(ranks):
            return "shallow_water"
    return None


def roles_of(doc: Dict[str, Any], entry: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """``{sub-problem: role}`` for one split discretization entry."""
    family = family_of(doc)
    return {s["name"]: role_of(s, doc, family) for s in entry.get("subproblems") or []}


# ---------------------------------------------------------------------------
# The discretization's words
# ---------------------------------------------------------------------------

TIME_INTEGRATION: Dict[str, str] = {
    "backward_euler": "backward (implicit) Euler, first order",
    "bdf2": "the second-order backward differentiation formula, variable step",
    "ssp_rk3": "the three-stage, third-order strong-stability-preserving Runge-Kutta method",
    "none": "the sub-problem has no time derivative (a constraint, a projection)",
}

STABILIZATION: Dict[str, str] = {
    "none": "no residual-based method (and no shock capturing unless the block states it): a projection, a correction",
    "ASGS": "algebraic subgrid scale stabilization (variational multiscale)",
    "SUPG": "streamline-upwind Petrov-Galerkin",
    "residual_shock_capturing": "residual-based shock-capturing viscosity alone",
    "entropy_viscosity": "entropy viscosity (Guermond, Pasquetti, Popov)",
    "graph_viscosity_smoothness": "graph viscosity scaled by a smoothness indicator",
    "graph_viscosity_entropy_residual": "graph viscosity scaled by the entropy residual",
}

#: the length scale of the stabilization (a sub-problem's ``stabilization.tau``)
TAU_FORMS: Dict[str, str] = {
    "metric": "the element metric G (the inverse of the element's map, squared): "
              "tau = 1/sqrt(4 dm_t² + a·G a + ...); proteus useMetrics = 1",
    "element_size": "the element size h: tau = 1/sqrt(4 dm_t² + (2|a|/h)² + ...); proteus useMetrics = 0",
}

#: the element metric ``G`` of a metric tau (a stabilization's ``metric``; proteus ``SubgridError.METRICS``)
METRICS: Dict[str, str] = {
    "reference": "G = K^T K, K the inverse Jacobian of the map from the right reference simplex (vertices 0, e_1, ..., e_d): "
                 "what proteus has always used; a renumbering of an element's vertices changes G",
    "equilateral": "G = K^T R^T R K, R the edge vectors of the unit-edge equilateral simplex: invariant under a vertex "
                   "permutation, and G h^2 = I on an equilateral element of edge h",
}

#: the velocity that advects in a velocity-pressure method's test function (a stabilization's ``advecting_velocity``)
ADVECTING_VELOCITY: Dict[str, str] = {
    "current": "the current iterate: the test function is the adjoint of the conservative flux's linearization, "
               "rho (v.grad)w plus the transposed term rho v_i R_j d_j w_i (proteus's kernel)",
    "lagged": "the previous time level's (a steady problem's previous iterate): the convective test function "
              "rho (v_n.grad)w; the conservative residual's adjoint for a frozen velocity has no div(v_n) term",
    "lagged_divergence_free": "as lagged, and the lagged velocity is stated divergence free (the same UFL; proteus's "
                              "RANS2P implements this one and refuses lagged)",
}

#: the keys of a ``stabilization`` block beside ``method`` (ymf.stabilization says which method reads which)
STABILIZATION_KEYS: Dict[str, str] = {
    "tau": "the length scale, a TAU_FORMS word",
    "lagged": "tau's advective velocity is the previous time level's (true) or the current iterate's (false)",
    "metric": "the element metric of a metric tau, a METRICS word (reference, equilateral)",
    "advecting_velocity": "the velocity in a velocity-pressure method's test function, an ADVECTING_VELOCITY word",
    "shock_capturing": "the residual-based shock-capturing viscosity: a block of SHOCK_CAPTURING_KEYS, or none",
    "background_diffusion": "a diffusion added away from a field's zero set: a block of BACKGROUND_DIFFUSION_KEYS "
                            "(proteus RDLS backgroundDiffusionFactor)",
}

#: the keys of a ``background_diffusion`` block: the viscosity ``factor * h_e`` (h_e the element diameter) where
#: ``|of| > beyond`` and none elsewhere
BACKGROUND_DIFFUSION_KEYS: Dict[str, str] = {
    "factor": "the coefficient of the viscosity, >= 0 (proteus backgroundDiffusionFactor); it multiplies the element diameter",
    "of": "the field the sub-problem reads whose distance from its zero set selects where the viscosity applies",
    "beyond": "an expression (of the sub-problem's binds and mesh symbols, e.g. 2 εr): the viscosity applies where |of| > beyond",
}

#: the keys of a ``shock_capturing`` block
SHOCK_CAPTURING_KEYS: Dict[str, str] = {
    "factor": "the coefficient of the viscosity, >= 0 (proteus shockCapturingFactor)",
    "beta": "the exponent the gradient is scaled by, in [1, 2]: 1 is the classical scaling (proteus sc_beta)",
    "reference": "the reference value of the unknown, > 0 (proteus sc_uref)",
    "lagged": "the viscosity is taken from the previous step (true) or the current iterate (false)",
}

#: when a lagged coefficient is evaluated (a sub-problem's ``lagged_coefficients``). A time lag and a Newton lag are
#: different things for a kernel: the first is a constant of the step (the coefficient at the old state, no
#: derivative in the Jacobian at all), the second a constant of the iteration (a Picard step: the Jacobian drops the
#: coefficient's dependence on the unknown, and the residual is evaluated at the new iterate's other terms).
LAG_WHEN: Dict[str, str] = {
    "previous_step": "evaluated at the state of the previous time step; a constant of the step",
    "previous_iterate": "evaluated at the previous Newton iterate; the Jacobian drops its dependence on the unknown",
}

#: an algebraic scheme stated in a discretization's ``discretization:`` block:
#: its name, and the options it reads (option -> meaning). ``time_integration``,
#: ``outputs`` and ``dt`` are read for every scheme.
SCHEMES: Dict[str, Dict[str, Any]] = {
    "graph_viscosity_convex_limiting": {
        "means": "low-order graph viscosity with convex limiting toward the high-order "
                 "(entropy-viscosity) solution",
        "options": {
            "entropy_viscosity_coefficient": "the high-order solution's entropy-viscosity "
                                             "coefficient (cE)",
            "lumped_mass": "a lumped (true) or consistent (false) mass matrix",
            "bounds_relaxation": "relax the convex-limiting bounds (true) or not",
        },
    },
}

#: read in every scheme block
SCHEME_COMMON = {"scheme": "the scheme's name", "time_integration": "a TIME_INTEGRATION word",
                 "outputs": "the number of output intervals", "dt": "the time step"}

STEP_CONTROL: Dict[str, str] = {
    "min_cfl": "each sub-problem proposes a step from its CFL number; the system takes the "
               "smallest",
    "fixed": "a fixed step, dt",
}

#: ``elliptic_redistancing.mode`` (proteus RDLS ELLIPTIC_REDISTANCING; 0, the eikonal row, is the word's absence)
ELLIPTIC_MODES: Dict[str, str] = {
    "nonlinear_potential": "ELLIPTIC_REDISTANCING 1: a nonlinear diffusion of the single or double potential of |grad u|, "
                           "residualEikonal w + (coeff + background) grad u . grad w + alpha (u - ref) delta w",
    "linear_reconstruction": "ELLIPTIC_REDISTANCING 2: linear, residualEikonal w + (1 + background) grad u . grad w - q . grad w "
                             "+ alpha (u - ref) delta w, q the C0 (lumped) normal reconstruction, rebuilt in the second stage "
                             "of the two-stage Newton solve, once per step",
    "nonlinear_reconstruction": "ELLIPTIC_REDISTANCING 3: the residual of 2, with q rebuilt every time the residual is set up",
}

POTENTIALS: Dict[str, str] = {
    "single": "coeff = 1 - 1/|grad u| (proteus SINGLE_POTENTIAL 1; the default)",
    "double": "coeff = 1 + 2|grad u|^2 - 3|grad u| (SINGLE_POTENTIAL 0)",
}

HOT_START_MODES: Dict[str, str] = {
    "continue": "resume the archived numerical state exactly (same time integrator, step controller, shock capturing and "
                "step-size settings; otherwise the run stops and names what differs)",
    "restart": "continue the solution only and rebuild the history from it, so those settings may change",
}

PARTITION_TYPES: Dict[str, str] = {
    "node": "partition by nodes (proteus MeshParallelPartitioningTypes.node, 1; the default)",
    "element": "partition by elements (MeshParallelPartitioningTypes.element, 0)",
}

#: the run-control words of an entry's ``run`` block, ``step_control`` and ``solver``, each with the one proteus option
#: it is (C5 R1): ``where`` is the block, ``proteus`` the option a dispatcher sets, ``type`` what it takes. Every key
#: is optional; unstated is today's behaviour. docs/problem-specification.md § Running a spec prints this table.
RUN_KEYS: Dict[str, Dict[str, str]] = {
    "run.hot_start": {"type": "bool", "proteus": "pro run -H / --hot-start (opts.hotStart)"},
    "run.hot_start_time": {"type": "float >= 0", "proteus": "pro run -t / --hot-start-time (opts.hotStartTime)"},
    "run.hot_start_mode": {"type": "continue | restart", "proteus": "pro run --hot-start-mode (opts.hotStartMode)"},
    "run.state": {"type": "path", "proteus": "the archive -H reads: the run's own archive (its name, in -D / --data-dir); "
                                             "a dispatcher places or links this one there"},
    "run.wall_limit": {"type": "HH:MM:SS | D-HH:MM:SS | scheduler",
                       "proteus": "pro run --wall-limit (opts.wallLimit; proteus.WallLimit.parse_duration)"},
    "run.archive_all_steps": {"type": "bool", "proteus": "TwoPhaseFlow outputStepping.archiveAllSteps "
                                                         "(so.archiveFlag EVERY_SEQUENCE_STEP)"},
    "run.petsc_file": {"type": "path", "proteus": "pro run -O / --petsc-file"},
    "run.partition_type": {"type": "node | element", "proteus": "n-module parallelPartitioningType "
                                                              "(MeshTools.MeshParallelPartitioningTypes)"},
    "step_control.dt_init": {"type": "float > 0", "proteus": "outputStepping.dt_init (so.tnList[1])"},
    "step_control.dt_fixed": {"type": "float > 0", "proteus": "outputStepping.dt_fixed (so.dt_system_fixed)"},
    "solver.nonlinear_atol": {"type": "float > 0", "proteus": "n-module nl_atol_res"},
    "solver.nonlinear_rtol": {"type": "float > 0", "proteus": "n-module nl_rtol_res"},
    "solver.max_iterations": {"type": "int >= 1", "proteus": "n-module maxNonlinearIts (already read)"},
}

REGULARIZATIONS: Dict[str, str] = {
    "smoothed_heaviside": "H_ε(φ) = (1 + φ/ε + sin(πφ/ε)/π)/2 on |φ| ≤ ε",
    "smoothed_sign": "2 H_ε − 1",
    "exact_cut_cells": "the sharp function of a field the sub-problem reads, integrated exactly over each element the "
                       "field's zero set cuts (equivalent polynomials) and the sharp ±1 elsewhere; no width. The solver "
                       "supplies it as a per-point field H_<field> (`sign` = 2 H − 1). The argument may add the sub-problem's "
                       "own unknowns with constant coefficients (`heaviside(φ + φc)`, the iterate): the solver then also "
                       "supplies the surface Dirac D_<...> over the argument's gradient, the derivative of H along it",
    "wet_dry_cutoff": "1/h -> 2h/(h² + max(h, hε)²)",
    "derivative_shift": "norm(v) keeps its value, and its derivative is v/(norm(v) + width): a Jacobian denominator that "
                        "cannot vanish where v = 0 (proteus RDLS: |∇u| + 1e-12)",
}

BINDING_MEANINGS: Dict[str, str] = {
    "element_size": "the size of each element of the mesh",
    "dry_depth": "the depth below which a node is dry (set by the solver)",
}

WRITES_BACK: Dict[str, str] = {
    "replace": "the sub-problem's solution replaces the field",
    "add": "the sub-problem's solution is added to the field (a correction)",
    "mass_quadrature": "the field's values at the quadrature points are reset from it",
}

#: weak-form labels with a meaning dispatchers share: the inertia form of a
#: momentum equation. Both are formulations of the same strong form when the
#: velocity is divergence free.
INERTIA_FORMS: Dict[str, str] = {
    "conservative_inertia": "∂(ρv)/∂t + ∇·(ρ v⊗v)",
    "nonconservative_inertia": "ρ (∂v/∂t + v·∇v)",
}

# ---------------------------------------------------------------------------
# Linear solvers
# ---------------------------------------------------------------------------

#: ``direct`` and ``iterative`` say what is asked of the linear solve; each
#: solver maps them to its own options and refuses what it cannot honour. A
#: package name says which implementation, and is a request of its kind.
LINEAR_SOLVERS: Dict[str, Dict[str, Any]] = {
    "direct": {"kind": "direct", "means": "a direct factorization; the solver picks the package "
                                          "(serial or distributed)"},
    "iterative": {"kind": "iterative", "means": "a Krylov method with a preconditioner; "
                                                "petsc_options refine it"},
    "superlu": {"kind": "direct", "means": "SuperLU (SuperLU_DIST in parallel)"},
    "mumps": {"kind": "direct", "means": "MUMPS"},
    "umfpack": {"kind": "direct", "means": "UMFPACK (serial)"},
    "petsc": {"kind": "iterative", "means": "a PETSc KSP; direct if petsc_options ask for "
                                            "pc_type lu or cholesky with ksp_type preonly"},
}

_DIRECT_PC = ("lu", "cholesky")


def linear_solver_kind(solver: Optional[Dict[str, Any]]) -> Optional[str]:
    """``direct``, ``iterative``, or None when the solver block names no
    linear solver."""
    if not solver or solver.get("linear_solver") is None:
        return None
    word = str(solver["linear_solver"])
    if word not in LINEAR_SOLVERS:
        raise VocabularyError("linear_solver %s: ymf knows %s" % (word, ", ".join(LINEAR_SOLVERS)))
    if word == "petsc":
        options = solver.get("petsc_options") or {}
        if (str(options.get("pc_type")) in _DIRECT_PC
                and str(options.get("ksp_type", "preonly")) == "preonly"):
            return "direct"
    return LINEAR_SOLVERS[word]["kind"]


# ---------------------------------------------------------------------------
# Coefficient roles
# ---------------------------------------------------------------------------

#: what a coefficient means, independent of the name a model gives it. A
#: model gives a coefficient a role (``ρ: {formula: ..., role: density}``) and
#: a solver that needs the density finds it by the role. ``units`` is the SI
#: dimension a coefficient of that role has (checked by ymf.units).
COEFFICIENT_ROLES: Dict[str, Dict[str, str]] = {
    "density": {"units": "kg/m3", "means": "mass per unit volume (of the mixture, in two-phase "
                                           "flow)"},
    "dynamic_viscosity": {"units": "Pa*s", "means": "the dynamic viscosity μ"},
    "kinematic_viscosity": {"units": "m2/s", "means": "the kinematic viscosity ν = μ/ρ"},
    "gravity": {"units": "m/s2", "means": "the gravitational acceleration (a vector, or its "
                                          "magnitude in a depth-averaged model)"},
    "phase_indicator": {"units": "1", "means": "0 in phase 0, 1 in phase 1: heaviside of the level "
                                               "set"},
    "surface_tension": {"units": "N/m", "means": "the surface tension coefficient σ"},
    "bed_elevation": {"units": "m", "means": "the bed (bathymetry) Z"},
    "manning_coefficient": {"units": "s/m^(1/3)", "means": "Manning's n in the bed friction"},
    "porosity": {"units": "1", "means": "the fraction of the volume (or plan area) open to the "
                                        "flow"},
    "linear_drag": {"units": "1/s", "means": "the linear (Darcy) drag coefficient α"},
    "quadratic_drag": {"units": "1/m", "means": "the quadratic (Forchheimer) drag coefficient β"},
    "bed_friction": {"units": "m2/s2", "means": "the bed shear stress over the density, τb"},
    "canopy_drag": {"units": "m2/s2", "means": "the drag force of a canopy per unit plan area, "
                                               "over the density"},
    "diffusivity": {"units": "m2/s", "means": "a diffusion coefficient"},
    # the dispersive family's two coefficients a closure supplies (ymf.dispersion)
    "dispersive_pressure": {"units": "m3/s2", "means": "the non-hydrostatic part of the depth-integrated pressure "
                                                      "(ymf.dispersion: supplied by the closure)"},
    "dispersive_bed_force": {"units": "m2/s2", "means": "the topography-dispersion force per unit mass along the bed "
                                                       "gradient (supplied by the closure)"},
}

#: the words of each kind, for check() and canonical()
_KINDS: Dict[str, Dict[str, Any]] = {
    "family": FAMILIES, "role": {r: m for fam in ROLES.values() for r, m in fam.items()},
    "time_integration": TIME_INTEGRATION, "stabilization": STABILIZATION, "scheme": SCHEMES,
    "step_control": STEP_CONTROL, "elliptic_mode": ELLIPTIC_MODES, "potential": POTENTIALS, "hot_start_mode": HOT_START_MODES, "partition_type": PARTITION_TYPES,
    "regularization": REGULARIZATIONS,
    "binding_meaning": BINDING_MEANINGS, "writes_back": WRITES_BACK,
    "linear_solver": LINEAR_SOLVERS, "coefficient_role": COEFFICIENT_ROLES,
    "lag_when": LAG_WHEN, "tau_form": TAU_FORMS, "advecting_velocity": ADVECTING_VELOCITY, "metric": METRICS, "stabilization_key": STABILIZATION_KEYS,
    "shock_capturing_key": SHOCK_CAPTURING_KEYS, "background_diffusion_key": BACKGROUND_DIFFUSION_KEYS,
    "scheme_option": {o: m for s in SCHEMES.values() for o, m in s["options"].items()},
}

#: kind -> {older word: ymf's word}. The older words are the dispatch table's
#: (proteus's class or flag names); a spec may still use them.
ALIASES: Dict[str, Dict[str, str]] = {
    "time_integration": {"vbdf": "bdf2", "SSP_RK3": "ssp_rk3"},
    "stabilization": {"shock_capturing": "residual_shock_capturing"},
    "role": {"pressure_initial": "pressure_spin_up"},
    "scheme_option": {"entropy_viscosity_cE": "entropy_viscosity_coefficient"},
    # the keys proteus's dispatcher already reads from a stabilization block
    "stabilization_key": {"lag": "lagged"},
    "shock_capturing_key": {"lag": "lagged", "sc_beta": "beta", "sc_uref": "reference"},
    "coefficient_role": {"mannings": "manning_coefficient", "bathymetry": "bed_elevation",
                         "drag_alpha": "linear_drag", "drag_beta": "quadratic_drag"},
}


def canonical(kind: str, word: Any) -> str:
    """ymf's word for ``word`` of ``kind`` (itself, or what its alias means);
    raises :class:`VocabularyError` if ymf does not know it."""
    words = _KINDS[kind]
    word = str(word)
    if word in words:
        return word
    alias = ALIASES.get(kind, {}).get(word)
    if alias is not None:
        return alias
    raise VocabularyError("%s %s: ymf knows %s" % (
        kind.replace("_", " "), word,
        ", ".join(list(words) + ["%s (= %s)" % kv for kv in ALIASES.get(kind, {}).items()])))


def coefficient_roles(doc: Dict[str, Any]) -> Dict[str, str]:
    """``{role: coefficient name}`` of the model's coefficients that state one
    (roles in ymf's words)."""
    out = {}
    for name, entry in (_strong(doc).get("coefficients") or {}).items():
        if isinstance(entry, dict) and entry.get("role") is not None:
            out[canonical("coefficient_role", entry["role"])] = name
    return out


def coefficient_by_role(doc: Dict[str, Any], role: str) -> Optional[str]:
    """The name of the model's coefficient with ``role``, or None."""
    return coefficient_roles(doc).get(canonical("coefficient_role", role))


# ---------------------------------------------------------------------------
# The check on load
# ---------------------------------------------------------------------------

def _word(kind: str, word: Any, where: str) -> str:
    try:
        return canonical(kind, word)
    except VocabularyError as exc:
        raise VocabularyError("%s: %s" % (where, exc)) from None


def _check_stabilization(block: Any, where: str) -> None:
    if block is None:
        return
    from ymf.stabilization import StabilizationError, check as check_stabilization
    try:
        check_stabilization(block, where)
    except StabilizationError as exc:
        raise VocabularyError(str(exc)) from None


def _check_weak_form_stabilization(weak_form: Any, where: str) -> None:
    block = weak_form.get("stabilization") if isinstance(weak_form, dict) else None
    if block is None:
        return
    from ymf.stabilization import StabilizationError, weak_check
    try:
        weak_check(block, where + ".stabilization")
    except StabilizationError as exc:
        raise VocabularyError(str(exc)) from None


def _check_lagged_coefficients(doc: Dict[str, Any], sub: Dict[str, Any], where: str) -> None:
    """``lagged_coefficients: {name: when}``: each name a coefficient of the model (not a field the sub-problem already
    reads from another, which ``lags`` lags), each ``when`` a LAG_WHEN word."""
    lagged = sub.get("lagged_coefficients")
    if not lagged:
        return
    coefficients = _strong(doc).get("coefficients") or {}
    read = set(sub.get("lags") or {})
    for name, when in lagged.items():
        here = "%s.lagged_coefficients.%s" % (where, name)
        _word("lag_when", when, here)
        if name in read:
            raise VocabularyError("%s: %s is a field this sub-problem reads through lags, which already says when" % (
                here, name))
        if name not in coefficients:
            raise VocabularyError("%s: %s is not a coefficient of the model; its coefficients are %s" % (
                here, name, ", ".join(coefficients) or "none"))


def _check_boundary_kinds(strong: Dict[str, Any]) -> None:
    """``imposed``, ``penalty`` and ``form`` of every condition (written, or a member of a condition set) agree with its
    type (ymf.boundaries)."""
    from ymf.boundaries import BoundaryError, check_condition
    conditions = [("boundary_conditions[%d]" % i, bc) for i, bc in enumerate(strong.get("boundary_conditions") or [])]
    for name, members in (strong.get("condition_sets") or {}).items():
        conditions += [("condition_sets.%s[%d]" % (name, i), bc) for i, bc in enumerate(members or [])]
    for label, bc in conditions:
        if isinstance(bc, dict):
            try:
                check_condition(bc, "model.strong_form.%s (%s on %s)" % (label, bc.get("type"), bc.get("variable")))
            except BoundaryError as exc:
                raise VocabularyError(str(exc)) from None


def _check_porosity_face(doc: Dict[str, Any]) -> None:
    """A condition states ``porosity_face`` only in a model that has a porosity (a coefficient with role porosity)."""
    strong = _strong(doc)
    conditions = [("boundary_conditions[%d]" % i, bc) for i, bc in enumerate(strong.get("boundary_conditions") or [])]
    for name, members in (strong.get("condition_sets") or {}).items():
        conditions += [("condition_sets.%s[%d]" % (name, i), bc) for i, bc in enumerate(members or [])]
    stated = [label for label, bc in conditions if isinstance(bc, dict) and bc.get("porosity_face") is not None]
    if stated and "porosity" not in coefficient_roles(doc):
        raise VocabularyError("model.strong_form.%s: porosity_face weights a face term by the porosity, and the model has no "
                              "coefficient with role porosity" % stated[0])


def _check_dispersion(doc: Dict[str, Any], block: Any, family: Optional[str], where: str) -> None:
    from ymf.dispersion import DispersionError, check as check_dispersion
    try:
        check_dispersion(block, doc, family, where)
    except DispersionError as exc:
        raise VocabularyError(str(exc)) from None


def _check_cells(entry: Dict[str, Any], domain: Any) -> None:
    from ymf.discretizations import CellsError, check_cells
    try:
        check_cells(entry, domain)
    except CellsError as exc:
        raise VocabularyError(str(exc)) from None


def _check_quadrature(entry: Dict[str, Any]) -> None:
    from ymf.discretizations import QuadratureError, check_quadrature
    try:
        check_quadrature(entry)
    except QuadratureError as exc:
        raise VocabularyError(str(exc)) from None


def _check_spaces(block: Any, where: str) -> None:
    from ymf.spaces import SpaceError, check_finite_element
    try:
        check_finite_element(block, where)
    except SpaceError as exc:
        raise VocabularyError(str(exc)) from None


def _check_solver(solver: Any, where: str) -> None:
    if isinstance(solver, dict) and solver.get("linear_solver") is not None:
        _word("linear_solver", solver["linear_solver"], where + ".solver.linear_solver")


def _check_redistancing_words(sub: Dict[str, Any], where: str) -> None:
    """``elliptic_redistancing`` and ``interface_dirichlet`` of a sub-problem: their words, by name. What they read and
    solve is checked where the sub-problem is split (ymf.symbolic.split)."""
    block = sub.get("elliptic_redistancing")
    if isinstance(block, dict):
        here = where + ".elliptic_redistancing"
        mode = _word("elliptic_mode", block["mode"], here + ".mode")
        if block.get("potential") is not None:
            _word("potential", block["potential"], here + ".potential")
            if mode != "nonlinear_potential":
                raise VocabularyError("%s.potential: the potential is the nonlinear diffusivity of mode nonlinear_potential, "
                                      "not of %s" % (here, mode))
        if block.get("penalty") is not None:
            text = str(block["penalty"]).strip()
            try:
                value = float("inf") if text == "inf" else float(text)
            except ValueError:
                value = -1.0
            if value < 0:
                raise VocabularyError("%s.penalty: a number of 0 or more, or inf (the interface dofs held), not %r"
                                      % (here, block["penalty"]))
        if block.get("background_dissipation") is not None:
            _number(block["background_dissipation"], here + ".background_dissipation", 0, False, "a number of 0 or more")
        if sub.get("enforces") is None:
            raise VocabularyError("%s: it replaces the eikonal row of a redistancing, so the sub-problem enforces "
                                  "norm(∇φ) = 1" % here)
    block = sub.get("interface_dirichlet")
    if isinstance(block, dict):
        here = where + ".interface_dirichlet"
        if block.get("factor") is not None:
            _number(block["factor"], here + ".factor", 0, True, "a number above 0")
        if block.get("active") not in (None, "driver"):
            raise VocabularyError("%s.active: driver (the solver sets it per solve), not %r" % (here, block["active"]))


_WALL_LIMIT = re.compile(r"^(?:(\d+)-)?(\d+):(\d{1,2})(?::(\d{1,2}))?$")


def _number(value: Any, where: str, low: float, strict: bool, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VocabularyError("%s: %s, not %r" % (where, what, value))
    if value < low or (strict and value == low) or value != value:
        raise VocabularyError("%s: %s, not %r" % (where, what, value))
    return value


def _check_run_words(entry: Dict[str, Any], where: str) -> None:
    """The run-control words of an entry (RUN_KEYS): ``run``, ``step_control.dt_*`` and the solvers' nonlinear
    stopping words, by name."""
    step = entry.get("step_control")
    if isinstance(step, dict):
        for key in ("dt_init", "dt_fixed"):
            if step.get(key) is not None:
                _number(step[key], "%s.step_control.%s" % (where, key), 0, True, "a time step is a number above 0")
        if step.get("dt_fixed") is not None:
            if step.get("type") not in (None, "fixed"):
                raise VocabularyError("%s.step_control.dt_fixed: a fixed step goes with step_control.type fixed (or no "
                                      "type), not %s" % (where, step["type"]))
            if step.get("cfl") is not None:
                raise VocabularyError("%s.step_control: dt_fixed and cfl both set the step; state one" % (where,))
    solvers = [(entry.get("solver"), where + ".solver")]
    solvers += [(sub.get("solver"), "%s.subproblems[%s].solver" % (where, sub.get("name", "?")))
                for sub in entry.get("subproblems") or [] if isinstance(sub, dict)]
    for solver, here in solvers:
        if not isinstance(solver, dict):
            continue
        for key in ("nonlinear_atol", "nonlinear_rtol"):
            if solver.get(key) is not None:
                _number(solver[key], "%s.%s" % (here, key), 0, True, "a tolerance is a number above 0")
        if solver.get("max_iterations") is not None:
            _number(solver["max_iterations"], here + ".max_iterations", 1, False, "a count of at least 1")
    run = entry.get("run")
    if not isinstance(run, dict):
        return
    here = where + ".run"
    if run.get("hot_start_time") is not None:
        _number(run["hot_start_time"], here + ".hot_start_time", 0, False, "a time of 0 or more")
    if run.get("hot_start_mode") is not None:
        _word("hot_start_mode", run["hot_start_mode"], here + ".hot_start_mode")
    if run.get("partition_type") is not None:
        _word("partition_type", run["partition_type"], here + ".partition_type")
    if not run.get("hot_start"):
        stated = [k for k in ("hot_start_time", "hot_start_mode", "state") if run.get(k) is not None]
        if stated:
            raise VocabularyError("%s.%s: it restarts a run, and hot_start is not true" % (here, stated[0]))
    for key in ("state", "petsc_file"):
        if run.get(key) is not None and not str(run[key]).strip():
            raise VocabularyError("%s.%s: a file name, not an empty string" % (here, key))
    limit = run.get("wall_limit")
    if limit is not None and str(limit) != "scheduler":
        found = _WALL_LIMIT.match(str(limit))
        if not found or (found.group(4) is not None and int(found.group(4)) > 59) or int(found.group(3)) > 59:
            raise VocabularyError("%s.wall_limit: HH:MM:SS (hours may exceed 24; minutes and seconds below 60), "
                                  "D-HH:MM:SS, or scheduler, not %r" % (here, limit))


def _check_entry(doc: Dict[str, Any], entry: Dict[str, Any], family: Optional[str]) -> None:
    where = "solution_paths.discretizations[%s]" % (entry.get("name", "?"),)
    _check_solver(entry.get("solver"), where)
    step = entry.get("step_control")
    if isinstance(step, dict) and step.get("type") is not None:
        _word("step_control", step["type"], where + ".step_control.type")
    block = entry.get("discretization")
    if isinstance(block, dict):
        if block.get("time_integration") is not None:
            _word("time_integration", block["time_integration"],
                  where + ".discretization.time_integration")
        if block.get("scheme") is not None:
            scheme = _word("scheme", block["scheme"], where + ".discretization.scheme")
            known = set(SCHEME_COMMON) | set(SCHEMES[scheme]["options"]) | {
                a for a, w in ALIASES["scheme_option"].items() if w in SCHEMES[scheme]["options"]}
            unread = sorted(set(block) - known)
            if unread:
                raise VocabularyError(
                    "%s.discretization: the scheme %s has no option %s; its options are %s"
                    % (where, scheme, ", ".join(unread),
                       ", ".join(list(SCHEMES[scheme]["options"]) + list(SCHEME_COMMON))))
    _check_run_words(entry, where)
    _check_stabilization(entry.get("stabilization"), where + ".stabilization")
    _check_cells(entry, _strong(doc).get("domain"))
    _check_quadrature(entry)
    _check_spaces(entry.get("finite_element"), where + ".finite_element")
    for label, binding in list((entry.get("binds") or {}).items()):
        if isinstance(binding, dict) and binding.get("meaning") is not None:
            _word("binding_meaning", binding["meaning"], "%s.binds.%s.meaning" % (where, label))
    for function, rule in (entry.get("regularize") or {}).items():
        if isinstance(rule, dict) and rule.get("by") is not None:
            _word("regularization", rule["by"], "%s.regularize.%s.by" % (where, function))
    roles = ROLES.get(family or "", {})
    for sub in entry.get("subproblems") or []:
        here = "%s.subproblems[%s]" % (where, sub.get("name", "?"))
        if sub.get("time_integration") is not None:
            _word("time_integration", sub["time_integration"], here + ".time_integration")
        _check_stabilization(sub.get("stabilization"), here + ".stabilization")
        _check_redistancing_words(sub, here)
        _check_lagged_coefficients(doc, sub, here)
        if sub.get("dispersion") is not None:
            _check_dispersion(doc, sub["dispersion"], family, here + ".dispersion")
        _check_solver(sub.get("solver"), here)
        _check_spaces(sub.get("finite_element"), here + ".finite_element")
        for label, binding in (sub.get("binds") or {}).items():
            if isinstance(binding, dict) and binding.get("meaning") is not None:
                _word("binding_meaning", binding["meaning"], "%s.binds.%s.meaning" % (here, label))
        for function, rule in (sub.get("regularize") or {}).items():
            if isinstance(rule, dict) and rule.get("by") is not None:
                _word("regularization", rule["by"], "%s.regularize.%s.by" % (here, function))
        for field, how in (sub.get("writes_back") or {}).items():
            _word("writes_back", how, "%s.writes_back.%s" % (here, field))
        if sub.get("role") is not None:
            stated = _word("role", sub["role"], here + ".role")
            if family is None:
                raise VocabularyError("%s.role: %s is a role of a model family, and the model "
                                      "belongs to none" % (here, stated))
            if stated not in roles:
                raise VocabularyError("%s.role: %s is not a role in family %s; its roles are %s"
                                      % (here, stated, family, ", ".join(roles)))
            derived = role_of(sub, doc, family)
            if derived != stated:
                raise VocabularyError(
                    "%s.role says %s, but what it %s makes it %s" % (
                        here, stated, "solves, enforces and introduces",
                        derived if derived else "no role of family %s" % family))


def check(doc: Dict[str, Any]) -> None:
    """Every vocabulary word the document states is ymf's (or an alias of
    one); a stated family or sub-problem role agrees with what the model and
    the sub-problem's structure say; a coefficient role is used once.
    Raises :class:`VocabularyError`."""
    physical = _physical(doc)
    family = None
    if physical.get("family") is not None:
        family = _word("family", physical["family"], "model.physical_model.family")
        found = families_of(doc)
        if family not in found:
            raise VocabularyError(
                "model.physical_model.family is %s, but its processes and assumptions %s"
                % (family, "identify %s" % ", ".join(found) if found else
                   "identify no family (%s needs %s)" % (family, _needs(family))))
    else:
        found = families_of(doc)
        family = found[0] if len(found) == 1 else None
    _check_boundary_kinds(_strong(doc))
    _check_porosity_face(doc)
    seen: Dict[str, str] = {}
    for name, entry in (_strong(doc).get("coefficients") or {}).items():
        if isinstance(entry, dict) and entry.get("role") is not None:
            where = "model.strong_form.coefficients.%s.role" % (name,)
            role = _word("coefficient_role", entry["role"], where)
            if role in seen:
                raise VocabularyError("%s: %s is already the role of %s" % (where, role, seen[role]))
            seen[role] = name
    for weak_form in ((doc.get("model") or {}).get("weak_forms") or []):
        _check_weak_form_stabilization(weak_form, "model.weak_forms[%s]" % (
            weak_form.get("label", "?") if isinstance(weak_form, dict) else "?"))
    for entry in ((doc.get("solution_paths") or {}).get("discretizations") or []):
        if isinstance(entry, dict):
            _check_entry(doc, entry, family)


def _needs(family: str) -> str:
    needs = FAMILIES[family]
    return "; ".join("%s %s" % (k, ", ".join(needs[k])) for k in ("processes", "assumptions")
                     if needs.get(k))
