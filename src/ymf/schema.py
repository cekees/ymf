"""strictyaml schema validators for YMF v0.2.

This module implements the schema described in
``docs/history/schema-v0.2-delta.md``, merged on top of the v0.1 schema in
``docs/history/schema-v0.1.md``. Relative to v0.1, ``unknowns`` widens its
accepted type (bare string OR structured map), and the strong form's
``unknown_provenance`` is replaced by ``provenance``, the key every other
block uses; a structured unknown may carry its own ``provenance`` to
override it. Every other v0.2 addition is optional.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any as AnyType

import strictyaml
from strictyaml import (
    Any,
    Bool,
    Enum,
    Float,
    Int,
    Map,
    MapPattern,
    Optional,
    Seq,
    Str,
)
from strictyaml.validators import OrValidator

from ymf.discretizations import METHODS
from ymf.state import STATES

# ---------------------------------------------------------------------------
# Shared enums (unchanged from v0.1)
# ---------------------------------------------------------------------------

ProvenanceEnum = Enum(
    ["llm_derived", "human_specified", "proteus_derived", "human_edited"]
)

FEFamilyEnum = Enum(["CG", "DG", "RT", "BDM", "RTF", "N1curl"])

# The mathematical kind only. How the value is *supplied* -- a number, a
# formula, or a table -- is orthogonal, and lives in value/formula/series
# below. "hydrograph" used to be listed here, which tangled the two: a
# discharge hydrograph is a tabulated neumann condition, and a stage
# hydrograph a tabulated dirichlet one, which naming it as a type made
# impossible to write.
# slip, open, inflow and characteristic (C42): the normal component of a
# vector given and its tangential traction zero; a declared open boundary
# (the natural flux, C12); a value imposed only where the flow enters; a
# state imposed through the incoming characteristics (a tailwater stage).
# They are for a split discretization's solver: one ADR system runs the
# first four only (ymf.symbolic.adr_problem).
BCTypeEnum = Enum(["dirichlet", "neumann", "robin", "periodic",
                   "slip", "open", "inflow", "characteristic"])

ICTypeEnum = Enum(["constant", "function", "data_source"])

UnitConventionEnum = Enum(["SI", "CGS", "US", "dimensionless"])


# ---------------------------------------------------------------------------
# v0.1 building blocks (unchanged)
# ---------------------------------------------------------------------------

# A space: family and order, and where they apply the basis, the nodes of a
# Lagrange basis and the Bernstein operator (ymf.spaces, checked on load).
SpaceDef = Map(
    {
        "family": FEFamilyEnum,
        "order": Int(),
        Optional("basis"): Str(),
        Optional("nodes"): Str(),
        Optional("bernstein_operator"): Bool(),
    }
)

# A stabilization: the method alone (``SUPG``) or a block (ymf.stabilization,
# checked on load): its length scale, the lag of its subgrid error, and the
# shock-capturing viscosity with its parameters (or ``none``, stated).
ShockCapturingDef = Str() | Map(
    {
        Optional("factor"): Float(),
        Optional("beta"): Float(),
        Optional("reference"): Float(),
        Optional("lagged"): Bool(),
        # the older spellings proteus's dispatcher reads (ymf.vocabulary.ALIASES)
        Optional("lag"): Bool(),
        Optional("sc_beta"): Float(),
        Optional("sc_uref"): Float(),
    }
)

# A viscosity ``factor h_e`` where ``|of| > beyond`` (ymf.stabilization.resolve): proteus's RDLS background diffusion.
BackgroundDiffusionDef = Map({Optional("factor"): Float(), Optional("of"): Str(), Optional("beyond"): Str()})

# A block without ``method`` states shock capturing alone (``method: none``), ymf.stabilization.resolve.
StabilizationDef = Str() | Map(
    {
        Optional("method"): Str(),
        Optional("tau"): Str(),
        Optional("lagged"): Bool(),
        Optional("lag"): Bool(),
        Optional("metric"): Str(),
        Optional("advecting_velocity"): Str(),
        Optional("shock_capturing"): ShockCapturingDef,
        Optional("background_diffusion"): BackgroundDiffusionDef,
    }
)

# What a weak form says of its stabilization, as terms rather than a sentence (ymf.stabilization.weak_check, checked on
# load). ``method``, ``tau``, ``lagged`` and ``shock_capturing`` are a stabilization block's own (StabilizationDef, what
# ymf.stabilization.resolve reads and the kernel generator takes); the rest says what the method adds to the bilinear
# form: ``tau_formulas`` (each tau as a formula in the symbols of ``constants``), ``constants`` (the numbers the tau
# formulas and the terms are written with), ``symbols`` (what each symbol of the formulas and terms means) and
# ``terms`` (each stabilization term, named, as written in ``bilinear``).
WeakStabilizationDef = Map(
    {
        "method": Str(),
        Optional("tau"): Str(),
        Optional("lagged"): Bool(),
        Optional("metric"): Str(),
        Optional("advecting_velocity"): Str(),
        Optional("shock_capturing"): ShockCapturingDef,
        Optional("background_diffusion"): BackgroundDiffusionDef,
        Optional("tau_formulas"): MapPattern(Str(), Str()),
        Optional("constants"): MapPattern(Str(), Float()),
        Optional("symbols"): MapPattern(Str(), Str()),
        Optional("terms"): MapPattern(Str(), Str()),
    }
)

WeakFormDef = Map(
    {
        "label": Str(),
        "provenance": ProvenanceEnum,
        "derivation": Str(),
        "solution_spaces": Map({"trial": Str(), "test": Str()}),
        Optional("inf_sup_stability"): Str(),
        Optional("existence_note"): Str(),
        Optional("uniqueness_note"): Str(),
        Optional("regularity_note"): Str(),
        "bilinear": Str(),
        "linear": Str(),
        Optional("boundary_conditions"): Str(),
        Optional("stabilization_method"): Str(),
        # the stabilization as terms (additive: a weak form without it validates as before)
        Optional("stabilization"): WeakStabilizationDef,
        Optional("notes"): Str(),
    }
)

FiniteElementDef = Map(
    {
        Optional("velocity"): SpaceDef,
        Optional("pressure"): SpaceDef,
        Optional("fields"): SpaceDef,
        # the polynomial degree of the mesh map: 1 = affine, 2 = quadratic ... (ymf.spaces)
        Optional("geometry_order"): Int(),
    }
)

SolverConfig = Map(
    {
        Optional("type"): Enum(
            ["linear", "nonlinear", "time_marching", "saddle_point"]
        ),
        Optional("nonlinear_solver"): Enum(["newton", "broyden", "line_search"]),
        # direct or iterative: what is asked of the linear solve, which each
        # solver maps to its own options (or refuses); or a package, which
        # is a request of its kind (ymf.vocabulary.LINEAR_SOLVERS)
        Optional("linear_solver"): Enum(["direct", "iterative",
                                         "petsc", "mumps", "umfpack", "superlu"]),
        # PETSc options, without the leading dash, for linear_solver petsc
        # or mumps: {ksp_type: cg, pc_type: gamg}. Values are passed as
        # written; an option that takes none is given "".
        Optional("petsc_options"): MapPattern(Str(), Str()),
        Optional("tolerance"): Float(),
        # the nonlinear iteration's own stopping words (proteus n-module nl_atol_res, nl_rtol_res; max_iterations is
        # maxNonlinearIts): checked on load in ymf.vocabulary
        Optional("nonlinear_atol"): Float(),
        Optional("nonlinear_rtol"): Float(),
        Optional("max_iterations"): Int(),
    }
)

# How a run is made, not what is solved (C5 R1; ymf.vocabulary.RUN_KEYS says each key's proteus option): restart,
# wall-clock budget, archiving, a PETSc options file, the mesh partition. Absent keys are today's behaviour. The block
# is left out of an output's key (ymf.closure.input_slice): the same problem restarted or run on a partition is the
# same input. The time-step words (dt_init, dt_fixed) are step_control's and the nonlinear stopping words the solver's,
# where they change the result and so the key.
RunDef = Map({
    Optional("hot_start"): Bool(),
    Optional("hot_start_time"): Float(),
    Optional("hot_start_mode"): Str(),
    Optional("state"): Str(),
    Optional("wall_limit"): Str(),
    Optional("archive_all_steps"): Bool(),
    Optional("petsc_file"): Str(),
    Optional("partition_type"): Str(),
})

# No from_weak_form here. An analytical solution solves the strong form;
# the weak formulation is the business of theory and numerics. (Non-classical
# solutions built directly from the integral form of a conservation law are a
# real thing, but they are not what this key meant, and nothing used it.)
AnalyticalEntry = Map(
    {
        "name": Str(),
        "provenance": ProvenanceEnum,
        "method": Str(),
        "solution": Map(
            {
                "formula": Str(),
                Optional("notes"): Str(),
                Optional("derivation_source"): Str(),
                Optional("domain_restriction"): Str(),
            }
        ),
    }
)

# --- splitting a discretization into sub-problems (C42) ---------------------
# A split discretization solves the model as a sequence of sub-problems in
# one time step: two-phase level-set flow as flow, VOF, level set,
# redistancing and mass correction. Each names the model equations it
# solves, or the constraint it enforces, the unknowns it introduces, what it
# reads from the others and when, and how it is solved. ymf checks the
# structure and the names (ymf.references); a solver's dispatcher maps a
# sub-problem onto a module.

#: when a sub-problem reads another's field: as the previous system step
#: left it, or as an earlier sub-problem of this step left it
LagAtEnum = Enum(["previous_step", "current_step"])

SymbolBinding = Map({
    Optional("meaning"): Str(),        # e.g. element_size
    Optional("formula"): Str(),        # e.g. "1.5 h"
    Optional("value"): Float(),
    Optional("proteus"): Any(),        # an interim hint, see SubproblemDef
})

#: how one sharp function is made smooth: heaviside: {by: smoothed_heaviside,
#: width: ε}; inverse: {by: wet_dry_cutoff, of: h, width: hε} reads every
#: negative power of the unknown h through its regularized reciprocal
RegularizeDef = Map({"by": Str(), Optional("width"): Str(), Optional("of"): Str()})

SubproblemDef = Map({
    "name": Str(),
    # model equations (by name) this sub-problem solves
    Optional("solves"): Seq(Str()),
    # a constraint it restores ("|∇φ| = 1", "heaviside(φ) = χh"), in the notation
    Optional("enforces"): Str(),
    # an unknown it adds: an auxiliary carrier of a model quantity
    # (approximates), or a correction to a model unknown (correction_of)
    Optional("introduces"): Map({
        "name": Str(),
        Optional("approximates"): Str(),
        Optional("correction_of"): Str(),
        Optional("units"): Str(),
    }),
    # the equation of an introduced unknown, or of a constraint's solve, and
    # the unknown it determines (default: the one this sub-problem introduces)
    Optional("equation"): Str(),
    Optional("for"): Str(),
    Optional("initial_condition"): Str(),
    # what it reads from elsewhere: name -> when, or {via: sub-problem, at:
    # when}; with `of`, the name is a copy of that field under a name of its
    # own (redistancing reads φs, the level set before it changes φ)
    # carried_by: the introduced unknown a lagged coefficient is read as
    # (χ via VOF is χh); written by closure (ymf.explicit), checked on load
    Optional("lags"): MapPattern(Str(), LagAtEnum | Map({
        Optional("via"): Str(), "at": LagAtEnum, Optional("of"): Str(),
        Optional("carried_by"): Str()})),
    # what it hands back: name -> replace | add | mass_quadrature | ...
    Optional("writes_back"): MapPattern(Str(), Str()),
    Optional("pseudo_time"): Enum(["steady"]),
    # dofs held at their starting value: those of `unknown` whose starting value is within `within` (an expression of
    # the sub-problem's binds) of zero: proteus's RDLS interface pin. A constraint on dofs, not a term of the weak form.
    Optional("pin"): Map({"unknown": Str(), "within": Str(), Optional("to"): Enum(["start_value"])}),
    # proteus's RDLS freezeLevelSet = 0 (C18): a weak Dirichlet term pinning `unknown` to the field `reference` read at the
    # start of the solve, on the interface band of the regularized Dirac of width `width`; the driver switches it per solve
    # (ymf.symbolic.split._interface_dirichlet). Unstated: no term, as before.
    Optional("interface_dirichlet"): Map({
        "reference": Str(), "width": Str(), Optional("unknown"): Str(), Optional("factor"): Float(),
        Optional("active"): Str()}),
    # proteus's RDLS ELLIPTIC_REDISTANCING 1, 2, 3 (C18): the eikonal row replaced by an elliptic one (ymf.vocabulary
    # ELLIPTIC_MODES; ymf.symbolic.split._elliptic_redistancing). Unstated: the eikonal row, as before.
    Optional("elliptic_redistancing"): Map({
        "mode": Str(), "of": Str(), "width": Str(), Optional("potential"): Str(), Optional("penalty"): Str(),
        Optional("background_dissipation"): Float(), Optional("reference"): Str()}),
    Optional("spin_up"): Bool(),
    # what it does, a word of ymf.vocabulary.ROLES for the model's family;
    # read from the structure above and written by closure, so a stated
    # role is checked against it (ymf.vocabulary.check)
    Optional("role"): Str(),
    Optional("binds"): MapPattern(Str(), SymbolBinding),
    # replaces the entry's regularize: for this sub-problem's sharp functions
    Optional("regularize"): MapPattern(Str(), RegularizeDef),
    Optional("finite_element"): FiniteElementDef,
    Optional("time_integration"): Str(),
    Optional("stabilization"): StabilizationDef,
    # coefficients of the model this sub-problem freezes: name -> previous_step
    # | previous_iterate (ymf.vocabulary.LAG_WHEN), checked on load
    Optional("lagged_coefficients"): MapPattern(Str(), Str()),
    # the dispersive family's closure, the coefficients it supplies and the
    # auxiliary unknowns it introduces (ymf.dispersion, checked on load)
    Optional("dispersion"): Map({
        "closure": Str(),
        Optional("closes"): Seq(Str()),
        Optional("auxiliaries"): Seq(Map({
            "name": Str(), "role": Str(), Optional("units"): Str(), Optional("initial"): Str()})),
    }),
    Optional("solver"): SolverConfig,
    # options a dispatcher cannot infer yet, for one solver: an interim hint
    # it checks against what it infers, and drops once it covers them
    Optional("proteus"): Any(),
})

DiscretizationEntry = Map(
    {
        "name": Str(),
        "provenance": ProvenanceEnum,
        # A weak form's label. Integer indices into weak_forms used to be
        # accepted too; they are not, because "remove:" can delete a weak
        # form and silently renumber every index after it. May be omitted
        # when the document has exactly one weak form -- ymf.references
        # fills it in during composition.
        Optional("from_weak_form"): Str(),
        Optional("finite_element"): FiniteElementDef,
        Optional("discretization"): Any(),
        # with sub-problems, the default of each one's stabilization
        Optional("stabilization"): StabilizationDef,
        # with sub-problems, the default each one's own solver: refines
        "solver": SolverConfig,
        # split into sub-problems, solved in this order each step
        Optional("subproblems"): Seq(SubproblemDef),
        # symbols the discretization supplies and the model may not use:
        # the element size h, a smoothing width ε = 1.5 h
        Optional("binds"): MapPattern(Str(), SymbolBinding),
        # sharp model functions replaced by smooth ones: heaviside -> a
        # smoothed Heaviside of width ε
        Optional("regularize"): MapPattern(Str(), RegularizeDef),
        Optional("step_control"): Map({
            Optional("type"): Str(),
            Optional("cfl"): Float(),
            Optional("step_exact"): Bool(),
            # the first step and, with `fixed`, the step (proteus dt_init, dt_fixed)
            Optional("dt_init"): Float(),
            Optional("dt_fixed"): Float(),
        }),
        # how a run is made (restart, wall limit, archiving, PETSc file, partition): RunDef
        Optional("run"): RunDef,
        Optional("flux_method"): Str(),
        Optional("numerical_flux"): Str(),
        Optional("discretization_details"): Str(),
        Optional("proteus_modules"): Map({"physics": Str(), "numerics": Str()}),
        # --- v0.2 additions ---
        # How the model is reduced to a computable problem, and so which of
        # the blocks below this entry needs: mesh (the default), neural, or
        # particle. See ymf.discretizations, which also says what each
        # method still lacks; the fields here are optional so that a
        # missing one is reported with a hint, not as a schema error.
        Optional("method"): Enum(list(METHODS)),
        # The mesh a run uses: cells along each side of the domain's box,
        # or h, the element size of an unstructured mesh of any other
        # region (one of the two), and levels of uniform refinement of that
        # coarsest mesh. A list is a study: each value is one realization
        # (see ymf.closure).
        Optional("mesh"): Map({
            # cells: one count for every axis, a study of counts, one count per
            # axis ({x: 80, y: 40}), or a study of those (ymf.discretizations)
            Optional("cells"): Int() | MapPattern(Str(), Int()) | Seq(Int() | MapPattern(Str(), Int())),
            Optional("h"): Float() | Seq(Float()),
            Optional("levels"): Int() | Seq(Int()),
        }),
        # The degree the element and facet quadrature integrates exactly
        # (a simplex Gauss rule of that degree), for the mesh method. Stated,
        # it is part of the input: a solve with another degree is another
        # output. Absent, the solver picks its own, and the record says which.
        Optional("quadrature"): Map({"degree": Int()}),
        # method: neural -- a network trained on the equations (PINN, weak
        # adversarial network). A schema so far: no outputs are planned.
        Optional("neural"): Map({
            Optional("width"): Int() | Seq(Int()),
            Optional("depth"): Int() | Seq(Int()),
            Optional("points"): Int() | Seq(Int()),
            Optional("activation"): Str(),
            Optional("training"): Any(),
        }),
        # method: particle -- a meshless particle method (RKPM, SPH). A
        # schema so far: no outputs are planned.
        Optional("particle"): Map({
            Optional("spacing"): Float() | Seq(Float()),
            Optional("kernel"): Str(),
            Optional("support"): Float(),
        }),
        Optional("roughness_source"): Map(
            {
                "type": Str(),
                Optional("land_cover_data"): Map(
                    {
                        "source": Str(),
                        Optional("resolution"): Str(),
                        Optional("url"): Str(),
                    }
                ),
                Optional("reference"): Str(),
                Optional("lookup_table"): Str(),
            }
        ),
    }
)

DiscretizationCategory = Map(
    {
        "analytical": Seq(AnalyticalEntry),
        "discretizations": Seq(DiscretizationEntry),
    }
)

PhysicalModelDef = Map(
    {
        "provenance": ProvenanceEnum,
        Optional("processes"): Seq(Str()),
        Optional("assumptions"): Seq(Str()),
        # the model family (ymf.vocabulary.FAMILIES) the processes and
        # assumptions identify; written by closure, checked if stated
        Optional("family"): Str(),
        Optional("source_document"): Str(),
        Optional("notes"): Str(),
    }
)

# ---------------------------------------------------------------------------
# v0.2 additions
# ---------------------------------------------------------------------------

# --- unknowns: BREAKING widen from Seq(Str()) to Seq(Str() | Map(...)) ---
UnknownDef = Str() | Map(
    {
        "name": Str(),
        Optional("units"): Str(),
        Optional("std_name"): Str(),
        # Overrides strong_form.provenance for this unknown alone.
        Optional("provenance"): ProvenanceEnum,
        # 0 for a scalar (the default), 1 for a vector with one component
        # per space dimension.
        Optional("rank"): Int(),
    }
)

InitialConditionDef = Map(
    {
        "field": Str(),
        "type": ICTypeEnum,
        Optional("value"): Float(),
        Optional("formula"): Str(),
        Optional("source"): Str(),
        Optional("source_url"): Str(),
        Optional("temporal"): Str(),
        Optional("units"): Str(),
    }
)

_CONDITION_FIELDS = {
    "variable": Str(),
    "type": BCTypeEnum,
    # Where an alias expands (ymf.conditions): which part of a vector the
    # condition is on, which part of the region it holds on, how it is
    # imposed (C12: a property of each condition), and what it expanded from.
    # A component is the normal or tangential part on the boundary, or one
    # Cartesian component (x, y, z: the vector's first, second, third).
    Optional("component"): Enum(["normal", "tangential", "x", "y", "z"]),
    Optional("only"): Enum(["inflow", "incoming_characteristics"]),
    # The part of the region the condition holds on, a predicate like a
    # region's where ("x = 0 and 0.4 ≤ y ≤ 0.6"): a state imposed on part of
    # a boundary. On that part it replaces the region's conditions on the
    # same variable that have no part; they hold on the rest (ymf.conditions).
    Optional("part"): Str(),
    # The value taken from another sub-problem's trace on the boundary
    # (coupled sub-problems): instead of value, formula or series. `of` is the
    # field read (default the condition's own variable), `via` the sub-problem
    # whose trace it is, `at` when, as a lag says it. Dirichlet kinds only.
    Optional("trace"): Map({Optional("of"): Str(), "via": Str(), "at": LagAtEnum}),
    Optional("imposed"): Enum(["strong", "weak", "none"]),
    # a weak (Nitsche) condition's penalty, over h, and its adjoint term
    # (ymf.boundaries); checked on load against the condition's type
    Optional("penalty"): Float(),
    Optional("form"): Enum(["symmetric", "nonsymmetric", "incomplete"]),
    # the porosity weight of the face term of a Dirichlet condition in a model with a porosity coefficient:
    # omitted (proteus's n (p_bc - p); the default) or included (theta n (p_bc - p)); ymf.boundaries.POROSITY_FACE
    Optional("porosity_face"): Str(),
    Optional("expanded_from"): Map({Optional("type"): Str(), Optional("set"): Str()}),
    Optional("value"): Float(),
    # A value that varies along the boundary or in time: an expression
    # in x, y, z, t and the coefficients; "(a, b)" for a vector variable.
    Optional("formula"): Str(),
    # The value as tabulated data rather than a formula -- a measured or
    # design record, which is the one thing that cannot be written as an
    # expression. Pairs of [t, value], t ascending. Linear between
    # samples; outside the range the end value is held, because
    # extrapolating a record past its end is not something to do
    # quietly.
    #
    # Available to any type: with neumann this is a discharge
    # hydrograph, with dirichlet a stage hydrograph or a measured inlet
    # temperature.
    Optional("series"): Seq(Seq(Float())),
    # A robin condition, alpha*u + beta*(q.n) = g: alpha and beta here,
    # g in value or formula like any other right-hand side. Expressions,
    # so they may vary along the boundary.
    Optional("alpha"): Str(),
    Optional("beta"): Str(),
    Optional("units"): Str(),
    Optional("source"): Str(),
    Optional("source_url"): Str(),
    Optional("temporal"): Str(),
}

BoundaryConditionDef = Map({"region": Str(), **_CONDITION_FIELDS})

# A condition set: conditions without a region, defined once in a model
# (free_slip, atmosphere) and applied to regions by a problem's
# boundary_sets. ymf.normalize.boundary_conditions expands them.
ConditionDef = Map(dict(_CONDITION_FIELDS))

# A domain is the notation short form -- "Ω = [0, 1] × [0, 1],  t ∈ (0, 50]",
# which means a box and is parsed by ymf.symbolic -- or a mapping tagged by
# kind. See ymf.domain, which checks the mapping against its kind; the schema
# only says what keys may appear, because strictyaml cannot express "these
# keys given that kind" and a message naming the kind is worth more than one
# naming the schema.
DomainDef = Str() | Map(
    {
        "kind": Enum(["box", "piecewise_linear", "discrete", "file"]),
        Optional("name"): Str(),
        Optional("dimension"): Int(),
        Optional("units"): Str(),
        # the time interval of a transient model, as the notation
        # form states it ("..., t ∈ (0, 50]")
        Optional("time"): Seq(Float()),
        # A name for each boundary, so a condition can say "bottom" instead
        # of 3. The integer is the flag Proteus and the mesh generators use.
        Optional("boundary_tags"): MapPattern(Str(), Int()),
        # kind: box
        Optional("lower"): Seq(Float()),
        Optional("upper"): Seq(Float()),
        # kind: piecewise_linear -- a boundary representation
        Optional("vertices"): Seq(Seq(Float())),
        Optional("segments"): Seq(Seq(Int())),
        Optional("facets"): Any(),
        Optional("volumes"): Any(),
        Optional("holes"): Seq(Seq(Float())),
        # A region carries its own flag; vertex/segment/facet flags stay
        # parallel arrays, which is what they are and what Proteus holds.
        Optional("regions"): Seq(Map({"point": Seq(Float()),
                                      Optional("flag"): Int()})),
        Optional("vertex_flags"): Seq(Int()),
        Optional("segment_flags"): Seq(Int()),
        Optional("facet_flags"): Seq(Int()),
        # kind: discrete -- already a mesh, in the archive's vocabulary
        # (ymf.domain says which of these it needs; facets is above)
        Optional("topology"): Any(),
        Optional("geometry"): Any(),
        Optional("attributes"): Any(),
        Optional("provenance"): Any(),
        # kind: file -- someone else's language
        Optional("format"): Str(),
        Optional("path"): Str(),
        Optional("bounds"): Map({"lower": Seq(Float()), "upper": Seq(Float())}),
    }
)

ScaleDef = Map(
    {
        Optional("value"): Float(),
        Optional("units"): Str(),
        Optional("derived"): Bool(),
        Optional("formula"): Str(),
    }
)

# A coefficient is a number, a map, or an expression -- tried in that order.
#
# Typing this mattered more than it looks. It used to be Any(), under which
# strictyaml returns every scalar as a string: "kappa: 1.0e-3" loaded as the
# string '1.0e-3'. Only compute_dimensionless_numbers coerced it, so every
# other consumer saw a string, and a formula coefficient that referred to a
# numeric one silently dropped out of scope, taking any number built on it.
#
# Float() first, so a numeric scalar is a number however it was written --
# and so strictyaml agrees with the pyyaml that reads a spec carried inside
# an archive. Str() last, as the fallback for an expression ("π²",
# "ρ/(2μ) - sqrt(ρ²/(4μ²) + 4π²)"), which is a coefficient too.
#
# The map form keeps every key optional on purpose: a model file declares
# "ρ: {units: kg/m3}" with no value, leaving the value to the problem that
# extends it.
CoefficientMapDef = Map(
    {
        Optional("value"): Float(),
        Optional("units"): Str(),
        Optional("formula"): Str(),
        # the unknowns a formula follows, directly or through another
        # coefficient; written by closure (ymf.explicit), checked on load
        Optional("depends_on"): Seq(Str()),
        # what the coefficient means, a word of
        # ymf.vocabulary.COEFFICIENT_ROLES (density, gravity, bed_elevation):
        # a solver finds a coefficient by its role, not its name
        Optional("role"): Str(),
    }
)

CoefficientDef = Float() | CoefficientMapDef | Str()

# Any named scale, not a fixed set.
#
# This was a closed Map of six: length, velocity, time, density, viscosity,
# temperature. A problem with a diffusivity or a pressure scale had nowhere
# to put it and had to leave it out of its dimensionless numbers.
#
# Those six keep their meaning: characteristic_scale_values aliases them to
# the bare names L, U, rho, mu, T that the report's formulas use. Any other
# name resolves under itself, so "diffusivity: {value: 1.0e-3}" is usable in
# a formula as "diffusivity".
CharacteristicScalesDef = MapPattern(Str(), ScaleDef)

DimensionlessNumberDef = Map({"formula": Str(), Optional("value"): Float()})

UnitsDef = Map(
    {
        Optional("convention"): UnitConventionEnum,
        Optional("default"): Bool(),
    }
)

MeshGenerationDef = Map(
    {
        "source": Str(),
        Optional("source_url"): Str(),
        Optional("format"): Str(),
        Optional("vertical_datums"): Map(
            {Optional("horizontal"): Str(), Optional("vertical"): Str()}
        ),
        Optional("resolution_target"): Float(),
        Optional("filter"): Map(
            {
                Optional("method"): Str(),
                Optional("kernel"): Str(),
                Optional("sigma"): Float(),
            }
        ),
    }
)

# ---------------------------------------------------------------------------
# StrongFormDef (updated: widened unknowns + new IC/BC)
# ---------------------------------------------------------------------------

StrongFormDef = Map(
    {
        # Covers the equations and the choice of unknowns. Earlier drafts
        # called this "unknown_provenance", which read as "provenance unknown".
        "provenance": ProvenanceEnum,
        "unknowns": Seq(UnknownDef),  # CHANGED in v0.2: was Seq(Str())
        "equation_formulation": Str(),
        # "Ω = [0, 1] × [0, 1]", optionally ", t ∈ (0, 50]" for the time
        # interval of a transient problem.
        "domain": DomainDef,
        # geometry is a membership test in the spec notation: "∂Ω" (all of
        # it), "y = 0 or y = H", "x = 0 and y = 0".
        # "where" is a membership predicate, not geometry: "∂Ω" (all of
        # it), "y = 0 or y = H", "x = 0 and y = 0". adr_problem already
        # calls this thing "where" in the conditions it returns.
        # a region is named by a predicate (where) or by the mesh's boundary
        # tags (tags: ints, or names the domain's boundary_tags resolve),
        # exactly one of the two (ymf.references)
        "boundary_regions": Seq(Map({"name": Str(), Optional("where"): Str(),
                                     Optional("tags"): Seq(Int() | Str())})),
        Optional("initial_conditions"): Seq(InitialConditionDef),
        Optional("boundary_conditions"): Seq(BoundaryConditionDef),
        # named sets of conditions, and the regions they apply to: a model
        # says what free_slip and atmosphere mean, a problem where they hold
        Optional("condition_sets"): MapPattern(Str(), Seq(ConditionDef)),
        Optional("boundary_sets"): Seq(Map({"region": Str(), "set": Str()})),
        Optional("coefficients"): MapPattern(Str(), CoefficientDef),
        # The equations, one string per (vector or scalar) equation, in the
        # notation of ymf.symbolic.notation -- "∂T/∂t = ∇·(κ∇T)  in Ω",
        # "ρ ∂v/∂t + ∇·(ρ v⊗v) − μΔv + ∇p = f" -- ordered like the unknowns.
        # Or named, saying which unknown each determines: a sub-problem of
        # a discretization names the equations it solves, and an extending
        # file merges onto an equation by its name.
        Optional("equations"): Seq(Str() | Map({
            "name": Str(),
            Optional("for"): Str(),
            "equation": Str(),
            Optional("provenance"): ProvenanceEnum,
            Optional("notes"): Str(),
        })),
    }
)

# ---------------------------------------------------------------------------
# model (updated: + characteristic_scales, units, mesh_generation)
# ---------------------------------------------------------------------------

# --- gauges: what a run measures as it goes (C22) -----------------------------
# The shape planned in FORCE_HISTORY_GAUGES_PLAN step 4: proteus's point,
# line and line-integral gauges, and the boundary-integral gauge (forces and
# moments per boundary region) that replaces RANS2P's and RANS3PF's history
# files. What each kind needs is checked on load (ymf.references).
GaugeKindEnum = Enum(["point", "line", "line_integral", "boundary_integral"])
GaugeQuantityEnum = Enum(["wetted_area", "force_pressure", "force_viscous", "force", "moment"])

GaugeDef = Map({
    Optional("name"): Str(),
    "kind": GaugeKindEnum,
    # point, line, line_integral: the fields sampled (unknowns or coefficients)
    Optional("fields"): Seq(Str()),
    Optional("points"): Seq(Seq(Float())),
    # each line is two points, its ends
    Optional("lines"): Seq(Seq(Seq(Float()))),
    # boundary_integral: boundary regions, and what is integrated over each
    Optional("tags"): Seq(Str()),
    Optional("quantities"): Seq(GaugeQuantityEnum),
    Optional("moment_point"): Seq(Float()),
    Optional("sample_rate"): Float(),
    # point, line, line_integral: the window [t0, t1] the gauge samples in (a deck's activeTime); none: the whole run
    Optional("active_time"): Seq(Float()),
    Optional("file"): Str(),
})

ModelDef = Map(
    {
        "name": Str(),
        Optional("physical_model"): PhysicalModelDef,
        Optional("strong_form"): StrongFormDef,
        Optional("weak_forms"): Seq(WeakFormDef),
        Optional("characteristic_scales"): CharacteristicScalesDef,
        Optional("dimensionless_numbers"): MapPattern(Str(), DimensionlessNumberDef),
        Optional("units"): UnitsDef,
        Optional("mesh_generation"): MeshGenerationDef,
        Optional("gauges"): Seq(GaugeDef),
    }
)

# ---------------------------------------------------------------------------
# Top-level YMF schema
# ---------------------------------------------------------------------------

YMF_SCHEMA = Map(
    {
        "model": ModelDef,
        "solution_paths": DiscretizationCategory,
        Optional("vvuq"): Map(
            {Optional("verification"): Any(), Optional("validation"): Any()}
        ),
        # File-level keys, see ymf.compose. "extends" names the document
        # this one builds on; "ymf_state" says how far the document has got
        # (abstract, well-posed, discretized, closed: see ymf.state), and is
        # checked against its content; "composition" is written by the
        # loader into a composed document.
        Optional("extends"): Str(),
        Optional("ymf_state"): Enum(list(STATES)),
        # "generated" says a tool wrote this file, from what, and digests
        # of what it read and what it wrote: see ymf.generated.
        Optional("generated"): Map({
            "by": Str(),
            "reads": Enum(["model_without_weak_forms", "model_and_analytical"]),
            "from": Str(),
            "content": Str(),
        }),
        Optional("composition"): Any(),
        # "remove" lists paths this file drops from what it extends --
        # "model.physical_model.assumptions[incompressible]". Composition
        # could only add and change before, so dropping an assumption or a
        # field took a new model file even when the change was one line.
        Optional("remove"): Seq(Str()),
    }
)


def _partial(validator, keep=()):
    """The same validator with every mapping key made optional.

    Used for files that hold only part of a problem: a model, or a problem
    that extends one. Entries of lists are relaxed too, except for the key
    that names them (``name`` or ``label``): a file may change one field of
    an inherited discretization by naming it and giving only that field.
    The composed document is validated in full, so an entry that is new
    and incomplete is still caught there.

    Both sides of an alternative are relaxed too: the domain is the notation
    string or a mapping, and a file that tags an inherited region writes
    ``boundary_tags`` without restating its ``kind``. The composed domain
    is checked against its kind by ymf.domain.
    """
    if isinstance(validator, OrValidator):
        return OrValidator(_partial(validator._validator_a, keep),
                           _partial(validator._validator_b, keep))
    if isinstance(validator, Map):
        return Map({
            (key if isinstance(key, Optional) or key in keep else Optional(key)):
                _partial(value)
            for key, value in validator._validator.items()
        })
    if isinstance(validator, Seq) and isinstance(validator._validator, Map):
        return Seq(_partial(validator._validator, keep=("name", "label")))
    return validator


#: :data:`YMF_SCHEMA` with every section and field optional, for model files
#: and for the individual files of an ``extends`` chain.
PARTIAL_YMF_SCHEMA = _partial(YMF_SCHEMA)


# YMF documents and examples use YAML flow-style collections extensively
# (e.g. ``unknowns: [u, p]``, ``fields: {family: CG, order: 2}``).
# strictyaml disallows flow style by default (``allow_flow_style=False``)
# as a style-consistency feature; YMF explicitly opts back in since flow
# style is idiomatic for short inline lists/maps throughout the schema.
_ALLOW_FLOW_STYLE = True


def load_ymf(path: str | Path) -> AnyType:
    """Load and validate a YMF YAML file, returning a plain Python object.

    A file with ``extends`` is composed with the documents it builds on, and
    a ``ymf_state: abstract`` file is validated as a partial document; see
    :mod:`ymf.compose` and :mod:`ymf.state`. Raises ``strictyaml.YAMLValidationError`` on schema
    violations, naming the file that holds the error.
    """
    from ymf.compose import load_composed  # ymf.compose imports this module

    return load_composed(path)


def validate_ymf(text: str) -> AnyType:
    """Validate a YMF document already loaded as a string; returns plain data.

    Does not follow ``extends``, which needs a file to resolve paths
    against; use :func:`load_ymf` for that.
    """
    from ymf.compose import _KEY_ALIASES

    import re as _re
    for was, now in _KEY_ALIASES.items():
        text = _re.sub(r"^%s:" % was, "%s:" % now, text, flags=_re.M)
    parsed = strictyaml.dirty_load(
        text, YMF_SCHEMA, allow_flow_style=_ALLOW_FLOW_STYLE
    )
    return parsed.data
