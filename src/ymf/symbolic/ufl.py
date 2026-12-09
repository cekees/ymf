"""A YMF spec -> UFL forms (FEniCS / Firedrake's form language), from the ADR classification.

:func:`forms` reads a composed spec, sorts every scalar residual into Proteus's advection-diffusion-reaction slots
(:func:`ymf.symbolic.adr.classify`, at the sympy level, before ``to_code``) and writes the residual ``F(u; w)`` and
its Jacobian ``J = derivative(F, u)`` in UFL, for a second solver (dolfinx, Firedrake) of the same spec: a check on
Proteus's numbers, and a route to generated kernels. It needs sympy and ``fenics-ufl`` (``pip install 'ymf[ufl]'``);
the rest of ymf does not import it.

The Galerkin residual, one line per scalar component ``i`` with its test function ``w_i`` (steady: no ``m`` line)::

    F_i = (m_i(u) - m_i(u_n))/dt w_i dx  -  (f_i - a_i grad phi_i) . grad w_i dx  +  (r_i + H_i) w_i dx
          + (f_i . n) w_i ds  +  [Neumann / Robin data] w_i ds

``dt`` and ``t`` are ``Constant`` s (backward Euler; ``t`` is the new time level), ``u`` is one ``Coefficient`` on the
(mixed) element of the discretization's ``finite_element`` (a vector unknown is one vector sub-element: Taylor-Hood is
``velocity: {CG, 2}, pressure: {CG, 1}``), and the sympy -> UFL printer (:func:`to_ufl`) maps ``x y z`` to the
``SpatialCoordinate``, ``D(u_k, j)`` to ``u_k.dx(j)`` and the elementary functions to ``ufl.*``. The boundary integral
of the advective flux is the by-parts term of ``-(f . grad w)`` over every facet (a Dirichlet facet removes it with its
test function); a ``neumann`` value is the outward diffusive flux ``(-a grad phi) . n`` (the sign of
``adr_problem``), and ``robin`` ``alpha u + beta q.n = g`` supplies ``q.n = (g - alpha u)/beta``. Dirichlet values
are returned as data (``region`` tags or the whole boundary, a UFL value and its numpy code), never as a form.

**Residual stabilization** is read from the spec's ``stabilization`` (the discretization's block, else the block of
its weak form, else the word of the weak form's ``stabilization_method``; or the ``stabilization=`` argument): ``SUPG``
for a scalar equation, ``ASGS`` (SUPG/PSPG) for a velocity-pressure system. Taus are the ones Proteus records
(``proteus.ADRProblem.stabilization_record``, ``proteus.DispatchWeak``; ``G = K^T K`` with ``K = JacobianInverse``,
``h = CellDiameter``, ``v`` the advective velocity ``f' - a' grad phi``):

* scalar, ``tau: metric``: ``1/sqrt(v.G v + CI nu^2 G:G + 4 r'^2 + 4 m_t'^2 + 1e-8)``, ``CI = 36^2``, ``nu`` the
  largest diagonal entry of ``a`` times ``phi'``; added: ``tau R (v.grad w + div(a grad w) - r' w)``,
  ``R = m_t + div(f - a grad phi) + r`` the strong residual (``tau: element_size``: ``1/(2|v|/h + 4 nu/h^2 + |r'| +
  |m_t'| + 1e-8)``, Proteus's ``calculateSubgridError_ADR_tau`` with stabilization flag 1);
* velocity-pressure, ``tau: metric``: ``tau_v = 1/sqrt(Ct A0^2 + a.G a + 1e-12 + Cd nu^2 G:G)`` with ``a = rho v``,
  ``A0 = rho/dt`` (0 steady), ``Ct = 4``, ``Cd = 36``, ``nu`` the smallest diagonal entry of the momentum diffusion
  tensor, ``tau_p = 1/(eps tr(G) tau_v)``; added: ``tau_v R_m . (rho (v.grad) w + nu lap w + grad q) +
  tau_p R_c div w`` (``tau: element_size``: ``tau_v = 1/(4 nu/h^2 + 2 rho |v|/h + |A0|)``, ``tau_p = 4 nu + 2 rho |v|
  h + |A0| h^2``, ``calculateSubgridErrorNavierStokes2D_GLS_tau``);
* ``lagged: true`` takes the advective velocity of tau from ``u_n`` (a steady problem's ``u_n`` is the previous
  iterate); the residual and the adjoint terms keep ``u``;
* ``shock_capturing`` (scalar): ``nu_sc grad u . grad w`` with ``nu_sc = factor |R| (1/sqrt(gGg + 1e-12))^(2-beta)
  (1/(ref sqrt(G:G + 1e-12)))^(beta-1)`` (metric; ``element_size``: ``factor h |R| / (2 |grad u|)``), from ``u_n``
  where its block says ``lagged``.

``pro weak`` writes the same formulas as text (``tau_formulas``); ``tests/test_ufl.py`` checks the ones here against
that record's constants. ``J`` differentiates ``tau`` too (the exact Newton Jacobian); Proteus's drops ``dtau``.

Refused, by name: ``entropy_viscosity``, FCT (``graph_viscosity_convex_limiting``) and the graph viscosities
(algebraic, not forms), ``exact_cut_cells`` (a field the solver supplies per point), a split discretization's
sub-problems (the coupling between them is the driver's, not UFL), a ``proteus_modules`` entry naming a hand-written
``mprans`` kernel, and a weakly imposed Dirichlet condition (Nitsche; not emitted yet).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sympy
from sympy.core.function import AppliedUndef

try:
    import ufl
    from ufl.finiteelement import AbstractFiniteElement
    from ufl.pullback import MixedPullback, identity_pullback
    from ufl.sobolevspace import H1, L2
except ImportError as exc:                                   # pragma: no cover - the extra is optional
    raise ImportError("ymf.symbolic.ufl needs fenics-ufl: pip install 'ymf[ufl]'") from exc

from ymf.symbolic.adr import classify, to_code
from ymf.symbolic.language import D, Dt, SymbolicError, parse_expression

__all__ = ["forms", "finite_elements", "to_ufl", "UFLForms", "UFLRefusal", "METRIC", "CONSTANTS"]


class UFLRefusal(SymbolicError):
    """A spec (or a part of one) that UFL cannot say, with the reason."""


#: the numbers Proteus's taus are made of (``proteus.ADRProblem.SUPG``, ``proteus.SubgridError.METRIC_TAU``)
CONSTANTS = {"CI": 36.0 * 36.0, "Ct": 4.0, "Cd": 36.0, "epsilon": 1.0}
METRIC = "metric"

_REFUSED_METHODS = {
    "entropy_viscosity": "entropy viscosity is an algebraic (matrix-level) method, not a form",
    "graph_viscosity_smoothness": "graph viscosity is algebraic (it works on the sparsity graph), not a form",
    "graph_viscosity_entropy_residual": "graph viscosity is algebraic (it works on the sparsity graph), not a form",
}
_REFUSED_SCHEMES = {
    "graph_viscosity_convex_limiting": "FCT / convex limiting with graph viscosity is algebraic, not a form",
}
_PROSE = {"none": "none", "": "none", "galerkin": "none", "supg": "SUPG", "asgs": "ASGS", "supg/pspg": "ASGS",
          "pspg/supg": "ASGS"}


# --------------------------------------------------------------------------------------------------------------
# elements: basix's when it is there (dolfinx), a minimal pure-UFL Lagrange element when it is not
# --------------------------------------------------------------------------------------------------------------


def _cellname(cell) -> str:
    """The cell's name (a method in older UFL, a property in newer)."""
    name = cell.cellname
    return name() if callable(name) else name


class _Lagrange(AbstractFiniteElement):
    """A continuous or discontinuous Lagrange element, as much of one as UFL needs to build and differentiate forms."""

    def __init__(self, cell, degree: int, shape: Tuple[int, ...] = (), discontinuous: bool = False):
        self._cell, self._degree, self._shape, self._dg = cell, degree, tuple(shape), discontinuous

    def __repr__(self):
        return "Lagrange(%s, %d, shape=%s%s)" % (_cellname(self._cell), self._degree, self._shape,
                                                 ", dg" if self._dg else "")

    __str__ = __repr__

    def __hash__(self):
        return hash(repr(self))

    def __eq__(self, other):
        return isinstance(other, _Lagrange) and repr(self) == repr(other)

    sobolev_space = property(lambda self: L2 if self._dg else H1)
    pullback = property(lambda self: identity_pullback)
    embedded_superdegree = property(lambda self: self._degree)
    embedded_subdegree = property(lambda self: self._degree)
    cell = property(lambda self: self._cell)
    reference_value_shape = property(lambda self: self._shape)
    sub_elements = property(lambda self: [])


class _Mixed(AbstractFiniteElement):
    def __init__(self, subs: Sequence):
        self._subs = list(subs)
        self._cell = self._subs[0].cell
        self._pullback = MixedPullback(self)

    def __repr__(self):
        return "Mixed(%s)" % ", ".join(map(repr, self._subs))

    __str__ = __repr__

    def __hash__(self):
        return hash(repr(self))

    def __eq__(self, other):
        return isinstance(other, _Mixed) and repr(self) == repr(other)

    sobolev_space = property(lambda self: H1)
    pullback = property(lambda self: self._pullback)
    embedded_superdegree = property(lambda self: max(s.embedded_superdegree for s in self._subs))
    embedded_subdegree = property(lambda self: min(s.embedded_subdegree for s in self._subs))
    cell = property(lambda self: self._cell)
    reference_value_shape = property(lambda self: (sum(s.reference_value_size for s in self._subs),))
    sub_elements = property(lambda self: self._subs)


def _element(cell, family: str, order: int, shape: Tuple[int, ...]):
    if family not in ("CG", "DG"):
        raise UFLRefusal("finite element family %s: UFL elements are built here for CG and DG only" % family)
    try:
        import basix.ufl
    except ImportError:
        return _Lagrange(cell, order, shape, discontinuous=(family == "DG"))
    return basix.ufl.element("DG" if family == "DG" else "Lagrange", _cellname(cell), order, shape=shape)


def _mixed(elements):
    if len(elements) == 1:
        return elements[0]
    try:
        import basix.ufl
    except ImportError:
        return _Mixed(elements)
    return basix.ufl.mixed_element(list(elements))


_CELLS = {1: "interval", 2: "triangle", 3: "tetrahedron"}


# --------------------------------------------------------------------------------------------------------------
# sympy -> UFL
# --------------------------------------------------------------------------------------------------------------

_FUNCTIONS = {
    sympy.sin: "sin", sympy.cos: "cos", sympy.tan: "tan", sympy.asin: "asin", sympy.acos: "acos",
    sympy.atan: "atan", sympy.exp: "exp", sympy.log: "ln", sympy.sinh: "sinh", sympy.cosh: "cosh",
    sympy.tanh: "tanh", sympy.erf: "erf",
}
_RELATIONS = {sympy.Gt: ufl.gt, sympy.Ge: ufl.ge, sympy.Lt: ufl.lt, sympy.Le: ufl.le, sympy.Eq: ufl.eq,
              sympy.Ne: ufl.ne}


class _Scope:
    """What a sympy symbol means in UFL: coordinates, time, and the unknowns' components."""

    def __init__(self, x, t, components: Dict[str, Any]):
        self.x, self.t, self.components = x, t, components


def to_ufl(expr, scope: _Scope):
    """A sympy expression in the spec's unknowns, ``x y z`` and ``t`` as a UFL expression.

    ``D(e, k)`` is ``grad(e)[k]``. Raises :class:`UFLRefusal` for what has no UFL spelling (a sharp function with no
    value at a point, a known field, an unlisted function)."""
    expr = sympy.sympify(expr)
    out = _print(expr, scope)
    return out


def _print(e, s: _Scope):
    if isinstance(e, sympy.Symbol):
        name = e.name
        if name in s.components:
            return s.components[name]
        if name in ("x", "y", "z"):
            return s.x["xyz".index(name)]
        if name == "t":
            return s.t
        raise UFLRefusal("the symbol %s is not a coordinate, time or an unknown, so UFL has nothing to put there "
                         "(a discretization's bound symbol such as h belongs to a split sub-problem)" % name)
    if e.is_Number:
        if e.is_Integer:
            return int(e)
        return float(e)
    if e is sympy.pi:
        return math.pi
    if e is sympy.E:
        return math.e
    if isinstance(e, D):
        return ufl.grad(_print(e.args[0], s))[int(e.args[1])]
    if isinstance(e, Dt):
        raise UFLRefusal("a time derivative inside %s: only the mass slot's c*dt(e) becomes (m - m_n)/dt" % e)
    if isinstance(e, AppliedUndef):
        raise UFLRefusal("%s is a known field another sub-problem supplies: split sub-problems are not emitted" % e)
    if e.has(sympy.DiracDelta):
        raise UFLRefusal("%s has no value at a point (the derivative of heaviside or sign)" % e)
    if isinstance(e, sympy.Add):
        out = _print(e.args[0], s)
        for a in e.args[1:]:
            out = out + _print(a, s)
        return out
    if isinstance(e, sympy.Mul):
        out = _print(e.args[0], s)
        for a in e.args[1:]:
            out = out * _print(a, s)
        return out
    if isinstance(e, sympy.Pow):
        base, power = e.args
        if power.is_Integer:
            return _print(base, s) ** int(power)
        if power == sympy.Rational(1, 2):
            return ufl.sqrt(_print(base, s))
        if power == -sympy.Rational(1, 2):
            return 1.0 / ufl.sqrt(_print(base, s))
        return _print(base, s) ** _print(power, s)
    if isinstance(e, sympy.Abs):
        return abs(_print(e.args[0], s))
    if isinstance(e, sympy.sign):
        return ufl.sign(_print(e.args[0], s))
    if isinstance(e, (sympy.Max, sympy.Min)):
        pick = ufl.max_value if isinstance(e, sympy.Max) else ufl.min_value
        out = _print(e.args[0], s)
        for a in e.args[1:]:
            out = pick(out, _print(a, s))
        return out
    if isinstance(e, sympy.atan2):
        return ufl.atan2(_print(e.args[0], s), _print(e.args[1], s))
    if type(e).__name__ == "hypot":
        return ufl.sqrt(_print(e.args[0], s) ** 2 + _print(e.args[1], s) ** 2)
    if isinstance(e, sympy.Piecewise):
        out = None
        for value, condition in reversed(e.args):
            v = _print(value, s)
            out = v if (out is None or condition == True) else ufl.conditional(_condition(condition, s), v, out)  # noqa: E712
        return out
    for sym, name in _FUNCTIONS.items():
        if isinstance(e, sym):
            return getattr(ufl, name)(_print(e.args[0], s))
    raise UFLRefusal("%s: %s has no UFL spelling here" % (e, type(e).__name__))


def _condition(c, s: _Scope):
    if isinstance(c, sympy.And):
        out = _condition(c.args[0], s)
        for a in c.args[1:]:
            out = ufl.And(out, _condition(a, s))
        return out
    if isinstance(c, sympy.Or):
        out = _condition(c.args[0], s)
        for a in c.args[1:]:
            out = ufl.Or(out, _condition(a, s))
        return out
    for rel, op in _RELATIONS.items():
        if isinstance(c, rel):
            return op(_print(c.args[0], s), _print(c.args[1], s))
    raise UFLRefusal("the condition %s has no UFL spelling here" % (c,))


# --------------------------------------------------------------------------------------------------------------
# reading the spec
# --------------------------------------------------------------------------------------------------------------


def _discretization(doc: Dict[str, Any], name: Optional[str]) -> Optional[Dict[str, Any]]:
    entries = (doc.get("solution_paths") or {}).get("discretizations") or []
    if name is None:
        return entries[0] if entries else None
    for entry in entries:
        if entry.get("name") == name:
            return entry
    raise UFLRefusal("no discretization named %r (have %s)" % (name, ", ".join(str(e.get("name")) for e in entries)))


def _refuse_what_is_not_a_form(entry: Optional[Dict[str, Any]], doc: Dict[str, Any]) -> None:
    if entry is None:
        return
    where = "discretization %s" % entry.get("name")
    if entry.get("subproblems"):
        raise UFLRefusal(
            "%s is split into sub-problems (%s): the coupling between split sub-problems is the driver's, not UFL; "
            "each sub-problem's form is not emitted yet" % (where, ", ".join(s.get("name", "?") for s in entry["subproblems"])))
    detail = entry.get("discretization")
    scheme = entry.get("scheme") or (detail.get("scheme") if isinstance(detail, dict) else None)
    if scheme in _REFUSED_SCHEMES:
        raise UFLRefusal("%s: scheme %s: %s" % (where, scheme, _REFUSED_SCHEMES[scheme]))
    modules = entry.get("proteus_modules") or {}
    named = [m for m in modules.values() if "mprans" in str(m)]
    if named:
        raise UFLRefusal("%s names the hand-written mprans kernel %s: a kernel is not generated from the spec, so "
                         "there is no form to emit" % (where, ", ".join(sorted(map(str, named)))))
    if entry.get("stabilization") is not None:
        _refuse_method(entry["stabilization"], where + " stabilization")
    if any(r.get("by") == "exact_cut_cells" for r in (entry.get("regularize") or {}).values()):
        raise UFLRefusal("%s regularizes by exact_cut_cells (useExact): exact cut-cell quadrature is the solver's, "
                         "UFL integrates a smooth function" % where)


def _refuse_method(block: Any, where: str) -> None:
    from ymf.stabilization import StabilizationError, resolve
    try:
        method = resolve(block, where)["method"]
    except StabilizationError as exc:
        raise UFLRefusal(str(exc)) from None
    if method in _REFUSED_METHODS:
        raise UFLRefusal("%s: method %s: %s" % (where, method, _REFUSED_METHODS[method]))


def _stabilization(doc: Dict[str, Any], entry: Optional[Dict[str, Any]], override: Any) -> Dict[str, Any]:
    """The resolved stabilization block of what is solved: ``{"method": "none"}`` for Galerkin."""
    from ymf.stabilization import of_weak_form, resolve
    where = "stabilization"
    block = override
    if block is None and entry is not None:
        block = entry.get("stabilization")
    if block is None and entry is not None:
        label = entry.get("from_weak_form")
        weak = {w.get("label"): w for w in doc["model"].get("weak_forms") or []}.get(label)
        if weak is not None:
            got = of_weak_form(weak)
            if got is not None:
                return _checked_method(got)
            prose = str(weak.get("stabilization_method", "none")).strip().lower()
            if prose not in _PROSE:
                raise UFLRefusal("weak form %s states stabilization_method %r, which is no method of a stabilization "
                                 "block (SUPG, ASGS, SUPG/PSPG, none); state the block" % (label, prose))
            block = _PROSE[prose]
    if block is None:
        return {"method": "none"}
    return _checked_method(resolve(block, where))


def _checked_method(resolved: Dict[str, Any]) -> Dict[str, Any]:
    method = resolved["method"]
    if method in _REFUSED_METHODS:
        raise UFLRefusal("method %s: %s" % (method, _REFUSED_METHODS[method]))
    if method == "residual_shock_capturing":
        raise UFLRefusal("residual_shock_capturing alone is a viscosity added to a method; state SUPG or ASGS with "
                         "shock_capturing")
    return resolved


def finite_elements(doc: Dict[str, Any], discretization: Optional[str] = None) -> List[Dict[str, Any]]:
    """``[{unknown, rank, family, order}]`` in the order of the unknowns: what the discretization's
    ``finite_element`` says each unknown lives in (``fields`` for all, or ``velocity`` for the vector unknown and
    ``pressure`` for a scalar one)."""
    from ymf.spaces import resolve
    entry = _discretization(doc, discretization)
    block = (entry or {}).get("finite_element") or {}
    if not block:
        raise UFLRefusal("the discretization states no finite_element: UFL needs the element of each unknown")
    out = []
    for u in doc["model"]["strong_form"]["unknowns"]:
        name, rank = (u, 0) if isinstance(u, str) else (u["name"], int(u.get("rank", 0)))
        if "fields" in block:
            slot = "fields"
        else:
            slot = "velocity" if rank == 1 else "pressure"
        if slot not in block:
            raise UFLRefusal("finite_element has no %s for the unknown %s" % (slot, name))
        space = resolve(block[slot], "finite_element.%s" % slot)
        out.append({"unknown": name, "rank": rank, "family": space["family"], "order": space["order"]})
    return out


class UFLForms:
    """What :func:`forms` returns: the forms, and the data a driver needs to solve them."""

    #: the space dimension, the cell, the ufl domain, the mixed element and its function space
    dim: int
    cell: Any
    mesh: Any
    element: Any
    V: Any
    #: the unknown (a Coefficient: the Newton iterate), its previous time level, the test function
    u: Any
    u_n: Any
    w: Any
    #: Constants: the new time level, the previous one, the step (backward Euler)
    t: Any
    t_n: Any
    dt: Any
    #: the residual F(u; w), its Jacobian J = derivative(F, u), the Galerkin part of F alone
    F: Any
    J: Any
    F_galerkin: Any
    #: ``{unknown: [component, ...]}``, and each component as a UFL expression of ``u``
    unknowns: Dict[str, List[str]]
    components: Dict[str, Any]
    #: Dirichlet data: ``{component, unknown, path, tags|where, value, code}``; ``path`` indexes ``V.sub``
    dirichlet: List[Dict[str, Any]]
    #: per component: UFL expressions of x (and t) and their numpy code
    initial: Dict[str, Dict[str, Any]]
    exact: Dict[str, Dict[str, Any]]
    #: ``[t0, t1]`` or None (steady); the step the discretization states, if it states one
    time: Optional[List[float]]
    dt_value: Optional[float]
    up_to_constant: List[str]
    #: the resolved stabilization (method, tau, lagged, shock_capturing) and the UFL tau expressions it made
    stabilization: Dict[str, Any]
    tau: Dict[str, Any]
    elements: List[Dict[str, Any]]


# --------------------------------------------------------------------------------------------------------------
# the forms
# --------------------------------------------------------------------------------------------------------------


def forms(doc: Dict[str, Any], discretization: Optional[str] = None, *, domain=None, space=None, u=None, u_n=None,
          w=None, ds=None, dx=None, t=None, t_n=None, dt=None, stabilization: Any = None) -> UFLForms:
    """The UFL residual and Jacobian of a composed spec's ADR system, in the named discretization's element.

    ``discretization`` names an entry of ``solution_paths.discretizations`` (the first if None). Without ``domain``
    (a ``ufl.Mesh``, dolfinx's ``mesh.ufl_domain()``) a simplex mesh of the spec's dimension is made, and the
    elements are basix's if basix is importable and a minimal pure-UFL Lagrange element otherwise; ``space`` (a
    ``ufl.FunctionSpace`` on the (mixed) element), ``u``, ``u_n`` and ``w`` take what a solver already has (dolfinx
    ``Function`` s); ``ds`` and ``dx`` are the measures (``ds`` with the facet tags as ``subdomain_data``); ``t``, ``t_n`` and ``dt``
    take the time level, the previous one and the step as the solver's own constants (dolfinx ``Constant`` s).
    ``stabilization`` overrides the spec's (a method word or a block).
    """
    from ymf.conditions import expand
    from ymf.symbolic.problem import _posed, adr_problem

    try:
        doc = expand(doc)
    except ValueError as exc:
        raise SymbolicError(str(exc)) from exc
    entry = _discretization(doc, discretization)
    _refuse_what_is_not_a_form(entry, doc)
    plain = adr_problem(doc)            # the time interval, the constants' nullspace, the checks of the conditions
    strong, box, region, ranks, coefficients, sp, residuals = _posed(doc)
    dim = sp.dim
    stab = _stabilization(doc, entry, stabilization)
    time_word = ((entry or {}).get("discretization") or {}).get("time_integration") \
        if isinstance((entry or {}).get("discretization"), dict) else None
    if plain["time"] is not None and time_word not in (None, "backward_euler"):
        raise UFLRefusal("time_integration %s: forms are emitted for backward Euler (an explicit Runge-Kutta or a "
                         "multistep method is the driver's)" % time_word)
    elements = finite_elements(doc, discretization) if (space is None) else []

    # ---- the UFL setting ------------------------------------------------------------------------------------
    if space is not None:
        domain = space.ufl_domain()
    if domain is None:
        cell = ufl.Cell(_CELLS[dim])
        domain = ufl.Mesh(_element(cell, "CG", 1, (dim,)))
    cell = domain.ufl_cell()
    if space is None:
        subs = [_element(cell, e["family"], e["order"], (dim,) if e["rank"] == 1 else ()) for e in elements]
        element = _mixed(subs)
        space = ufl.FunctionSpace(domain, element)
    else:
        element = space.ufl_element()
    u = u if u is not None else ufl.Coefficient(space)
    u_n = u_n if u_n is not None else ufl.Coefficient(space)
    w = w if w is not None else ufl.TestFunction(space)
    dx = dx if dx is not None else ufl.Measure("dx", domain=domain)
    ds = ds if ds is not None else ufl.Measure("ds", domain=domain)
    t = t if t is not None else ufl.Constant(domain)
    t_n = t_n if t_n is not None else ufl.Constant(domain)
    dt = dt if dt is not None else ufl.Constant(domain)
    x = ufl.SpatialCoordinate(domain)

    names = list(ranks)
    n_unknowns = len(names)

    def pieces(function):
        """component name -> UFL, and unknown name -> its (vector) field, for one function of the space."""
        parts = [function] if n_unknowns == 1 else list(ufl.split(function))
        comps, fields = {}, {}
        for name, part in zip(names, parts):
            fields[name] = part
            if ranks[name] == 0:
                comps[name] = part
            else:
                for i in range(dim):
                    comps["%s_%d" % (name, i)] = part[i]
        return comps, fields

    comps_u, fields_u = pieces(u)
    comps_old, _ = pieces(u_n)
    comps_w, _ = pieces(w)
    now = _Scope(x, t, comps_u)
    old = _Scope(x, t_n, comps_old)
    unknowns = {name: ([name] if ranks[name] == 0 else ["%s_%d" % (name, i) for i in range(dim)]) for name in names}

    # ---- the classification ---------------------------------------------------------------------------------
    time = plain["time"]
    transient = time is not None
    eqs = [classify(r, sp, where="equation for %s" % c) for c, r in zip(sp.components, residuals)]
    for c, eq in zip(sp.components, eqs):
        if eq.hamiltonian != 0 and stab["method"] in ("SUPG", "ASGS"):
            raise UFLRefusal("equation for %s: %s with a Hamiltonian term (%s): Proteus's adjoint of it is not "
                             "wired up either" % (c, stab["method"], eq.hamiltonian))
    syms = dict(zip(sp.components, sp.component_symbols))

    def flux(eq, scope):
        """f - a grad(phi): the list of UFL entries, j = 0..dim-1."""
        out = [to_ufl(eq.advection[j], scope) if eq.advection[j] != 0 else 0.0 for j in range(dim)]
        for phi_name, tensor in eq.diffusion.items():
            phi = eq.potential.get(phi_name, syms[phi_name])
            grad = ufl.grad(to_ufl(phi, scope))
            for j in range(dim):
                for k in range(dim):
                    if tensor[j, k] != 0:
                        out[j] = out[j] - to_ufl(tensor[j, k], scope) * grad[k]
        return out

    def dot(a, b):
        return sum(a[i] * b[i] for i in range(dim))

    # ---- Galerkin ---------------------------------------------------------------------------------------------
    n = ufl.FacetNormal(domain)
    F = 0
    for c, eq in zip(sp.components, eqs):
        wc = comps_w[c]
        if transient and eq.mass != 0:
            F += ((to_ufl(eq.mass, now) - to_ufl(eq.mass, old)) / dt) * wc * dx
        fl = flux(eq, now)
        if any(eq.advection[j] != 0 for j in range(dim)) or eq.diffusion:
            F += -dot(fl, ufl.grad(wc)) * dx
        src = eq.reaction + eq.hamiltonian
        if src != 0:
            F += to_ufl(src, now) * wc * dx
        if any(a != 0 for a in eq.advection):
            F += dot([to_ufl(a, now) if a != 0 else 0.0 for a in eq.advection], n) * wc * ds

    # ---- boundary data ----------------------------------------------------------------------------------------
    dirichlet, bnd = _conditions(doc, strong, sp, ranks, names, dim, now, comps_w, unknowns, ds, n, F)
    F = bnd
    initial = {}
    for ic in strong.get("initial_conditions") or []:
        value = parse_expression(ic["formula"], sp) if ic.get("formula") is not None else _number(ic.get("value"))
        initial.update(_given(value, ic["field"], ranks, dim, sp, now))
    exact = {}
    from ymf.symbolic.notation import NotationError, Parser
    for item in (doc.get("solution_paths") or {}).get("analytical") or []:
        try:
            values = Parser(sp).assignments(item["solution"]["formula"], ranks)
        except NotationError as exc:
            raise SymbolicError("analytical solution %s: %s" % (item["name"], exc)) from exc
        for name, value in values.items():
            exact.update(_given(value, name, ranks, dim, sp, now))
        break

    # ---- residual stabilization ---------------------------------------------------------------------------------
    F_galerkin = F
    tau: Dict[str, Any] = {}
    if stab["method"] in ("SUPG", "ASGS"):
        add, tau = _stabilize(stab, sp, eqs, ranks, names, dim, domain, now, old, comps_u, comps_w, flux, transient,
                              dt, dx)
        F = F + add

    result = UFLForms()
    result.dim, result.cell, result.mesh, result.element, result.V = dim, cell, domain, element, space
    result.u, result.u_n, result.w, result.t, result.t_n, result.dt = u, u_n, w, t, t_n, dt
    result.F, result.F_galerkin = F, F_galerkin
    result.J = ufl.derivative(F, u)
    result.unknowns, result.components = unknowns, comps_u
    result.dirichlet, result.initial, result.exact = dirichlet, initial, exact
    result.time = list(time) if time else None
    step = (entry or {}).get("discretization") or {}
    result.dt_value = float(step["dt"]) if isinstance(step, dict) and step.get("dt") is not None else None
    result.up_to_constant = list(plain.get("up_to_constant") or [])
    result.stabilization, result.tau, result.elements = stab, tau, elements
    return result


def _number(value):
    from ymf.symbolic.problem import _number as number
    return number(value)


def _given(value, name, ranks, dim, space, scope) -> Dict[str, Dict[str, Any]]:
    """Per-component ``{component: {"ufl", "code"}}`` of a value in x and t (an initial value, an exact solution)."""
    entries = list(value) if isinstance(value, sympy.MatrixBase) else [value]
    named = set().union(*[sympy.sympify(e).free_symbols for e in entries])
    if {s.name for s in named} & set(space.components):
        raise SymbolicError("%s depends on the unknowns; give it in x, y, z and t" % name)
    here = _Scope(scope.x, scope.t, {})
    if ranks.get(name, 0) == 0:
        return {name: {"ufl": to_ufl(entries[0], here), "code": to_code(entries[0])}}
    return {"%s_%d" % (name, i): {"ufl": to_ufl(entries[i], here), "code": to_code(entries[i])} for i in range(dim)}


def _conditions(doc, strong, sp, ranks, names, dim, now, comps_w, unknowns, ds, n, F):
    """Dirichlet data, and ``F`` plus the boundary integrals of the Neumann and Robin conditions."""
    from ymf.conditions import AXES, parts as claimed_parts
    from ymf.normalize import boundary_conditions
    from ymf.symbolic.problem import _selector, _where
    regions = {r["name"]: r for r in strong.get("boundary_regions", [])}
    domain = strong["domain"]
    try:
        conditions = boundary_conditions(strong)
    except ValueError as exc:
        raise SymbolicError(str(exc)) from exc
    claimed = claimed_parts(conditions)       # noqa: F841 (kept for the check the restriction below makes)
    dirichlet: List[Dict[str, Any]] = []
    scalar = _Scope(now.x, now.t, {})
    for bc in conditions:
        if bc["type"] not in ("dirichlet", "neumann", "robin"):
            raise UFLRefusal("boundary condition on %s: %s has no form here (only dirichlet, neumann and robin; "
                             "periodic pairing is the mesh's)" % (bc["region"], bc["type"]))
        restricted = [k for k in ("component", "only", "trace", "part")
                      if bc.get(k) is not None and not (k == "component" and bc[k] in AXES)]
        if restricted:
            raise UFLRefusal("boundary condition on %s: a %s restriction of a %s condition is not emitted"
                             % (bc["region"], restricted[0], bc["type"]))
        if bc.get("imposed") == "weak":
            raise UFLRefusal("boundary condition on %s: a weakly imposed (Nitsche) Dirichlet condition is not emitted "
                             "yet" % bc["region"])
        name = bc["variable"]
        if name not in ranks:
            raise SymbolicError("boundary condition on %s: %s is not an unknown" % (bc["region"], name))
        if bc["region"] not in regions:
            raise SymbolicError("boundary condition: no boundary region named %r" % bc["region"])
        region = regions[bc["region"]]
        selector = _selector(region, domain, sp)
        axis = AXES.get(bc.get("component"))
        if bc.get("series") is not None:
            raise UFLRefusal("boundary condition on %s: a tabulated series is data a driver interpolates, not a "
                             "UFL expression" % bc["region"])
        if bc["type"] == "robin":
            if ranks[name] != 0:
                raise SymbolicError("robin condition on %s: %s is a vector; give one per component" % (bc["region"], name))
            alpha = parse_expression(str(bc["alpha"]), sp)
            beta = parse_expression(str(bc["beta"]), sp)
            if sympy.sympify(beta) == 0:
                raise SymbolicError("robin condition on %s: beta = 0 is a dirichlet condition" % bc["region"])
            g = parse_expression(bc["formula"], sp) if bc.get("formula") is not None else _number(bc["value"])
            q_n = (to_ufl(g, scalar) - to_ufl(alpha, scalar) * now.components[name]) / to_ufl(beta, scalar)
            F += q_n * comps_w[name] * _measure(ds, selector, bc["region"])
            continue
        if bc.get("formula") is not None:
            value = parse_expression(bc["formula"], sp)
        elif bc.get("value") is not None:
            value = _number(bc["value"])
            if ranks[name] == 1 and axis is None:
                value = sympy.Matrix([value] * dim)
        else:
            raise SymbolicError("boundary condition on %s: give value or formula" % bc["region"])
        if axis is not None:
            if ranks[name] == 0 or axis >= dim:
                raise SymbolicError("boundary condition on %s: no %s component of %s" % (bc["region"], bc["component"], name))
            by_component = {"%s_%d" % (name, axis): value}
        elif ranks[name] == 0:
            by_component = {name: value}
        else:
            if not isinstance(value, sympy.MatrixBase) or value.shape != (dim, 1):
                raise SymbolicError("boundary condition on %s: %s is a %d-vector; give it as (a, b%s)"
                                    % (bc["region"], name, dim, ", c" if dim == 3 else ""))
            by_component = {"%s_%d" % (name, i): value[i] for i in range(dim)}
        for component, v in by_component.items():
            if bc["type"] == "neumann":
                F += to_ufl(v, scalar) * comps_w[component] * _measure(ds, selector, bc["region"])
            else:
                dirichlet.append(dict(
                    component=component, unknown=name, path=_path(names, name, ranks, component, dim),
                    region=bc["region"], tags=selector.get("flags"), where=selector.get("where"),
                    value=to_ufl(v, scalar), code=to_code(v)))
    return dirichlet, F


def _path(names, name, ranks, component, dim):
    """The ``V.sub`` indices of a component: the unknown's (if there are several), then the vector index."""
    path = []
    if len(names) > 1:
        path.append(names.index(name))
    if ranks[name] == 1:
        path.append(int(component.rpartition("_")[2]))
    return path


def _measure(ds, selector, region):
    if "flags" in selector:
        tags = selector["flags"]
        out = ds(tags[0])
        for tag in tags[1:]:
            out = out + ds(tag)
        return out
    if selector.get("where") is None:
        return ds
    raise UFLRefusal("boundary region %s is chosen by a predicate: UFL integrates over tagged facets, so give the "
                     "region tags" % region)


# --------------------------------------------------------------------------------------------------------------
# residual stabilization
# --------------------------------------------------------------------------------------------------------------


def _stabilize(stab, sp, eqs, ranks, names, dim, domain, now, old, comps_u, comps_w, flux, transient, dt, dx):
    scalar_comps = [c for n_, r in ranks.items() if r == 0 for c in [n_]]
    vector = [n_ for n_, r in ranks.items() if r == 1]
    tau_form = stab.get("tau", METRIC)
    lagged = bool(stab.get("lagged", False))
    sc = stab.get("shock_capturing")
    K = ufl.JacobianInverse(domain)
    G = K.T * K
    GdG = ufl.inner(G, G)
    h = ufl.CellDiameter(domain)
    syms = dict(zip(sp.components, sp.component_symbols))
    tscope = old if lagged else now

    def strong(eq, scope):
        fl = flux(eq, scope)
        div = sum(ufl.grad(fl[j])[j] for j in range(dim))
        out = div
        if transient and eq.mass != 0:
            out = out + (to_ufl(eq.mass, now) - to_ufl(eq.mass, old)) / dt
        src = eq.reaction + eq.hamiltonian
        if src != 0:
            out = out + to_ufl(src, scope)
        return out

    def velocity(eq, scope, c):
        """v = f' - a' grad(phi): the advective velocity of the equation for component ``c``."""
        v = [to_ufl(sympy.diff(eq.advection[j], syms[c]), scope) for j in range(dim)]
        for phi_name, tensor in eq.diffusion.items():
            phi = eq.potential.get(phi_name, syms[phi_name])
            grad = ufl.grad(to_ufl(phi, scope))
            for j in range(dim):
                for k in range(dim):
                    da = sympy.diff(tensor[j, k], syms[c])
                    if da != 0:
                        v[j] = v[j] - to_ufl(da, scope) * grad[k]
        return v

    tau_out: Dict[str, Any] = {}
    if stab["method"] == "SUPG" or (stab["method"] == "ASGS" and not vector):
        if vector or len(scalar_comps) != 1:
            raise UFLRefusal("SUPG is wired for one scalar equation, not %d unknowns (%s); a velocity-pressure "
                             "system takes ASGS (SUPG/PSPG)" % (len(sp.components), ", ".join(sp.components)))
        c = scalar_comps[0]
        eq = eqs[0]
        if not eq.diffusion:
            raise UFLRefusal("SUPG needs the equation's diffusion term (its tau reads the diffusion tensor); a "
                             "purely hyperbolic equation is not wired up")
        wc = comps_w[c]
        v_adj = velocity(eq, now, c)
        v_tau = velocity(eq, tscope, c)
        a_diag = [to_ufl(next(iter(eq.diffusion.values()))[j, j], tscope) for j in range(dim)]
        dphi = 1.0
        for phi_name in eq.diffusion:
            if phi_name in eq.potential:
                dphi = to_ufl(sympy.diff(eq.potential[phi_name], syms[c]), tscope)
        nu = a_diag[0]
        for d in a_diag[1:]:
            nu = ufl.max_value(nu, d)
        nu = nu * dphi
        r0 = to_ufl(sympy.diff(eq.reaction, syms[c]), tscope) if eq.reaction != 0 else 0.0
        a0 = (to_ufl(sympy.diff(eq.mass, syms[c]), tscope) / dt) if (transient and eq.mass != 0) else 0.0
        if tau_form == METRIC:
            vGv = sum(v_tau[i] * G[i, j] * v_tau[j] for i in range(dim) for j in range(dim))
            tau = 1.0 / ufl.sqrt(vGv + CONSTANTS["CI"] * nu ** 2 * GdG + 4.0 * r0 ** 2 + 4.0 * a0 ** 2 + 1e-8)
        else:
            nrm = ufl.sqrt(sum(vi ** 2 for vi in v_tau))
            tau = 1.0 / (2.0 * nrm / h + 4.0 * nu / h ** 2 + abs(r0) + abs(a0) + 1e-8)
        R = strong(eq, now)
        tensor = next(iter(eq.diffusion.values()))
        grad_w = ufl.grad(wc)
        hess_w = ufl.grad(grad_w)
        div_aw = sum(to_ufl(tensor[j, k], now) * hess_w[j, k] for j in range(dim) for k in range(dim)
                     if tensor[j, k] != 0)
        adjoint = sum(v_adj[i] * grad_w[i] for i in range(dim)) + div_aw - r0_now(eq, syms, c, now) * wc
        add = tau * R * adjoint * dx
        tau_out["tau"] = tau
        if sc:
            nu_sc = _shock_capturing(sc, tau_form, eq, c, now, old, G, GdG, h, strong, dim)
            add += nu_sc * ufl.inner(ufl.grad(comps_u[c]), grad_w) * dx
            tau_out["nu_sc"] = nu_sc
        return add, tau_out

    # velocity-pressure: ASGS = SUPG/PSPG
    if sc:
        raise UFLRefusal("shock_capturing is wired for one scalar equation; it is not emitted for a "
                         "velocity-pressure system")
    if len(vector) != 1 or len([1 for r in ranks.values() if r == 0]) != 1 or len(ranks) != 2:
        raise UFLRefusal("ASGS (SUPG/PSPG) is wired for velocity-pressure systems (one vector and one scalar "
                         "unknown), not %s" % list(ranks))
    vcomps = ["%s_%d" % (vector[0], i) for i in range(dim)]
    pcomp = scalar_comps[0]
    idx = {c: i for i, c in enumerate(sp.components)}
    mom = [eqs[idx[c]] for c in vcomps]
    missing = [c for c, eq in zip(vcomps, mom) if eq.mass == 0]
    if missing:
        raise UFLRefusal("ASGS takes the density from the time derivative rho dv/dt, which the equations for %s lack; "
                         "include it (a steady solve drops it)" % ", ".join(missing))
    rho = to_ufl(sympy.diff(mom[0].mass, syms[vcomps[0]]), tscope)
    a0 = rho / dt if transient else 0.0
    diag = [to_ufl(next(iter(mom[0].diffusion.values()))[j, j], tscope) for j in range(dim)] if mom[0].diffusion \
        else [0.0] * dim
    nu = diag[0]
    for d in diag[1:]:
        nu = ufl.min_value(nu, d)
    v_tau = [comps_u_scope(tscope, c) for c in vcomps]
    if tau_form == METRIC:
        a_star = [rho * vi for vi in v_tau]
        vGv = sum(a_star[i] * G[i, j] * a_star[j] for i in range(dim) for j in range(dim))
        tr_g = sum(G[i, i] for i in range(dim))
        tau_v = 1.0 / ufl.sqrt(CONSTANTS["Ct"] * a0 ** 2 + vGv + 1e-12 + CONSTANTS["Cd"] * nu ** 2 * GdG)
        tau_p = 1.0 / (CONSTANTS["epsilon"] * tr_g * tau_v)
    else:
        nrm = ufl.sqrt(sum(vi ** 2 for vi in v_tau))
        absdt = abs(a0)
        tau_v = 1.0 / (4.0 * nu / h ** 2 + 2.0 * rho * nrm / h + absdt)
        tau_p = 4.0 * nu + 2.0 * rho * nrm * h + absdt * h ** 2
    v_now = [comps_u[c] for c in vcomps]
    q = comps_w[pcomp]
    add = 0
    for i, (c, eq) in enumerate(zip(vcomps, mom)):
        wi = comps_w[c]
        grad_w = ufl.grad(wi)
        lap = sum(ufl.grad(grad_w)[j, j] for j in range(dim))
        adjoint = rho_now(mom[0], syms, vcomps[0], now) * sum(v_now[j] * grad_w[j] for j in range(dim)) \
            + nu * lap + ufl.grad(q)[i]
        add += tau_v * strong(eq, now) * adjoint * dx
    add += tau_p * strong(eqs[idx[pcomp]], now) * sum(ufl.grad(comps_w[c])[i] for i, c in enumerate(vcomps)) * dx
    return add, {"tau_v": tau_v, "tau_p": tau_p}


def comps_u_scope(scope, c):
    return scope.components[c]


def rho_now(eq, syms, c, scope):
    return to_ufl(sympy.diff(eq.mass, syms[c]), scope)


def r0_now(eq, syms, c, scope):
    return to_ufl(sympy.diff(eq.reaction, syms[c]), scope) if eq.reaction != 0 else 0.0


def _shock_capturing(sc, tau_form, eq, c, now, old, G, GdG, h, strong, dim):
    """The residual-based shock-capturing viscosity of a scalar equation (see the module docstring)."""
    scope = old if sc.get("lagged", False) else now
    R = strong(eq, scope)
    u = scope.components[c]
    gu = ufl.grad(u)
    factor = float(sc["factor"])
    beta = float(sc.get("beta", 1.0))
    ref = float(sc.get("reference", 1.0))
    gGg = sum(gu[i] * G[i, j] * gu[j] for i in range(dim) for j in range(dim))
    if tau_form != METRIC:
        return factor * h * abs(R) / (2.0 * ufl.sqrt(ufl.inner(gu, gu) + 1e-12))
    return (factor * abs(R) * (1.0 / ufl.sqrt(gGg + 1e-12)) ** (2.0 - beta)
            * (1.0 / (ref * ufl.sqrt(GdG + 1e-12))) ** (beta - 1.0))
