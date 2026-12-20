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

**H(curl)**: an ``N1curl`` order 0 discretization is the one equation ``curl(curl(u)) + u = f`` with a tangential Dirichlet
condition (strong or weak; ``_hcurl_forms``, docs/ufl.md).

**Residual stabilization** is read from the spec's ``stabilization`` (the discretization's block, else the block of
its weak form, else the word of the weak form's ``stabilization_method``; or the ``stabilization=`` argument): ``SUPG``
for a scalar equation, ``ASGS`` (SUPG/PSPG) for a velocity-pressure system. Taus are the ones Proteus records
(``proteus.ADRProblem.stabilization_record``, ``proteus.DispatchWeak``; ``G = K^T K`` with ``K = JacobianInverse`` (``metric: equilateral``: ``K`` replaced by ``R K``, ``R`` the edge matrix of the unit-edge equilateral simplex),
``h = CellDiameter``, ``v`` the advective velocity ``f' - a' grad phi``):

* scalar, ``tau: metric``: ``1/sqrt(v.G v + CI nu^2 G:G + 4 r'^2 + 4 m_t'^2 + 1e-8)``, ``CI = 36^2``, ``nu`` the
  largest diagonal entry of ``a`` times ``phi'``; added: ``tau R (v.grad w + div(a grad w) - r' w)``,
  ``R = m_t + div(f - a grad phi) + r`` the strong residual (``tau: element_size``: ``1/(2|v|/h + 4 nu/h^2 + |r'| +
  |m_t'| + 1e-8)``, Proteus's ``calculateSubgridError_ADR_tau`` with stabilization flag 1);
* velocity-pressure, ``tau: metric``: ``tau_v = 1/sqrt(Ct A0^2 + a.G a + 1e-12 + Cd nu^2 G:G)`` with ``a = rho v``,
  ``A0 = rho/dt`` (0 steady), ``Ct = 4``, ``Cd = 36``, ``nu`` the smallest diagonal entry of the momentum diffusion
  tensor, ``tau_p = 1/(eps tr(G) tau_v)``; added: ``tau_v R_m . (rho (v.grad) w + nu lap w + grad q) +
  tau_p R_c div w``, and for ``advecting_velocity: current`` (the default; ``lagged`` and ``lagged_divergence_free`` put ``u_n``
  in the convective test function and drop it) the transposed term of the conservative flux's adjoint, ``tau_v rho v_i R_j d_j w_i`` (``tau: element_size``: ``tau_v = 1/(4 nu/h^2 + 2 rho |v|/h + |A0|)``, ``tau_p = 4 nu + 2 rho |v|
  h + |A0| h^2``, ``calculateSubgridErrorNavierStokes2D_GLS_tau``);
* ``lagged: true`` takes the advective velocity of tau from ``u_n`` (a steady problem's ``u_n`` is the previous
  iterate); the residual and the adjoint terms keep ``u``;
* ``shock_capturing`` (scalar): ``nu_sc grad u . grad w`` with ``nu_sc = factor |R| (1/sqrt(gGg + 1e-12))^(2-beta)
  (1/(ref sqrt(G:G + 1e-12)))^(beta-1)`` (metric; ``element_size``: ``factor h |R| / (2 |grad u|)``), from ``u_n``
  where its block says ``lagged``.

``pro weak`` writes the same formulas as text (``tau_formulas``); ``tests/test_ufl.py`` checks the ones here against
that record's constants. ``J`` differentiates ``tau`` too (the exact Newton Jacobian); Proteus's drops ``dtau``.

**A split discretization** is emitted one sub-problem at a time: ``forms(doc, discretization, subproblem="tracer",
known={"v": v_h})`` reads the sub-problem's plain data (:func:`ymf.symbolic.split_problem`: the same ADR slots as code
strings, its boundary conditions and stabilization) and writes its residual ``F`` and ``J`` exactly as above, with every
field it reads from another sub-problem (its ``lags``) a *known field*: a UFL expression the driver passes (a dolfinx
``Function`` of the flow's velocity) or, if none is passed, a ``Coefficient`` on a Lagrange P1 space. The coupling is the
driver's and is refused by name: the whole discretization (the sequence, the lags, what is written back), and a
condition whose value is another sub-problem's boundary trace. ``UFLForms.reads`` and ``writes_back`` carry the plain
data the driver needs.

**A weakly imposed Dirichlet condition** (``imposed: weak``, ``form`` symmetric / nonsymmetric / incomplete, ``penalty``)
is emitted as Nitsche terms in ``F``, with the penalty Proteus's exterior flux uses for the same spec (``pro weak``
records it): ``pen = C / h_f * max_a`` (``max_a`` only for a diffusion-only problem, as Proteus's ``Diffusion_*IPG_exterior``
does; the advective exterior fluxes use ``C / h_f``; ``C`` the stated penalty; unstated, the exterior flux's own: 2 for a pure
diffusion, 100 / 10 / 2 for SIPG / NIPG / IIPG with advection; ``h_f`` the facet length in 2D, its longest edge in 3D;
``p**2`` times that for a continuous degree ``p > 2``). The condition's entries are in ``UFLForms.weak``, the Dirichlet
data stays in ``UFLForms.dirichlet`` only when it is strong. ``_nitsche`` has the terms and the upwind exterior flux of an
advective equation whose component is set.

Refused, by name: ``entropy_viscosity``, FCT (``graph_viscosity_convex_limiting``) and the graph viscosities
(algebraic, not forms), ``exact_cut_cells`` of a whole discretization (a field the solver supplies per point: a split
sub-problem reads it as a known field), a split discretization as a whole, a ``proteus_modules`` entry naming a
hand-written ``mprans`` kernel, a weakly imposed Dirichlet condition on a discontinuous space or with ``only``, and the
Dirichlet data of a trace of another sub-problem.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import re

import sympy
from sympy.core.function import AppliedUndef

try:
    import ufl
    from ufl.finiteelement import AbstractFiniteElement
    from ufl.pullback import MixedPullback, covariant_piola, identity_pullback
    from ufl.sobolevspace import H1, HCurl, L2
except ImportError as exc:                                   # pragma: no cover - the extra is optional
    raise ImportError("ymf.symbolic.ufl needs fenics-ufl: pip install 'ymf[ufl]'") from exc

from ymf.symbolic.adr import classify, to_code
from ymf.symbolic.language import D, Dt, Space, SymbolicError, parse_expression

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


class _N1curl(AbstractFiniteElement):
    """The lowest-order Nedelec (first kind) element, as much of one as UFL needs to build and differentiate forms
    (basix's replaces it where it is installed)."""

    def __init__(self, cell):
        self._cell = cell

    def __repr__(self):
        return "N1curl(%s, 1)" % _cellname(self._cell)

    __str__ = __repr__

    def __hash__(self):
        return hash(repr(self))

    def __eq__(self, other):
        return isinstance(other, _N1curl) and repr(self) == repr(other)

    sobolev_space = property(lambda self: HCurl)
    pullback = property(lambda self: covariant_piola)
    embedded_superdegree = property(lambda self: 1)
    embedded_subdegree = property(lambda self: 0)
    cell = property(lambda self: self._cell)
    reference_value_shape = property(lambda self: (self._cell.topological_dimension,))
    sub_elements = property(lambda self: [])


def _element(cell, family: str, order: int, shape: Tuple[int, ...]):
    if family == "N1curl":
        if order != 0:
            raise UFLRefusal("N1curl of order %d: only the lowest order (0) is wired (no RT, BDM, higher orders)" % order)
        try:
            import basix.ufl
        except ImportError:
            return _N1curl(cell)
        return basix.ufl.element("N1curl", _cellname(cell), 1)
    if family not in ("CG", "DG"):
        raise UFLRefusal("finite element family %s: UFL elements are built here for CG, DG and N1curl (order 0) only"
                         % family)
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


def series_expression(series, where: str):
    """A tabulated series ``[[t, value], ...]`` as the sympy expression of ``t`` it is: linear between samples, the end
    value held outside the range (ymf.symbolic.problem._series states the same reading), so that UFL gets a piecewise
    linear function of time like any other formula in ``t``."""
    t = sympy.Symbol("t", real=True)
    pairs = [(sympy.Float(a), sympy.Float(b)) for a, b in series]
    if len(pairs) < 2 or any(q[0] <= p[0] for p, q in zip(pairs, pairs[1:])):
        raise SymbolicError("%s: a series is at least two samples with increasing times" % where)
    pieces = [(pairs[0][1], t <= pairs[0][0])]
    for (t0, v0), (t1, v1) in zip(pairs, pairs[1:]):
        pieces.append((v0 + (v1 - v0) * (t - t0) / (t1 - t0), t <= t1))
    pieces.append((pairs[-1][1], sympy.true))
    return sympy.Piecewise(*pieces)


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


def _refuse_what_is_not_a_form(entry: Optional[Dict[str, Any]], doc: Dict[str, Any],
                               subproblem: Optional[str] = None) -> None:
    if entry is None:
        return
    where = "discretization %s" % entry.get("name")
    if entry.get("subproblems") and subproblem is None:
        subs = entry["subproblems"]
        reads = ["%s reads %s" % (s.get("name", "?"), ", ".join(
            "%s%s" % (k, (" via %s" % v["via"]) if isinstance(v, dict) and v.get("via") else "")
            for k, v in (s.get("lags") or {}).items())) for s in subs if s.get("lags")]
        raise UFLRefusal(
            "%s is split into sub-problems (%s): the sequence, the lags between them (%s) and what they write back are "
            "the coupling, which is the driver's, not UFL; name one sub-problem (subproblem=...) for its form, with "
            "the fields it reads as Coefficients" % (
                where, ", ".join(s.get("name", "?") for s in subs), "; ".join(reads) or "none"))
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
    if subproblem is None and any(
            r.get("by") == "exact_cut_cells" for r in (entry.get("regularize") or {}).values()):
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
    if resolved.get("background_diffusion"):
        raise UFLRefusal("background_diffusion is a viscosity the solver adds away from a field's zero set (proteus's RDLS); "
                         "it is not emitted as a UFL form")
    if method == "residual_shock_capturing":
        raise UFLRefusal("residual_shock_capturing alone is a viscosity added to a method; state SUPG or ASGS with "
                         "shock_capturing")
    return resolved


def _unknowns_of_block(unknowns, block, where):
    """``[{unknown, rank, family, order}]`` in the order of ``unknowns`` (``[(name, rank)]``) for a ``finite_element``
    block (``fields`` for all, or ``velocity`` for a vector unknown and ``pressure`` for a scalar one)."""
    from ymf.spaces import resolve
    if not block:
        raise UFLRefusal("%s states no finite_element: UFL needs the element of each unknown" % where)
    out = []
    for name, rank in unknowns:
        slot = "fields" if "fields" in block else ("velocity" if rank == 1 else "pressure")
        if slot not in block:
            raise UFLRefusal("finite_element has no %s for the unknown %s" % (slot, name))
        space = resolve(block[slot], "finite_element.%s" % slot)
        out.append({"unknown": name, "rank": rank, "family": space["family"], "order": space["order"]})
    return out


def finite_elements(doc: Dict[str, Any], discretization: Optional[str] = None,
                    subproblem: Optional[str] = None) -> List[Dict[str, Any]]:
    """``[{unknown, rank, family, order}]`` in the order of the unknowns: what the discretization's (or the named
    sub-problem's) ``finite_element`` says each unknown lives in (``fields`` for all, or ``velocity`` for the vector
    unknown and ``pressure`` for a scalar one)."""
    entry = _discretization(doc, discretization)
    if subproblem is not None:
        sub = _subproblem(doc, entry, subproblem)
        unknowns = [(n, 0 if comps == [n] else 1) for n, comps in sub["unknowns"].items()]
        return _unknowns_of_block(unknowns, sub.get("finite_element"), "sub-problem %s" % subproblem)
    unknowns = []
    for u in doc["model"]["strong_form"]["unknowns"]:
        unknowns.append((u, 0) if isinstance(u, str) else (u["name"], int(u.get("rank", 0))))
    return _unknowns_of_block(unknowns, (entry or {}).get("finite_element"), "the discretization")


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
    #: weakly imposed (Nitsche) Dirichlet conditions, already in ``F``: ``{component, unknown, region, tags|where, form,
    #: sigma, penalty (the constant in penalty/h as stated or Proteus's own), penalty_factor (the degree's), scaled_by_diffusion (the penalty
    #: carries ``max_a``: a problem without advection), path, value, code}``
    weak: List[Dict[str, Any]]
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
    #: a sub-problem's form: its name; ``known`` is each field it reads (the other sub-problems') as UFL (what was
    #: passed, or a Coefficient on a Lagrange P1 space made here); ``reads`` is its plain-data record of them (``at``,
    #: ``via``, ``components``) and ``writes_back`` what it hands on: the driver's coupling, not UFL's
    subproblem: Optional[str] = None
    known: Dict[str, Any]
    reads: Dict[str, Any]
    writes_back: Optional[Any] = None


# --------------------------------------------------------------------------------------------------------------
# the problem a form is made of: from the composed spec, or from one sub-problem's plain data
# --------------------------------------------------------------------------------------------------------------


class _Problem:
    """What :func:`forms` needs of a problem, however it was read: its unknowns, the classified equations (sympy), the
    conditions as data, the times and the element blocks."""

    subproblem: Optional[str] = None
    #: {known component name: (field, index or None)}, {field: rank}, the plain-data ``reads`` and ``writes_back``
    known_components: Dict[str, Tuple[str, Optional[int]]]
    known_fields: Dict[str, int]
    reads: Dict[str, Any]
    writes_back: Optional[Any] = None
    #: symbols a discretization binds to the element size (``h``)
    element_size: Tuple[str, ...] = ()
    initial_values: List[Tuple[str, Any]]
    initial_codes: Dict[str, str]
    exact_values: Dict[str, Any]
    dt_value: Optional[float] = None
    up_to_constant: List[str]

    def __init__(self):
        self.known_components, self.known_fields, self.reads = {}, {}, {}
        self.initial_values, self.initial_codes, self.exact_values, self.up_to_constant = [], {}, {}, []


class _NumpyAsSympy:
    """``numpy.<function>`` of the code the plain data holds (``ymf.symbolic.adr.to_code``), read back as sympy."""

    pi, e, nan, inf = sympy.pi, sympy.E, sympy.nan, sympy.oo
    sin, cos, tan, exp, log, sqrt = (staticmethod(f) for f in (sympy.sin, sympy.cos, sympy.tan, sympy.exp, sympy.log,
                                                                sympy.sqrt))
    arcsin, arccos, arctan, sinh, cosh, tanh = (staticmethod(f) for f in (sympy.asin, sympy.acos, sympy.atan,
                                                                          sympy.sinh, sympy.cosh, sympy.tanh))
    absolute = abs = staticmethod(sympy.Abs)
    sign = staticmethod(sympy.sign)
    arctan2 = staticmethod(sympy.atan2)
    hypot = staticmethod(lambda a, b: sympy.sqrt(a ** 2 + b ** 2))
    erf = staticmethod(sympy.erf)
    maximum = staticmethod(lambda a, b: sympy.Max(a, b))
    minimum = staticmethod(lambda a, b: sympy.Min(a, b))
    less = staticmethod(lambda a, b: sympy.Lt(a, b))
    less_equal = staticmethod(lambda a, b: sympy.Le(a, b))
    greater = staticmethod(lambda a, b: sympy.Gt(a, b))
    greater_equal = staticmethod(lambda a, b: sympy.Ge(a, b))
    equal = staticmethod(lambda a, b: sympy.Eq(a, b))
    not_equal = staticmethod(lambda a, b: sympy.Ne(a, b))
    logical_and = staticmethod(lambda *a: sympy.And(*a))
    logical_or = staticmethod(lambda *a: sympy.Or(*a))
    logical_not = staticmethod(lambda a: sympy.Not(a))

    @staticmethod
    def select(conditions, values, default=0):
        pieces = [(v, c) for c, v in zip(conditions, values)]
        if not pieces or pieces[-1][1] is not True:
            pieces.append((default, True))
        return sympy.Piecewise(*pieces)

    @staticmethod
    def where(condition, a, b):
        return sympy.Piecewise((a, condition), (b, True))


class _Names(dict):
    """The names of a code string: a symbol of its own for every one not given."""

    def __missing__(self, name):
        symbol = sympy.Symbol(name, real=True)
        self[name] = symbol
        return symbol


def _read_code(text, where: str):
    """A plain-data code string (numpy over ``x y z t``, the component names and ``grad_<field>_<axis>``) as sympy."""
    names = _Names(numpy=_NumpyAsSympy, abs=sympy.Abs, min=sympy.Min, max=sympy.Max)
    try:
        return sympy.sympify(eval(str(text), {"__builtins__": {}}, names))             # noqa: S307 (ymf's own code)
    except (AttributeError, TypeError, SyntaxError, NameError) as exc:
        raise UFLRefusal("%s: the code %r has no UFL spelling here (%s)" % (where, text, exc)) from exc


def _subproblem(doc: Dict[str, Any], entry: Optional[Dict[str, Any]], name: str) -> Dict[str, Any]:
    from ymf.symbolic.split import split_problem
    if entry is None or not entry.get("subproblems"):
        raise UFLRefusal("subproblem=%r: the discretization is not split into sub-problems" % name)
    data = split_problem(doc, entry["name"])
    for sub in data["subproblems"]:
        if sub["name"] == name:
            for word in ("interface_dirichlet", "elliptic_redistancing"):
                if sub.get(word):
                    raise UFLRefusal("sub-problem %s states %s (proteus's RDLS %s): its form is the solver's kernel, not "
                                     "the eikonal row UFL would emit" % (name, word, {
                                         "interface_dirichlet": "freezeLevelSet = 0",
                                         "elliptic_redistancing": "ELLIPTIC_REDISTANCING"}[word]))
            sub["_data"] = data
            return sub
    raise UFLRefusal("no sub-problem named %r (have %s)" % (name, ", ".join(s["name"] for s in data["subproblems"])))


def _equation_from_data(entry: Dict[str, Any], dim: int, where: str):
    """A classified equation (``ymf.symbolic.adr.Equation``) from one equation of a plain-data ``adr``."""
    from ymf.symbolic.adr import Equation
    eq = Equation(dim)
    if "mass" in entry:
        eq.mass = _read_code(entry["mass"]["m"], where + " mass")
    if "advection" in entry:
        eq.advection = [_read_code(f, where + " advection") for f in entry["advection"]["f"]]
    for phi, d in (entry.get("diffusion") or {}).items():
        tensor = sympy.zeros(dim, dim)
        for row in range(dim):
            for slot in range(d["rowptr"][row], d["rowptr"][row + 1]):
                tensor[row, d["colind"][slot]] = _read_code(d["a"][slot], where + " diffusion")
        eq.diffusion[phi] = tensor
        if "potential" in d:
            eq.potential[phi] = _read_code(d["potential"]["phi"], where + " potential")
    if "reaction" in entry:
        eq.reaction = _read_code(entry["reaction"]["r"], where + " reaction")
    if "hamiltonian" in entry:
        eq.hamiltonian = _read_code(entry["hamiltonian"]["H"], where + " Hamiltonian")
    return eq


def _whole_problem(doc, entry, stabilization) -> _Problem:
    from ymf.symbolic.problem import _posed, adr_problem
    P = _Problem()
    plain = adr_problem(doc)            # the time interval, the constants' nullspace, the checks of the conditions
    strong, box, region, ranks, coefficients, sp, residuals = _posed(doc)
    P.dim, P.ranks, P.space, P.strong = sp.dim, ranks, sp, strong
    P.components = list(sp.components)
    P.symbols = dict(zip(sp.components, sp.component_symbols))
    P.stab = _stabilization(doc, entry, stabilization)
    P.time = plain["time"]
    P.up_to_constant = list(plain.get("up_to_constant") or [])
    detail = (entry or {}).get("discretization")
    detail = detail if isinstance(detail, dict) else {}
    P.time_word = detail.get("time_integration")
    P.dt_value = float(detail["dt"]) if detail.get("dt") is not None else None
    P.eqs = [classify(r, sp, where="equation for %s" % c) for c, r in zip(sp.components, residuals)]
    P.elements_block = (entry or {}).get("finite_element")
    unknowns = [(u, 0) if isinstance(u, str) else (u["name"], int(u.get("rank", 0)))
                for u in doc["model"]["strong_form"]["unknowns"]]
    P.unknown_ranks = unknowns
    P.conditions = _whole_conditions(doc, strong, sp, ranks, P.dim)
    for ic in strong.get("initial_conditions") or []:
        value = parse_expression(ic["formula"], sp) if ic.get("formula") is not None else _number(ic.get("value"))
        P.initial_values.append((ic["field"], value))
    from ymf.symbolic.notation import NotationError, Parser
    for item in (doc.get("solution_paths") or {}).get("analytical") or []:
        try:
            values = Parser(sp).assignments(item["solution"]["formula"], ranks)
        except NotationError as exc:
            raise SymbolicError("analytical solution %s: %s" % (item["name"], exc)) from exc
        P.exact_values = dict(values)
        break
    return P


def _split_problem(doc, entry, name, stabilization) -> _Problem:
    sub = _subproblem(doc, entry, name)
    data = sub["_data"]
    where = "sub-problem %s" % name
    if sub.get("classified") is False:
        raise UFLRefusal("%s has no equation to emit a form of: %s" % (where, sub.get("why", "it is not classified")))
    P = _Problem()
    P.subproblem = name
    P.dim = data["dim"]
    adr = sub["adr"]
    P.components = list(adr["components"])
    P.symbols = {c: sympy.Symbol(c, real=True) for c in P.components}
    P.unknown_ranks = [(n, 0 if comps == [n] else 1) for n, comps in sub["unknowns"].items()]
    P.ranks = dict(P.unknown_ranks)
    P.space = type("SplitSpace", (), {"components": P.components, "component_symbols": [P.symbols[c] for c in P.components],
                                      "dim": P.dim})()
    P.eqs = [_equation_from_data(e, P.dim, "%s, equation for %s" % (where, e["component"]))
             for e in adr["equations"]]
    P.time = data.get("time")
    P.time_word = sub.get("time_integration")
    P.elements_block = sub.get("finite_element")
    block = sub.get("stabilization")
    P.stab = {"method": "none"} if block is None else _checked_method(block)
    P.writes_back = sub.get("writes_back")
    P.reads = sub.get("reads") or {}
    P.element_size = tuple(n for n, meaning in (data.get("bound") or {}).items() if meaning == "element_size")
    for key, read in P.reads.items():
        comps = list(read.get("components") or [])
        if not comps:
            continue
        if comps == [key] or (len(comps) == 1 and comps[0] != "%s_0" % key):
            P.known_fields[comps[0]] = 0
            P.known_components[comps[0]] = (comps[0], None)
        else:
            P.known_fields[key] = 1
            for i, c in enumerate(comps):
                P.known_components[c] = (key, i)
    for c, code in (data.get("initial") or {}).items():
        if c in P.components:
            P.initial_codes[c] = code
    for c, code in (sub.get("initial") or {}).items():
        if c in P.components:
            P.initial_codes[c] = code
    P.conditions = _sub_conditions(sub, P)
    P.up_to_constant = _sub_up_to_constant(P)
    # the spec's exact solution, for the unknowns this sub-problem solves
    from ymf.symbolic.notation import NotationError, Parser
    from ymf.symbolic.problem import _coefficients, _frame
    strong, box, region, ranks, dim = _frame(doc)
    model_space = Space(dim, ranks, _coefficients(strong.get("coefficients") or {}, dim, strict=False))
    for item in (doc.get("solution_paths") or {}).get("analytical") or []:
        try:
            values = Parser(model_space).assignments(item["solution"]["formula"], ranks)
        except NotationError as exc:
            raise SymbolicError("analytical solution %s: %s" % (item["name"], exc)) from exc
        P.exact_values = {k: v for k, v in values.items() if k in P.ranks}
        break
    return P


def _sub_up_to_constant(P) -> List[str]:
    """The scalar unknowns of a sub-problem fixed only up to a constant: none has a Dirichlet condition, and each enters
    the equations through its gradient alone (``grad p`` of a momentum equation: an advective flux with a constant
    ``df/dp``, the unknown nowhere else), as ``ymf.symbolic.problem`` finds it from the written residuals."""
    fixed = {c for item in P.conditions if item["kind"] == "dirichlet" for c in item["values"]}
    out = []
    for name, rank in P.ranks.items():
        if rank != 0 or name in fixed:
            continue
        symbol, appears, alone = P.symbols[name], False, True
        for eq in P.eqs:
            parts = [eq.mass, eq.reaction, eq.hamiltonian] + list(eq.potential.values())
            parts += [e for tensor in eq.diffusion.values() for e in tensor]
            if any(sympy.sympify(e).has(symbol) for e in parts) or name in eq.diffusion:
                alone = False
            for f in eq.advection:
                slope = sympy.diff(f, symbol)
                if slope == 0:
                    continue
                if not slope.is_number or sympy.simplify(f - slope * symbol).has(symbol):
                    alone = False
                appears = True
        if alone and appears:
            out.append(name)
    return out


# --------------------------------------------------------------------------------------------------------------
# the forms
# --------------------------------------------------------------------------------------------------------------

#: the adjoint consistency term's sign by ``form`` (SIPG, NIPG, IIPG); ``proteus.ADRProblem.WEAK_FORMS``
WEAK_SIGMA = {"symmetric": 1.0, "nonsymmetric": -1.0, "incomplete": 0.0}
#: the penalty constant of Proteus's exterior flux of each form when the spec states none, by whether the system has
#: advection (``Advection_DiagonalUpwind_Diffusion_*IPG_exterior``) or not (``Diffusion_*IPG_exterior``, which keep
#: ``NF_base.penalty_constant``); ``NumericalFlux``
WEAK_DEFAULT_PENALTY = {False: {"symmetric": 2.0, "nonsymmetric": 2.0, "incomplete": 2.0},
                        True: {"symmetric": 100.0, "nonsymmetric": 10.0, "incomplete": 2.0}}


def _penalty_degree_factor(degree: int) -> float:
    """``NF_base.penaltyOrderFactor`` for a continuous space of degree ``degree``: 1 up to 2, ``p**2`` above."""
    return float(degree) ** 2 if degree > 2 else 1.0


def forms(doc: Dict[str, Any], discretization: Optional[str] = None, *, subproblem: Optional[str] = None,
          known: Optional[Dict[str, Any]] = None, domain=None, space=None, u=None, u_n=None, w=None, ds=None,
          dx=None, t=None, t_n=None, dt=None, stabilization: Any = None,
          weak_upwind: str = "lax_friedrichs") -> UFLForms:
    """The UFL residual and Jacobian of a composed spec's ADR system, in the named discretization's element.

    ``discretization`` names an entry of ``solution_paths.discretizations`` (the first if None). Without ``domain``
    (a ``ufl.Mesh``, dolfinx's ``mesh.ufl_domain()``) a simplex mesh of the spec's dimension is made, and the
    elements are basix's if basix is importable and a minimal pure-UFL Lagrange element otherwise; ``space`` (a
    ``ufl.FunctionSpace`` on the (mixed) element), ``u``, ``u_n`` and ``w`` take what a solver already has (dolfinx
    ``Function`` s); ``ds`` and ``dx`` are the measures (``ds`` with the facet tags as ``subdomain_data``); ``t``, ``t_n`` and ``dt``
    take the time level, the previous one and the step as the solver's own constants (dolfinx ``Constant`` s).
    ``stabilization`` overrides the spec's (a method word or a block).

    ``subproblem`` names one sub-problem of a split discretization: its form is emitted from ``split_problem``'s plain
    data, with every field it reads from the others a known field (UFL, ``known[field]``: a scalar field's name, a
    vector field's name for its ``(f_0, f_1)``; made as a Coefficient on a Lagrange P1 space when not given). Which
    sub-problem is solved when, what is lagged and what is written back is the driver's (see ``UFLForms.reads``).

    ``weak_upwind`` chooses the advective boundary flux of a weakly imposed Dirichlet component: ``lax_friedrichs``
    (the default: continuous, and Newton converges) or ``godunov`` (Proteus's exterior flux: a switch between the
    interior and the boundary flux, whose Newton iteration cycles on a velocity-pressure system; see :func:`_nitsche`).
    """
    if weak_upwind not in ("lax_friedrichs", "godunov"):
        raise UFLRefusal("weak_upwind %r: lax_friedrichs or godunov" % (weak_upwind,))
    entry = _discretization(doc, discretization)
    if subproblem is None and _is_hcurl(entry):
        return _hcurl_forms(doc, entry, known=known, domain=domain, space=space, u=u, u_n=u_n, w=w, t=t, t_n=t_n, dt=dt)
    from ymf.conditions import expand

    try:
        doc = expand(doc)
    except ValueError as exc:
        raise SymbolicError(str(exc)) from exc
    entry = _discretization(doc, discretization)
    _refuse_what_is_not_a_form(entry, doc, subproblem)
    P = _whole_problem(doc, entry, stabilization) if subproblem is None else \
        _split_problem(doc, entry, subproblem, stabilization)
    if stabilization is not None and subproblem is not None:
        from ymf.stabilization import resolve
        P.stab = _checked_method(resolve(stabilization, "stabilization"))
    dim, stab, sp = P.dim, P.stab, P.space
    if P.time is not None and P.time_word not in (None, "backward_euler"):
        raise UFLRefusal("time_integration %s: forms are emitted for backward Euler (an explicit Runge-Kutta or a "
                         "multistep method is the driver's)" % P.time_word)
    elements = _unknowns_of_block(P.unknown_ranks, P.elements_block, "the discretization") if space is None else []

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

    names = list(P.ranks)
    ranks = P.ranks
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
    unknowns = {name: ([name] if ranks[name] == 0 else ["%s_%d" % (name, i) for i in range(dim)]) for name in names}

    # the fields a sub-problem reads (known: Coefficients or what the driver passes), the element size, and every
    # component's gradient by the name the plain data gives it
    known_out: Dict[str, Any] = {}
    extra: Dict[str, Any] = {}
    if P.known_fields:
        known = dict(known or {})
        stray = sorted(set(known) - set(P.known_fields))
        if stray:
            raise UFLRefusal("known fields %s: sub-problem %s reads %s" % (", ".join(stray), P.subproblem,
                                                                          ", ".join(sorted(P.known_fields))))
        for field, rank in P.known_fields.items():
            if field not in known:
                known[field] = ufl.Coefficient(ufl.FunctionSpace(domain, _element(cell, "CG", 1, (dim,) if rank else ())))
            known_out[field] = known[field]
        for comp, (field, index) in P.known_components.items():
            extra[comp] = known[field] if index is None else known[field][index]
    elif known:
        raise UFLRefusal("known fields %s: the form of a whole discretization reads none (name a sub-problem)"
                         % ", ".join(sorted(known)))
    for name in P.element_size:
        extra[name] = ufl.CellDiameter(domain)

    def scope_of(comps, time):
        table = dict(comps)
        table.update(extra)
        for c, v in list(table.items()):
            if c in P.symbols or c in P.known_components:
                for k in range(dim):
                    table["grad_%s_%d" % (c, k)] = ufl.grad(v)[k]
        return _Scope(x, time, table)

    now = scope_of(comps_u, t)
    old = scope_of(comps_old, t_n)

    # ---- the classification ---------------------------------------------------------------------------------
    time = P.time
    transient = time is not None
    eqs = P.eqs
    for c, eq in zip(P.components, eqs):
        if eq.hamiltonian != 0 and stab["method"] in ("SUPG", "ASGS"):
            raise UFLRefusal("equation for %s: %s with a Hamiltonian term (%s): Proteus's adjoint of it is not "
                             "wired up either" % (c, stab["method"], eq.hamiltonian))
    syms = P.symbols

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
    for c, eq in zip(P.components, eqs):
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
    dirichlet, weak, F = _emit_conditions(P, names, now, comps_u, comps_w, element, ds, n, F, domain, flux, weak_upwind)
    initial = {}
    for field, value in P.initial_values:
        initial.update(_given(value, field, ranks, dim, sp, now))
    for comp, code in P.initial_codes.items():
        initial[comp] = {"ufl": to_ufl(_read_code(code, "initial value of %s" % comp), scope_of({}, t)), "code": code}
    exact = {}
    for name, value in P.exact_values.items():
        exact.update(_given(value, name, ranks, dim, sp, now))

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
    result.dirichlet, result.weak, result.initial, result.exact = dirichlet, weak, initial, exact
    result.time = list(time) if time else None
    result.dt_value = P.dt_value
    result.up_to_constant = list(P.up_to_constant)
    result.stabilization, result.tau, result.elements = stab, tau, elements
    result.subproblem, result.known, result.reads, result.writes_back = P.subproblem, known_out, P.reads, P.writes_back
    return result


# --------------------------------------------------------------------------------------------------------------
# H(curl): curl(curl(u)) + u = f with the lowest-order Nedelec element (the one equation Proteus's HcurlProblem reads)
# --------------------------------------------------------------------------------------------------------------

_HCURL_EQUATION = re.compile(r"^\s*curl\(\s*curl\(\s*(\w+)\s*\)\s*\)\s*\+\s*(\w+)\s*=\s*(\w+)\b")
_INTERVAL = re.compile(r"\[\s*([^,\]]+?)\s*,\s*([^\]]+?)\s*\]")


def _is_hcurl(entry) -> bool:
    block = ((entry or {}).get("finite_element") or {})
    slot = block.get("fields") or block.get("velocity") or {}
    return isinstance(slot, dict) and slot.get("family") == "N1curl"


def _hcurl_sympy(text, symbols, what):
    text = str(text).replace("\u03c0", "pi").replace("^", "**")
    ns = {sy.name: sy for sy in symbols}
    ns.update(pi=sympy.pi, sin=sympy.sin, cos=sympy.cos, exp=sympy.exp, sqrt=sympy.sqrt, tan=sympy.tan,
              sinh=sympy.sinh, cosh=sympy.cosh, tanh=sympy.tanh, log=sympy.log)
    try:
        return sympy.sympify(text, locals=ns)
    except (sympy.SympifyError, SyntaxError, TypeError) as exc:
        raise UFLRefusal("%s: %r is not a formula in x, y, z (%s)" % (what, text, exc)) from exc


def _hcurl_vector(text, symbols, dim, what):
    text = str(text)
    if "=" in text and text.split("=", 1)[0].strip().isidentifier():
        text = text.split("=", 1)[1]
    value = _hcurl_sympy(text.strip(), symbols, what)
    if not isinstance(value, (tuple, sympy.Tuple, list)) or len(value) != dim:
        raise UFLRefusal("%s must be a vector of %d components, written (a, b%s)" % (what, dim, ", c" if dim == 3 else ""))
    return list(value)


def _hcurl_forms(doc, entry, *, known, domain, space, u, u_n, w, t, t_n, dt) -> "UFLForms":
    """``curl(curl(u)) + u = f`` in H(curl), lowest-order Nedelec, one tangential Dirichlet condition (strong: data
    for the driver; weak: symmetric Nitsche terms in ``F``): the equation, the box, the condition and the exact solution
    are read as Proteus's :mod:`proteus.HcurlProblem` reads them, so one spec runs in both."""
    strong = doc["model"]["strong_form"]
    equations = [str(e) for e in strong.get("equations") or []]
    if len(equations) != 1 or not _HCURL_EQUATION.match(equations[0]):
        raise UFLRefusal("an N1curl discretization is wired for the one equation curl(curl(u)) + u = f; the spec states %r"
                         % (equations,))
    uname, mname, fname = _HCURL_EQUATION.match(equations[0]).groups()
    if uname != mname:
        raise UFLRefusal("the equation is curl(curl(%s)) + %s = f: the unknown and the mass term must be the same field"
                         % (uname, mname))
    sizes = _INTERVAL.findall(str(strong.get("domain", "")))
    if len(sizes) not in (2, 3):
        raise UFLRefusal("an N1curl discretization is wired for a box domain [a, b] x [c, d] (x [e, g]); got %r"
                         % (strong.get("domain"),))
    dim = len(sizes)
    sx, sy, sz = sympy.symbols("x y z")
    symbols = (sx, sy, sz)[:dim]
    coefficients = strong.get("coefficients") or {}
    if fname not in coefficients:
        raise UFLRefusal("the right-hand side %s is not among the coefficients" % fname)
    f_expr = _hcurl_vector(coefficients[fname], symbols, dim, "the coefficient %s" % fname)
    conditions = strong.get("boundary_conditions") or []
    if len(conditions) != 1:
        raise UFLRefusal("an N1curl discretization is wired for one tangential Dirichlet condition on the boundary; "
                         "the spec states %d conditions" % len(conditions))
    bc = conditions[0]
    if bc.get("type") != "dirichlet" or bc.get("component") != "tangential" or bc.get("variable") != uname:
        raise UFLRefusal("the condition on %s must be a dirichlet condition with component: tangential" % uname)
    imposed = bc.get("imposed", "strong")
    form = bc.get("form", "symmetric")
    if imposed not in ("strong", "weak") or (imposed == "weak" and form != "symmetric"):
        raise UFLRefusal("a tangential condition is imposed strong, or weak with form: symmetric (got %s %s)"
                         % (imposed, form))
    g_expr = _hcurl_vector(bc["formula"], symbols, dim, "the condition's formula")
    exact_expr = None
    for path in ((doc.get("solution_paths") or {}).get("analytical") or []):
        formula = (path.get("solution") or {}).get("formula")
        if formula:
            exact_expr = _hcurl_vector(formula, symbols, dim, "the exact solution")
            break
    entry_name = entry.get("name")
    elements = _unknowns_of_block([(uname, 1)], entry.get("finite_element"), "the discretization")

    if space is not None:
        domain = space.ufl_domain()
    if domain is None:
        cell = ufl.Cell(_CELLS[dim])
        domain = ufl.Mesh(_element(cell, "CG", 1, (dim,)))
    cell = domain.ufl_cell()
    if space is None:
        element = _element(cell, "N1curl", elements[0]["order"], (dim,))
        space = ufl.FunctionSpace(domain, element)
    else:
        element = space.ufl_element()
    u = u if u is not None else ufl.Coefficient(space)
    u_n = u_n if u_n is not None else ufl.Coefficient(space)
    w = w if w is not None else ufl.TestFunction(space)
    t = t if t is not None else ufl.Constant(domain)
    t_n = t_n if t_n is not None else ufl.Constant(domain)
    dt = dt if dt is not None else ufl.Constant(domain)
    dx = ufl.Measure("dx", domain=domain)
    ds = ufl.Measure("ds", domain=domain)
    x = ufl.SpatialCoordinate(domain)
    n = ufl.FacetNormal(domain)
    scope = _Scope(x, t, {})
    f_ufl = ufl.as_vector([to_ufl(e, scope) for e in f_expr])
    g_ufl = ufl.as_vector([to_ufl(e, scope) for e in g_expr])

    def cross_n(a):
        return a[0] * n[1] - a[1] * n[0] if dim == 2 else ufl.cross(a, n)

    def curl(a):
        return ufl.curl(a) if dim == 3 else a[1].dx(0) - a[0].dx(1)

    def dot(a, b):
        return a * b if dim == 2 else ufl.inner(a, b)

    F = (dot(curl(u), curl(w)) + ufl.inner(u, w) - ufl.inner(f_ufl, w)) * dx
    F_galerkin = F
    code = [to_code(e) for e in g_expr]
    dirichlet: List[Dict[str, Any]] = []
    weak: List[Dict[str, Any]] = []
    known_out: Dict[str, Any] = {}
    item = {"component": uname, "unknown": uname, "region": bc["region"], "tags": None, "where": None, "tangential": True,
            "path": [], "value": g_ufl, "code": code}
    if imposed == "strong":
        dirichlet.append(item)
    else:
        penalty = float(bc.get("penalty", 1000.0))
        # Proteus: penalty/h times the product of the two edge circulations; the tangential trace is constant on an edge
        # (a 2D facet), so that is penalty * (u x n)(w x n) ds; on a 3D face the edge sums become penalty/h_f (u x n).(w x n)
        scale = 1.0 if dim == 2 else 1.0 / ufl.CellDiameter(domain)
        # the data enters through its edge circulations (Proteus: "data g in the trace space"): a Function of the same
        # space the driver fills by interpolating ``code`` (known={"g": g_h}), not the analytic g, whose face L2 trace
        # error would not vanish with h in 3D
        g_h = (known or {}).get("g")
        if g_h is None:
            g_h = ufl.Coefficient(space)
        known_out["g"] = g_h
        F = F + dot(curl(u), cross_n(w)) * ds + dot(curl(w), cross_n(u - g_h)) * ds \
            + penalty * scale * dot(cross_n(u - g_h), cross_n(w)) * ds
        weak.append(dict(item, form="symmetric", penalty=penalty, sigma=-1.0, value=g_h, interpolate=True))
    exact = {}
    if exact_expr is not None:
        for i, e in enumerate(exact_expr):
            exact["%s_%d" % (uname, i)] = {"ufl": to_ufl(e, scope), "code": to_code(e)}
    result = UFLForms()
    result.dim, result.cell, result.mesh, result.element, result.V = dim, cell, domain, element, space
    result.u, result.u_n, result.w, result.t, result.t_n, result.dt = u, u_n, w, t, t_n, dt
    result.F, result.F_galerkin = F, F_galerkin
    result.J = ufl.derivative(F, u)
    result.unknowns = {uname: ["%s_%d" % (uname, i) for i in range(dim)]}
    result.components = {"%s_%d" % (uname, i): u[i] for i in range(dim)}
    result.dirichlet, result.weak, result.initial, result.exact = dirichlet, weak, {}, exact
    result.time, result.dt_value, result.up_to_constant = None, None, []
    result.stabilization, result.tau, result.elements = {"method": "none"}, {}, elements
    result.subproblem, result.known, result.reads, result.writes_back = None, known_out, {}, None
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


# --------------------------------------------------------------------------------------------------------------
# boundary conditions: read as data (from the spec, or a sub-problem's plain data), then emitted
# --------------------------------------------------------------------------------------------------------------


def _check_emittable(bc, where):
    from ymf.conditions import AXES
    restricted = [k for k in ("component", "only", "trace", "part")
                  if bc.get(k) is not None and not (k == "component" and bc[k] in AXES)]
    if restricted:
        raise UFLRefusal("boundary condition on %s: a %s restriction of a %s condition is not emitted"
                         % (where, restricted[0], bc["type"]))
    if bc.get("excluding"):
        raise UFLRefusal("boundary condition on %s: a condition on the region less the parts other conditions claim is "
                         "not emitted" % where)
    if bc["type"] not in ("dirichlet", "neumann", "robin"):
        raise UFLRefusal("boundary condition on %s: %s has no form here (only dirichlet, neumann and robin; "
                         "periodic pairing is the mesh's)" % (where, bc["type"]))


def _whole_conditions(doc, strong, sp, ranks, dim) -> List[Dict[str, Any]]:
    """The conditions of the composed spec as ``{kind, region, selector, unknown, values|robin, imposed, penalty,
    form}``, the values still sympy."""
    from ymf.conditions import AXES
    from ymf.normalize import boundary_conditions
    from ymf.symbolic.problem import _selector
    regions = {r["name"]: r for r in strong.get("boundary_regions", [])}
    domain = strong["domain"]
    try:
        conditions = boundary_conditions(strong)
    except ValueError as exc:
        raise SymbolicError(str(exc)) from exc
    items: List[Dict[str, Any]] = []
    for bc in conditions:
        _check_emittable(bc, bc["region"])
        name = bc["variable"]
        if name not in ranks:
            raise SymbolicError("boundary condition on %s: %s is not an unknown" % (bc["region"], name))
        if bc["region"] not in regions:
            raise SymbolicError("boundary condition: no boundary region named %r" % bc["region"])
        selector = _selector(regions[bc["region"]], domain, sp)
        axis = AXES.get(bc.get("component"))
        item = {"kind": bc["type"], "region": bc["region"], "selector": selector, "unknown": name,
                "imposed": bc.get("imposed"), "penalty": bc.get("penalty"), "form": bc.get("form")}
        if bc["type"] == "robin":
            if ranks[name] != 0:
                raise SymbolicError("robin condition on %s: %s is a vector; give one per component" % (bc["region"], name))
            alpha = parse_expression(str(bc["alpha"]), sp)
            beta = parse_expression(str(bc["beta"]), sp)
            if sympy.sympify(beta) == 0:
                raise SymbolicError("robin condition on %s: beta = 0 is a dirichlet condition" % bc["region"])
            g = parse_expression(bc["formula"], sp) if bc.get("formula") is not None else _number(bc["value"])
            item["robin"] = (alpha, beta, g)
            items.append(item)
            continue
        if bc.get("formula") is not None:
            value = parse_expression(bc["formula"], sp)
        elif bc.get("series") is not None:
            if ranks[name] == 1 and axis is None:
                raise SymbolicError("boundary condition on %s: %s is a vector, and a series is one number per time; "
                                    "give one condition per component" % (bc["region"], name))
            value = series_expression(bc["series"], "boundary condition on %s" % bc["region"])
        elif bc.get("value") is not None:
            value = _number(bc["value"])
            if ranks[name] == 1 and axis is None:
                value = sympy.Matrix([value] * dim)
        else:
            raise SymbolicError("boundary condition on %s: give value or formula" % bc["region"])
        if axis is not None:
            if ranks[name] == 0 or axis >= dim:
                raise SymbolicError("boundary condition on %s: no %s component of %s" % (bc["region"], bc["component"], name))
            item["values"] = {"%s_%d" % (name, axis): value}
        elif ranks[name] == 0:
            item["values"] = {name: value}
        else:
            if not isinstance(value, sympy.MatrixBase) or value.shape != (dim, 1):
                raise SymbolicError("boundary condition on %s: %s is a %d-vector; give it as (a, b%s)"
                                    % (bc["region"], name, dim, ", c" if dim == 3 else ""))
            item["values"] = {"%s_%d" % (name, i): value[i] for i in range(dim)}
        items.append(item)
    return items


def _sub_conditions(sub, P) -> List[Dict[str, Any]]:
    """The conditions of one sub-problem's plain data in the same form as :func:`_whole_conditions`'."""
    where = "sub-problem %s" % sub["name"]
    items: List[Dict[str, Any]] = []
    for bc in sub.get("boundary_conditions") or []:
        here = "%s on %s" % (bc["type"], bc["region"])
        if bc.get("trace") is not None:
            raise UFLRefusal(
                "%s, boundary condition %s: its value is the trace of %s via sub-problem %s: what another sub-problem "
                "holds on the boundary is the coupling, which is the driver's (pass the value as a known field)"
                % (where, here, bc["trace"].get("of"), bc["trace"].get("via")))
        if bc.get("sign") is not None or bc.get("indicator") is not None:
            raise UFLRefusal("%s, boundary condition %s: a condition on the sign of a level set (a phase indicator no "
                             "sub-problem carries) is not a value UFL can impose" % (where, here))
        _check_emittable(bc, here)
        name = bc.get("carried_by") or bc["variable"]
        if name not in P.ranks:
            raise SymbolicError("%s, boundary condition %s: %s is not an unknown of the sub-problem" % (where, here, name))
        selector = {"flags": bc["flags"]} if bc.get("flags") is not None else {"where": bc.get("where")}
        item = {"kind": bc["type"], "region": bc["region"], "selector": selector, "unknown": name,
                "imposed": bc.get("kind") if bc.get("kind") in ("strong", "weak") else None,
                "penalty": bc.get("penalty"), "form": bc.get("form")}
        if bc["type"] == "robin":
            item["robin"] = tuple(_read_code(bc[k], "%s, robin %s" % (where, k)) for k in ("alpha", "beta", "g"))
            items.append(item)
            continue
        comps = list(bc["components"])
        value = bc.get("value")
        if value is None and bc.get("series") is not None:
            expr = series_expression(bc["series"], "%s, boundary condition %s" % (where, here))
            item["values"] = {c: expr for c in comps}
            items.append(item)
            continue
        if value is None:
            raise SymbolicError("%s, boundary condition %s: give value or formula" % (where, here))
        if isinstance(value, dict):
            item["values"] = {c: _read_code(v, "%s, %s" % (where, here)) for c, v in value.items()}
        else:
            item["values"] = {c: _read_code(value, "%s, %s" % (where, here)) for c in comps}
        items.append(item)
    return items


def _facet_size(domain, dim, where):
    if dim == 1:
        raise UFLRefusal("%s: a facet of a one-dimensional cell is a point, with no size for penalty/h" % where)
    return ufl.FacetArea(domain) if dim == 2 else ufl.MaxFacetEdgeLength(domain)


def _emit_conditions(P, names, now, comps_u, comps_w, element, ds, n, F, domain, flux, upwind):
    """Dirichlet data (strong), the weak (Nitsche) Dirichlet terms, and ``F`` plus the boundary integrals of the
    Neumann and Robin conditions."""
    dim, ranks = P.dim, P.ranks
    scalar = _Scope(now.x, now.t, {})
    scalar.components.update({k: v for k, v in now.components.items() if k == "h" or k in P.element_size})
    dirichlet: List[Dict[str, Any]] = []
    weak: List[Dict[str, Any]] = []
    for item in P.conditions:
        region, selector = item["region"], item["selector"]
        name = item["unknown"]
        if item["kind"] == "robin":
            alpha, beta, g = item["robin"]
            q_n = (to_ufl(g, scalar) - to_ufl(alpha, scalar) * now.components[name]) / to_ufl(beta, scalar)
            F += q_n * comps_w[name] * _measure(ds, selector, region)
            continue
        for component, v in item["values"].items():
            if item["kind"] == "neumann":
                F += to_ufl(v, scalar) * comps_w[component] * _measure(ds, selector, region)
            elif item["imposed"] != "weak":
                dirichlet.append(dict(
                    component=component, unknown=name, path=_path(names, name, ranks, component, dim),
                    region=region, tags=selector.get("flags"), where=selector.get("where"),
                    value=to_ufl(v, scalar), code=to_code(v)))
        if item["kind"] == "dirichlet" and item["imposed"] == "weak":
            F = _nitsche(P, item, now, comps_u, comps_w, element, ds, n, F, domain, scalar, weak, upwind)
    return dirichlet, weak, F


def _nitsche(P, item, now, comps_u, comps_w, element, ds, n, F, domain, scalar, weak, upwind):
    """Add the weakly imposed Dirichlet condition of ``item`` to ``F``, as Proteus's exterior flux of the same ``form``
    and ``penalty`` does (``NumericalFlux.*IPG_exterior``), for every equation ``i`` and potential component ``k`` of
    it that the condition sets::

        + ((-a grad phi(u)).n + pen max_a (u_k - g_k)) w_i ds           consistency and penalty
        - sigma (u_k - g_k) (a grad w_i).n ds                            adjoint consistency (SIPG +1, NIPG -1, IIPG 0)
        pen = factor C / h_f,   max_a = max(0, entries of a)  (1 if any equation advects: the advective exterior fluxes
        do not scale the penalty by ``a``),   x max(1, dphi/du at g) for a nonlinear potential

    ``h_f`` is the facet's diameter (length in 2D, longest edge in 3D), ``C`` the stated penalty or the exterior
    flux's own, ``factor`` ``p**2`` for a continuous space of degree ``p > 2`` (``NF_base.penaltyOrderFactor``). An
    equation whose own component is set also takes an upwind advective flux in place of the interior one the Galerkin
    form has there: Proteus's exterior flux is Godunov's (the interior flux where the speeds ``df_ii.n`` of the interior
    and the boundary state are both outgoing, the flux of ``g`` where both are incoming, the sign of the shock speed
    between: ``weak_upwind="godunov"``), a switch whose Newton iteration cycles on Kovasznay Taylor-Hood (failed at
    32 cells with the stated penalty 10, and at 16 and 32 with the penalty scaled by ``a``, with or without backtracking, L2 and
    critical-point line searches; it converged at the other meshes of 8..64); the default is the local Lax-Friedrichs flux
    ``(f(u) + f(g)).n/2 - max(|df_ii(u).n|, |df_ii(g).n|) (g - u)/2``, which is the same upwind flux for linear
    advection (``f = a u``: ``f(u).n`` outflow, ``f(g).n`` inflow), continuous, and converges. An unknown set weakly
    that another equation's advective flux carries (the velocity in the continuity equation's flux) takes the
    boundary value there too (the adjoint term of the pressure-velocity coupling), with the sign of the form."""
    dim, region, selector = P.dim, item["region"], item["selector"]
    where = "weak Dirichlet condition on %s" % region
    form = item.get("form") or "symmetric"
    sigma = WEAK_SIGMA[form]
    if _has_dg(element):
        raise UFLRefusal("%s: a discontinuous space imposes Dirichlet data through its numerical flux's own penalty "
                         "and form, which this does not emit" % where)
    stated = item.get("penalty")
    advective = any(any(a != 0 for a in eq.advection) for eq in P.eqs)
    constant = float(stated) if stated is not None else WEAK_DEFAULT_PENALTY[advective][form]
    factor = _penalty_degree_factor(int(element.embedded_superdegree))
    dsr = _measure(ds, selector, region)
    h_f = _facet_size(domain, dim, where)
    pen = factor * constant / h_f
    gvals = {c: to_ufl(v, scalar) for c, v in item["values"].items()}
    bc_table = dict(now.components)
    bc_table.update(gvals)
    bc_scope = _Scope(now.x, now.t, bc_table)
    syms = P.symbols
    for ci, eq in zip(P.components, P.eqs):
        wi = comps_w[ci]
        if ci in gvals and any(a != 0 for a in eq.advection):
            F += _upwind_correction(eq, syms[ci], dim, now, bc_scope, comps_u[ci], gvals[ci], wi, n, dsr, upwind)
        for ck in gvals:
            # an unknown set weakly that another equation's advective flux carries (the velocity in the continuity
            # equation's flux v): its adjoint term takes the boundary value in place of the interior one
            if ck != ci and sigma != 0.0 and any(sympy.diff(a, syms[ck]) != 0 for a in eq.advection):
                slope = [to_ufl(sympy.diff(a, syms[ck]), now) if sympy.diff(a, syms[ck]) != 0 else 0.0
                         for a in eq.advection]
                F += -sigma * (comps_u[ck] - gvals[ck]) * sum(slope[j] * n[j] for j in range(dim)) * wi * dsr
        for ck, tensor in eq.diffusion.items():
            if ck not in gvals:
                continue
            potential = eq.potential.get(ck, syms[ck])
            grad_phi = ufl.grad(to_ufl(potential, now))
            a = [[to_ufl(tensor[j, k], now) if tensor[j, k] != 0 else 0.0 for k in range(dim)] for j in range(dim)]
            qn = sum(a[j][k] * grad_phi[k] * n[j] for j in range(dim) for k in range(dim))
            adjoint = sum(a[j][k] * n[k] * ufl.grad(wi)[j] for j in range(dim) for k in range(dim))
            max_a = 0.0
            for j in range(dim):
                for k in range(dim):
                    if tensor[j, k] != 0:
                        max_a = ufl.max_value(max_a, a[j][k])
            # a diffusion-only problem's exterior flux scales the penalty by max_a (``Diffusion_*IPG_exterior``:
            # scale_penalty=1); the advective ones do not (``Advection_DiagonalUpwind_Diffusion_*IPG_exterior`` leave
            # the wrapper's default scale_penalty=0), so there the penalty is the constant over h, whatever ``a`` is
            scale = pen * max_a if not advective else pen
            if ck in eq.potential:
                scale = scale * ufl.max_value(1.0, to_ufl(sympy.diff(eq.potential[ck], syms[ck]), bc_scope))
            jump = comps_u[ck] - gvals[ck]
            F += (-qn * wi + scale * jump * wi) * dsr - sigma * jump * adjoint * dsr
    for c, g in gvals.items():
        weak.append(dict(component=c, unknown=item["unknown"], region=region, tags=selector.get("flags"),
                         where=selector.get("where"), form=form, sigma=sigma, penalty=constant, penalty_factor=factor, scaled_by_diffusion=not advective,
                         path=_path(list(P.ranks), item["unknown"], P.ranks, c, dim), value=g,
                         code=to_code(item["values"][c])))
    return F


def _upwind_correction(eq, symbol, dim, now, bc_scope, u_c, g_c, w_c, n, dsr, upwind):
    """``(flux - f(u).n) w ds``: Proteus's exterior advective flux (the Godunov flux between the interior state and the
    boundary value) in place of the interior flux."""
    def dot(a, b):
        return sum(a[i] * b[i] for i in range(dim))

    f_u = [to_ufl(a, now) if a != 0 else 0.0 for a in eq.advection]
    f_g = [to_ufl(a, bc_scope) if a != 0 else 0.0 for a in eq.advection]
    df_u = [to_ufl(sympy.diff(a, symbol), now) if a != 0 else 0.0 for a in eq.advection]
    df_g = [to_ufl(sympy.diff(a, symbol), bc_scope) if a != 0 else 0.0 for a in eq.advection]
    lf, rf, ls, rs = dot(f_u, n), dot(f_g, n), dot(df_u, n), dot(df_g, n)
    if upwind == "lax_friedrichs":
        out = 0.5 * (lf + rf) - 0.5 * ufl.max_value(abs(ls), abs(rs)) * (g_c - u_c)
        return (out - lf) * w_c * dsr
    u_jump, f_jump = g_c - u_c, rf - lf
    shock = ufl.conditional(ufl.gt(abs(u_jump), abs(f_jump) * 1e-16), f_jump / ufl.conditional(
        ufl.eq(u_jump, 0.0), 1.0, u_jump), 0.0)
    out = ufl.conditional(
        ufl.And(ufl.ge(ls, 0.0), ufl.ge(rs, 0.0)), lf,
        ufl.conditional(ufl.And(ufl.le(ls, 0.0), ufl.le(rs, 0.0)), rf,
                        ufl.conditional(ufl.And(ufl.ge(ls, 0.0), ufl.le(rs, 0.0)),
                                        ufl.conditional(ufl.ge(shock, 0.0), lf, rf), 0.5 * (lf + rf))))
    return (out - lf) * w_c * dsr


def _has_dg(element) -> bool:
    """Whether any unknown of the (mixed) element is discontinuous."""
    parts = list(element.sub_elements) or [element]
    return any(e.sobolev_space == L2 for e in parts)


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


#: ``R`` of the unit-edge equilateral simplex: its columns are ``v_i - v_0`` for the vertices (0,0,0), (1,0,0),
#: (1/2, sqrt(3)/2, 0), (1/2, sqrt(3)/6, sqrt(6)/3) (the first ``d + 1``); proteus ``SubgridError.EQUILATERAL_R``
_EQUILATERAL_R = {1: ((1.0,),),
                  2: ((1.0, 0.5), (0.0, 3.0 ** 0.5 / 2.0)),
                  3: ((1.0, 0.5, 0.5), (0.0, 3.0 ** 0.5 / 2.0, 3.0 ** 0.5 / 6.0), (0.0, 0.0, 6.0 ** 0.5 / 3.0))}


def _sub_cells(cell):
    """The cell, or the cells of a Firedrake mixed space's cell sequence."""
    subs = getattr(cell, "cells", None)
    subs = subs() if callable(subs) else subs
    return list(subs) if subs else [cell]


def _is_simplex(cell) -> bool:
    simplex = cell.is_simplex
    return bool(simplex() if callable(simplex) else simplex)


def _equilateral_R(domain, dim):
    if not all(_is_simplex(c) for c in _sub_cells(domain.ufl_cell())):
        raise UFLRefusal("metric: equilateral is the metric of the equilateral simplex: it is wired for interval, "
                         "triangle and tetrahedron cells, not %s" % _cellname(domain.ufl_cell()))
    return ufl.as_matrix(_EQUILATERAL_R[dim])


def _stabilize(stab, sp, eqs, ranks, names, dim, domain, now, old, comps_u, comps_w, flux, transient, dt, dx):
    scalar_comps = [c for n_, r in ranks.items() if r == 0 for c in [n_]]
    vector = [n_ for n_, r in ranks.items() if r == 1]
    tau_form = stab.get("tau", METRIC)
    lagged = bool(stab.get("lagged", False))
    sc = stab.get("shock_capturing")
    K = ufl.JacobianInverse(domain)
    if stab.get("metric", "reference") == "equilateral":
        K = _equilateral_R(domain, dim) * K            # J_eq^-1 = R J^-1 (proteus SubgridError.metric_inverse_j)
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
    advecting = stab.get("advecting_velocity", "current")
    v_adv = [comps_u_scope(now if advecting == "current" else old, c) for c in vcomps]
    q = comps_w[pcomp]
    add = 0
    R_m = [strong(eq, now) for eq in mom]
    rho_adj = rho_now(mom[0], syms, vcomps[0], now)
    for i, (c, eq) in enumerate(zip(vcomps, mom)):
        wi = comps_w[c]
        grad_w = ufl.grad(wi)
        lap = sum(ufl.grad(grad_w)[j, j] for j in range(dim))
        adjoint = rho_adj * sum(v_adv[j] * grad_w[j] for j in range(dim)) + nu * lap + ufl.grad(q)[i]
        add += tau_v * R_m[i] * adjoint * dx
        if advecting == "current":
            # the transposed term of the conservative flux's adjoint, rho v_i R_j d_j w_i (proteus's Lstar*w)
            add += tau_v * rho_adj * v_adv[i] * sum(R_m[j] * grad_w[j] for j in range(dim)) * dx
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
