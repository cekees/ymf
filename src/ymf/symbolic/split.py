"""A split discretization -> one plain-data problem per sub-problem.

A discretization with ``subproblems`` solves the model as a sequence of
smaller problems in each step (see the guide, "Splitting a discretization
into sub-problems"). The whole model need not be one ADR system -- two-phase
level-set flow is not: ``v·∇φ`` is a Hamiltonian in another unknown -- but
each sub-problem is, once what it reads from the others is data. So each one
is classified on its own:

* its **unknowns** are the unknowns of the model equations it ``solves``
  (their ``for``), and the unknown of its own ``equation`` (its ``for``, by
  default the unknown it ``introduces``);
* every other field it reads must be declared in ``lags``; it is a **known
  field**, a function of the coordinates and time, which the plain data
  names (``v_0``) and whose gradient it names ``grad_<field>_<axis>``; a
  coefficient lagged ``via`` the sub-problem that carries it (``χ`` via the
  one that introduces ``χh``, approximating ``χ``) is that carrier;
* the symbols the discretization ``binds`` (``h``, ``ε = 1.5 h``) are
  substituted, and the sharp functions it ``regularize``\\ s become smooth
  ones: Proteus's smoothed Heaviside of width ε,
  ``H_ε(φ) = (1 + φ/ε + sin(πφ/ε)/π)/2`` on ``|φ| ≤ ε`` (``gf.H`` in
  ``equivalent_polynomials.h``), whose derivative is its ``gf.D``, and the
  smoothed sign ``2 H_ε − 1`` of its redistancing.

The result is plain data, like :func:`ymf.symbolic.adr_problem`'s: what a
dispatcher maps onto a solver's modules, and what a kernel generator reads.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import sympy

from ymf.conditions import AXES
from ymf.stabilization import for_subproblem
from ymf.vocabulary import canonical
from ymf.symbolic.adr import adr_form, to_code
from ymf.symbolic.language import Space, SymbolicError, parse_equation, parse_expression

__all__ = ["split_problem", "smoothed_heaviside", "smoothed_sign", "REGULARIZATIONS"]


def smoothed_heaviside(phi, eps):
    """Proteus's ``gf.H(eps, phi)``: 0 below -ε, 1 above ε, smooth between."""
    return sympy.Piecewise(
        (sympy.Integer(1), phi > eps),
        (sympy.Integer(0), phi < -eps),
        ((1 + phi / eps + sympy.sin(sympy.pi * phi / eps) / sympy.pi) / 2, True))


def smoothed_sign(phi, eps):
    """``2 H_ε(φ) − 1``, the sign Proteus's redistancing uses."""
    return 2 * smoothed_heaviside(phi, eps) - 1


def wet_dry_inverse(h, eps):
    """Proteus's SW2DCV ``one_over_hReg``: ``2h / (h² + max(h, ε)²)``, which
    is ``1/h`` where ``h ≥ ε`` and goes to 0 with ``h`` instead of blowing up."""
    return 2 * h / (h ** 2 + sympy.Max(h, eps) ** 2)


_SHIFTED_NORMS: Dict[Any, Any] = {}


def shifted_norm(v, shift):
    """``norm(v)`` whose derivative is ``v_k / (norm(v) + shift)`` (proteus's RDLS ``dH``, ``|∇u| + 1e-12``): the value is the
    exact Euclidean norm, only the derivative is shifted, so the Jacobian's denominator cannot vanish where ``∇u = 0``. A
    scalar's norm is its absolute value, left as it is."""
    if not isinstance(v, sympy.MatrixBase):
        return sympy.Abs(v)
    if v.shape[1] != 1:
        raise ValueError("norm needs a vector, got a %dx%d tensor" % v.shape)
    key = sympy.sympify(shift)
    if key not in _SHIFTED_NORMS:
        def value(self):
            return sympy.sqrt(sum(a ** 2 for a in self.args))

        def fdiff(self, argindex=1):
            return self.args[argindex - 1] / (value(self) + key)
        _SHIFTED_NORMS[key] = type("ShiftedNorm", (sympy.Function,), {"fdiff": fdiff, "_ymf_value": value})
    return _SHIFTED_NORMS[key](*list(v))


#: sharp function -> {regularization name: f(argument, width)}; ``inverse``
#: is the reciprocal of the unknown its rule names (``of``), not a function
#: of the notation: every negative power ``h^(-k)`` is read as ``(1/h)_ε^k``
REGULARIZATIONS = {
    "heaviside": {"smoothed_heaviside": smoothed_heaviside, "exact_cut_cells": None},
    "sign": {"smoothed_sign": smoothed_sign, "exact_cut_cells": None},
    "inverse": {"wet_dry_cutoff": wet_dry_inverse},
    "norm": {"derivative_shift": shifted_norm},
}

#: the regularization that is not a function of the point: ``heaviside(a)`` and ``sign(a)`` of a field ``a`` the
#: sub-problem reads are integrated exactly over each cut element by the solver (equivalent polynomials), and
#: handed back as a per-point field ``H_a`` (``sign`` = ``2 H_a - 1``), read ``via: driver``
CUT_CELLS = "exact_cut_cells"


_CUT_CLASSES: Dict[str, Any] = {}


def _cut_class(name, args, dirac):
    """The sympy function ``name`` of one argument (the sharp function's argument): its value is the per-point field
    ``name`` the solver supplies, and its derivative along the argument is the per-point field ``dirac`` (the surface Dirac
    over the gradient of the argument), so the chain rule gives ``d name / d u = dirac * d(argument)/du`` and the printer
    writes the field's name."""
    key = (name, dirac, args)
    if key not in _CUT_CLASSES:
        def fdiff(self, argindex=1):
            return sympy.Function(dirac, real=True)(*args)
        _CUT_CLASSES[key] = type(name, (sympy.Function,), {"nargs": 1, "fdiff": fdiff, "_ymf_field": name})
    return _CUT_CLASSES[key]


def _cut_cell_function(function, dim, known, found, where, unknowns=()):
    """The ``heaviside`` or ``sign`` of ``exact_cut_cells``: the argument is a known field ``a`` (becomes the field ``H_a``)
    or a linear combination of known fields and of this sub-problem's unknowns (``φ + φc``: the cut cells of the
    iterate). The solver supplies ``H`` per point (recorded in ``found``, ``{H_a: (argument, None)}``); with an unknown in
    the argument it also supplies the surface Dirac ``D_a`` over the argument's gradient (``{D_a: (argument, H_a)}``), which is
    the derivative of ``H`` along the argument. ``sign`` = ``2 H - 1``. An argument that is not linear in the unknowns, or reads
    anything but fields and unknowns (a coordinate, a gradient), is refused: no per-element fit of it exists."""
    from sympy.core.function import AppliedUndef
    coords = tuple(sympy.symbols("x y z", real=True)[:dim]) + (sympy.Symbol("t", real=True),)
    unknown_symbols = {sympy.Symbol(u, real=True): u for u in unknowns}

    def refuse(a, why):
        raise SymbolicError(
            "%s: %s is regularized by exact_cut_cells, whose argument must be a known field the sub-problem reads, or a "
            "sum of those and its unknowns with constant coefficients (its nodal values are the cut elements' data); "
            "%s is not (%s)" % (where, function, a, why))

    def apply(a, *rest):
        a = sympy.sympify(a)
        fields = sorted({f.func.__name__ for f in a.atoms(AppliedUndef)})
        if any(f not in known for f in fields):
            refuse(a, "it reads a function the sub-problem does not read")
        if a.has(sympy.Derivative):
            refuse(a, "it differentiates a field")
        bare = {s for s in a.subs({f: sympy.Dummy() for f in a.atoms(AppliedUndef)}).free_symbols
                if not isinstance(s, sympy.Dummy)}                                  # outside the fields
        used = [s for s in bare if s in unknown_symbols]
        if any(s not in unknown_symbols for s in bare):
            refuse(a, "it holds a coordinate, time or another symbol outside a field")
        if not (fields or used):
            refuse(a, "it reads no field")
        for s in used:
            if not sympy.diff(a, s).is_number:
                refuse(a, "it is not linear in %s" % (unknown_symbols[s],))
        from ymf.symbolic.adr import to_code
        text = to_code(a)
        stem = "_".join(fields + sorted(unknown_symbols[s] for s in used))
        name = "H_" + stem
        if name in found and found[name][0] != text:
            raise SymbolicError("%s: two different arguments of exact_cut_cells make the field %s (%s and %s): "
                                "write them with different fields" % (where, name, found[name][0], text))
        if isinstance(a, AppliedUndef) and not used:
            found[name] = (a.func.__name__, None)
            H = sympy.Function(name, real=True)(*coords)
        else:
            found[name] = (text, None)
            dirac = None
            if used:
                dirac = "D_" + stem
                found[dirac] = (text, name)
            H = (_cut_class(name, coords, dirac)(a) if used else sympy.Function(name, real=True)(*coords))
        return H if function == "heaviside" else 2 * H - 1
    return apply


def _background_diffusion(block, known, bound, dim, where):
    """The ``background_diffusion`` block with what a solver needs to evaluate it: the viscosity
    ``factor h_e [|of| > beyond]`` as one numpy expression (``coefficient``) in the field ``of``, the binds' symbols and the
    mesh symbol ``h_e`` (the element diameter, which the solver supplies), isotropic and independent of the unknown. It is not a
    term of the equation (the spec's PDE has none): a stabilization, as the shock-capturing viscosity is."""
    if block["of"] not in known:
        raise SymbolicError("%s: stabilization.background_diffusion.of is %r, which the sub-problem does not read (it reads %s)"
                            % (where, block["of"], ", ".join(sorted(known)) or "nothing"))
    try:
        beyond = parse_expression(block["beyond"], Space(dim, {}, bound))
    except SymbolicError as exc:
        raise SymbolicError("%s: stabilization.background_diffusion.beyond: %s" % (where, exc)) from exc
    code = ("%r*h_e*numpy.select([numpy.less(%s, numpy.absolute(%s)),True], [1,0], default=numpy.nan)"
            % (block["factor"], to_code(beyond), block["of"]))
    return dict(block, coefficient=code, mesh_symbols=["h_e"])


def _pin(pin, own, bound, dim, where):
    """``pin: {unknown, within}``: the dofs of ``unknown`` whose starting value is within ``within`` of zero keep that value.
    Plain data for the solver: ``{unknown, within (code over the binds and mesh symbols), to}``. A constraint on dofs (a row
    operation of the solve), not a term of the weak form, so the ADR form is unchanged."""
    if pin["unknown"] not in own:
        raise SymbolicError("%s: pin.unknown is %r, which the sub-problem does not solve (it solves %s)"
                            % (where, pin["unknown"], ", ".join(own) or "nothing"))
    if own[pin["unknown"]] != 0:
        raise SymbolicError("%s: pin.unknown %s is a vector; a pin holds a scalar's dofs" % (where, pin["unknown"]))
    try:
        within = parse_expression(pin["within"], Space(dim, {}, bound))
    except SymbolicError as exc:
        raise SymbolicError("%s: pin.within: %s" % (where, exc)) from exc
    return {"unknown": pin["unknown"], "within": to_code(within), "to": pin.get("to", "start_value")}


def _interface_dirichlet(block, own, known, bound, dim, where):
    """``interface_dirichlet: {reference, width, factor, active}``: proteus's RDLS ``freezeLevelSet = 0`` as plain data. A
    weak Dirichlet reaction that holds ``unknown`` to ``reference`` (the field it is read as at the start of the solve) on the
    interface band::

        residual   += S (factor/h_phi) D(width, reference) (reference - u) w
        jacobian   += -S (factor/h_phi) D(width, reference) psi_j w

    ``D`` is the regularized Dirac of ``reference``, supplied per point by the solver (``dirac``); ``h_phi`` the nodal-
    interpolated element diameter (a mesh symbol); ``S`` a scalar the driver sets per solve (``switch``): 1 is freezeLevelSet = 0,
    0 is freezeLevelSet = 1. The coefficient does not depend on u. Not a term of the ADR form (unchanged), so a sub-problem
    without the word is unchanged."""
    unknown = block.get("unknown") or (next(iter(own)) if len(own) == 1 else None)
    if unknown is None or unknown not in own:
        raise SymbolicError("%s: interface_dirichlet.unknown is %r, which the sub-problem does not solve (it solves %s); name "
                            "one" % (where, block.get("unknown"), ", ".join(own) or "nothing"))
    if own[unknown] != 0:
        raise SymbolicError("%s: interface_dirichlet.unknown %s is a vector; the term holds a scalar" % (where, unknown))
    if block["reference"] not in known:
        raise SymbolicError("%s: interface_dirichlet.reference is %r, which the sub-problem does not read (it reads %s)"
                            % (where, block["reference"], ", ".join(sorted(known)) or "nothing"))
    try:
        width = parse_expression(block["width"], Space(dim, {}, bound))
    except SymbolicError as exc:
        raise SymbolicError("%s: interface_dirichlet.width: %s" % (where, exc)) from exc
    factor = float(block.get("factor", 10.0))
    ref, dirac = block["reference"], "D_" + block["reference"]
    return {"unknown": unknown, "reference": ref, "factor": factor, "width": to_code(width),
            "dirac": {"name": dirac, "of": ref, "width": to_code(width), "by": "smoothed_heaviside_derivative"},
            "mesh_symbols": ["h_phi"], "coefficient": "%r*%s/h_phi" % (factor, dirac),
            "switch": {"name": "interface_dirichlet_active", "set_by": "driver", "on": 1, "off": 0,
                       "proteus": "freezeLevelSet = 0 is on, 1 is off"},
            "terms": {"residual": "S*coefficient*(%s - %s)*w" % (ref, unknown),
                      "jacobian": "-S*coefficient*psi_j*w"}}


def _elliptic_redistancing(block, own, known, bound, dim, where):
    """``elliptic_redistancing: {mode, of, width, potential, penalty, background_dissipation, reference}``: proteus's RDLS
    ``ELLIPTIC_REDISTANCING`` 1, 2, 3 as plain data. In place of the eikonal Hamiltonian row (the ADR form, unchanged)::

        residual   = residualEikonal w + (d + beta h_e) grad u . grad w [- q . grad w] + alpha (u - reference) delta w
        jacobian   = Hamiltonian' + (1 + beta h_e) grad psi_j . grad w [+ the nonlinear terms, mode 1]
                     + (i == j) alpha delta w                                               (lumped)

    with ``d`` the potential's diffusivity (mode 1) or 1 (modes 2, 3), ``beta`` the background dissipation, ``delta`` the Dirac
    of width ``width`` at the field ``of``, ``q`` the lumped C0 normal reconstruction the driver supplies (``reads``). Mode 1's
    Jacobian adds ``coeff1 grad psi_j . grad w + coeff2 dV (grad u . grad psi_i)(grad u . grad psi_j)``. The block carries the
    formulas as numpy code in ``norm_grad_u`` (``|grad u| + 1e-10``)."""
    mode = block["mode"]
    unknown = next(iter(own)) if len(own) == 1 else None
    if unknown is None or own[unknown] != 0:
        raise SymbolicError("%s: elliptic_redistancing is a scalar redistancing: the sub-problem solves %s"
                            % (where, ", ".join(own) or "nothing"))
    for key in ("of", "reference"):
        field = block.get(key, block["of"])
        if field not in known:
            raise SymbolicError("%s: elliptic_redistancing.%s is %r, which the sub-problem does not read (it reads %s)"
                                % (where, key, field, ", ".join(sorted(known)) or "nothing"))
    try:
        width = parse_expression(block["width"], Space(dim, {}, bound))
    except SymbolicError as exc:
        raise SymbolicError("%s: elliptic_redistancing.width: %s" % (where, exc)) from exc
    text = str(block.get("penalty", "1e9")).strip()
    penalty = float("inf") if text == "inf" else float(text)
    beta = float(block.get("background_dissipation", 1.0))
    potential = block.get("potential", "single")
    if mode == "nonlinear_potential":
        coeff = ("1 - 1/norm_grad_u" if potential == "single" else "1 + 2*norm_grad_u**2 - 3*norm_grad_u")
        coeff1 = "0" if potential == "single" else "numpy.maximum(1e-10, 2*norm_grad_u**2 - 3*norm_grad_u)"
        coeff2 = "1/norm_grad_u**3" if potential == "single" else "numpy.maximum(1e-10, 4 - 3/norm_grad_u)"
        diffusivity = {"coefficient": coeff, "jacobian": {"coeff1": coeff1, "coeff2": coeff2}}
        reads = {}
    else:
        diffusivity = {"coefficient": "1", "reconstruction": "q"}
        reads = {"q_%s" % axis: {"at": "current_step", "via": "driver", "of": "normal_reconstruction",
                                 "components": ["q_%s" % axis]} for axis in "xyz"[:dim]}
    ref = block.get("reference", block["of"])
    return dict({"mode": mode, "proteus": {"nonlinear_potential": 1, "linear_reconstruction": 2,
                                           "nonlinear_reconstruction": 3}[mode],
                 "unknown": unknown, "of": block["of"], "reference": ref,
                 "delta": {"name": "delta", "of": block["of"], "width": to_code(width),
                           "by": "smoothed_heaviside_derivative"},
                 "sign": {"by": "smoothed_sign", "of": block["of"], "width": to_code(width)},
                 "diffusivity": diffusivity, "penalty": penalty if penalty != float("inf") else "inf",
                 "pins_interface": penalty == float("inf"),
                 "background_dissipation": {"factor": beta, "coefficient": "%r*h_e" % beta},
                 "mesh_symbols": ["h_e"], "shift": 1e-10}, **({"reads": reads} if reads else {}))


def _cut_note(by, cut_fields):
    """What ``exact_cut_cells`` of an argument holding an unknown adds to the record: its derivative is the surface Dirac
    (``derivative: surface_dirac``), and the argument when only one was written."""
    if by != CUT_CELLS or not any(kind for _, kind in cut_fields.values()):
        return {}
    arguments = sorted({of for of, kind in cut_fields.values() if kind})
    return dict({"derivative": "surface_dirac"}, **({"of": arguments[0]} if len(arguments) == 1 else {}))


def split_problem(doc: Dict[str, Any], discretization: str) -> Dict[str, Any]:
    """The plain-data problem of each sub-problem of ``discretization``.

    ``doc`` is a validated, composed spec (its names were checked on load,
    ymf.references). Returns::

        {"discretization": name, "dim": d,
         "domain": {"lower": [...], "upper": [...]}, "time": [t0, t1] | None,
         "bound": {symbol: meaning or code},
         "initial": {component: code},          # the model unknowns'
         "subproblems": [{"name", "unknowns", "adr", "reads", "coefficients",
                          "regularized", "initial", "boundary_conditions",
                          ...}, ...]}

    A sub-problem that solves nothing it can classify (one that only spins
    the run up, or enforces a constraint it gives no equation for) has
    ``"classified": False`` and the reason instead of ``adr``.
    """
    from ymf.conditions import expand
    try:
        doc = expand(doc)          # aliases and condition sets: only their expansion is solved
    except ValueError as exc:
        raise SymbolicError(str(exc)) from exc
    from ymf.discretizations import subproblem_solver
    from ymf.normalize import normalize_equations
    from ymf.symbolic.problem import (_coefficients, _frame, _named_form,
                                      _state_coefficient_data)
    entries = (doc.get("solution_paths") or {}).get("discretizations") or []
    entry = next((d for d in entries if d.get("name") == discretization), None)
    if entry is None:
        raise SymbolicError("no discretization named %r (have: %s)"
                            % (discretization, ", ".join(d.get("name", "?") for d in entries)))
    subproblems = entry.get("subproblems") or []
    if not subproblems:
        raise SymbolicError("discretization %s is not split into sub-problems; "
                            "adr_problem reads it as one system" % (discretization,))
    strong, box, region, ranks, dim = _frame(doc)
    equations = {e["name"]: e for e in normalize_equations(strong.get("equations") or [])}
    spec = strong.get("coefficients") or {}
    introduced = {s["introduces"]["name"]: s for s in subproblems if s.get("introduces")}
    approximates = {s["introduces"]["approximates"]: s["introduces"]["name"]
                    for s in subproblems if (s.get("introduces") or {}).get("approximates")}
    entry_bound = _bind(entry.get("binds") or {}, {}, dim, "the discretization's binds")
    # phase indicators (χ := heaviside(φ)) no sub-problem carries: a condition
    # on one is the sub-problem solving its level set's (C5 decision 18)
    from ymf.vocabulary import heaviside_of
    uncarried = {c: u for c, u in heaviside_of(doc).items() if c not in approximates}

    numbers = _coefficients(spec, dim, strict=False)
    domain = strong["domain"]
    time = None
    if box is not None:
        lower, upper = box
        if isinstance(domain, dict) and domain.get("time"):
            time = list(domain["time"])
    else:
        from ymf.symbolic.notation import Parser
        lower, upper, interval = Parser(Space(dim, {}, numbers)).domain(domain)
        time = list(interval) if interval else None
    out_subs = []
    for sub in subproblems:
        where = "sub-problem %s" % (sub["name"],)
        bound = _bind(sub.get("binds") or {}, entry_bound, dim, where + " binds")
        record: Dict[str, Any] = {"name": sub["name"]}
        for key in ("solves", "enforces", "writes_back", "pseudo_time", "spin_up",
                    "finite_element", "time_integration", "proteus"):
            if key in sub:
                record[key] = sub[key]
        if sub.get("dispersion") is not None:
            from ymf.dispersion import resolve as resolve_dispersion
            record["dispersion"] = resolve_dispersion(sub["dispersion"], where + " dispersion")
        stabilization = for_subproblem(entry, sub)
        if stabilization is not None:
            record["stabilization"] = stabilization
        record["solver"] = subproblem_solver(entry, sub)

        # its unknowns, and the text of every equation it classifies
        own: Dict[str, int] = {}
        texts: List[Tuple[str, str]] = []
        for name in sub.get("solves") or []:
            equation = equations[name]
            if equation["for"] is None:
                raise SymbolicError("%s solves %s, which does not say which unknown it is "
                                    "for; give the model's equations 'for'" % (where, name))
            own[equation["for"]] = ranks[equation["for"]]
            texts.append((name, equation["equation"]))
        if sub.get("equation"):
            target = sub.get("for") or (sub.get("introduces") or {}).get("name")
            if target is None:
                raise SymbolicError("%s gives an equation but not the unknown it is for: "
                                    "give for:" % (where,))
            own[target] = ranks.get(target, 0)
            texts.append(("equation", sub["equation"]))

        # what it reads: known fields, and coefficients read through a carrier
        fields: Dict[str, int] = {}
        preset: Dict[str, Any] = {}
        reads: Dict[str, Any] = {}
        driven: set = set()
        for name, lag in (sub.get("lags") or {}).items():
            lag = lag if isinstance(lag, dict) else {"at": lag}
            target = lag.get("of", name)
            read = {"at": lag["at"]}
            if "via" in lag:
                read["via"] = lag["via"]
            if "of" in lag:
                read["of"] = lag["of"]
            if lag.get("via") == "driver":
                # a coefficient the solver supplies as a per-point field (porosity from the flow model's own array):
                # read as a scalar known field in place of its formula
                if target not in spec or lag.get("of") is not None:
                    raise SymbolicError("%s: lags.%s via driver: only a coefficient of the model is supplied by the "
                                        "driver, by its own name" % (where, name))
                if isinstance(spec[target], dict) and spec[target].get("depends_on"):
                    raise SymbolicError("%s: lags.%s via driver: a coefficient that follows an unknown is a function "
                                        "of the state, not a field the driver supplies" % (where, name))
                fields[name] = 0
                driven.add(name)
            elif target in ranks or target in introduced:
                fields[name] = ranks.get(target, 0)
            elif target in spec and target in approximates:
                carrier = approximates[target]
                fields[carrier] = 0
                read["carried_by"] = carrier
            reads[name] = read
        # the coefficients a dispersion closure computes (Pd, Qd) are fields the solver supplies at each point, with their
        # gradients (the dispersive pressure's gradient is a force), as a field read from another sub-problem is
        for name in (sub.get("dispersion") or {}).get("closes") or []:
            fields[name] = 0
            reads[name] = {"via": "dispersion", "at": "current_step"}
        known = Space(dim, own, {}, fields).known
        for name, read in reads.items():
            field = read.get("carried_by", name)
            if field in known:
                if "carried_by" in read or name in driven:
                    preset[name] = known[field]
                read["components"] = ([field] if fields[field] == 0 else
                                      ["%s_%d" % (field, i) for i in range(dim)])
        if not own:
            record["classified"] = False
            record["why"] = ("it spins the run up" if sub.get("spin_up") else
                             "it enforces %r and gives no equation for it" % sub.get("enforces"))
            record["reads"] = reads
            out_subs.append(record)
            continue

        if stabilization is not None and stabilization.get("background_diffusion"):
            record["stabilization"] = dict(
                stabilization, background_diffusion=_background_diffusion(
                    stabilization["background_diffusion"], known, bound, dim, where))
        if sub.get("pin"):
            record["pin"] = _pin(sub["pin"], own, bound, dim, where)
        if sub.get("interface_dirichlet"):
            record["interface_dirichlet"] = _interface_dirichlet(sub["interface_dirichlet"], own, known, bound, dim, where)
        if sub.get("elliptic_redistancing"):
            record["elliptic_redistancing"] = _elliptic_redistancing(
                sub["elliptic_redistancing"], own, known, bound, dim, where)
        smooth = _regularizations(entry, sub, bound, dim, where)
        cut_fields: Dict[str, Tuple[str, Optional[str]]] = {}
        functions = {fn: (_cut_cell_function(fn, dim, known, cut_fields, where, [n if r == 0 else "%s_%d" % (n, i) for n, r in own.items() for i in range(dim if r else 1)]) if by == CUT_CELLS else
                          (lambda a, *rest, s=smoother, w=width: s(a, w)))
                     for fn, (by, width, smoother, _) in smooth.items() if fn != "inverse"}
        post = _inverse_cutoff(smooth, own, where)
        supplied = [s for s in bound.values() if isinstance(s, sympy.Symbol)]
        coefficients = _coefficients(spec, dim, strict=False, unknowns=own,
                                     fields=fields, preset=preset, functions=functions,
                                     parameters=supplied)
        declared = (set(spec) | set(ranks) | set(introduced) | set(bound)
                    | set(sub.get("lags") or {}))
        used = _used([t for _, t in texts], spec, declared, carried=set(preset))
        values = dict(coefficients)
        values.update(bound)
        space = Space(dim, own, values, fields, supplied, functions)
        residuals: List[sympy.Expr] = []
        for label, text in texts:
            try:
                residuals.extend(parse_equation(text, space))
            except SymbolicError as exc:
                raise SymbolicError(
                    "%s, %s: %s (a field a sub-problem reads must be one of its unknowns "
                    "or declared in its lags)" % (where, label, exc)) from exc
        written = [t for _, t in texts] + [
            (spec[c].get("formula") if isinstance(spec[c], dict) else spec[c]) or ""
            for c in used if c not in preset] + [sub.get("initial_condition") or ""]
        sharp = _written(written, smooth)
        if post is not None:
            regular = [post(r) for r in residuals]
            if regular != residuals:
                sharp.add("inverse")
            residuals = regular
            values = {k: (post(v) if k in spec else v) for k, v in values.items()}
        try:
            record["adr"] = adr_form(residuals, space)
        except SymbolicError as exc:
            raise SymbolicError("%s: %s" % (where, exc)) from exc
        record["unknowns"] = {name: ([name] if rank == 0 else
                                     ["%s_%d" % (name, i) for i in range(dim)])
                              for name, rank in own.items()}
        # the fields the equations use (a coefficient's formula, read through another sub-problem, may mention others)
        text_of_adr = json.dumps(record["adr"], ensure_ascii=False)
        cut_fields = {n: v for n, v in cut_fields.items() if re.search(r"(?<!\w)%s(?!\w)" % re.escape(n), text_of_adr)}
        for name, (of, kind) in cut_fields.items():
            reads[name] = dict({"at": "current_step", "via": "driver", "of": of, "components": [name]},
                               **({"derivative_of": kind} if kind else {}))
        record["reads"] = reads
        # what the coefficients this sub-problem uses mean (density, porosity, ...): a generator finds the porosity by
        # its role, whatever the model calls it
        from ymf.vocabulary import coefficient_roles
        roles = {role: name for role, name in coefficient_roles(doc).items() if name in used}
        if roles:
            record["coefficient_roles"] = roles
        named = _state_coefficient_data(
            {k: v for k, v in values.items() if k in spec and k in used and k not in driven}, space)
        if named:
            # by name too: each one inline over the state, and the
            # sub-problem's ADR form over those names (problem._named_form)
            state = [c for c in spec if c in named]
            form, inline = _named_form([t for _, t in texts], spec, values, state, dim,
                                       own, fields, supplied, functions, preset,
                                       post=post)
            for name, extra in inline.items():
                named[name].update(extra)
            record["coefficients"] = named
            record["named"] = form
        if sub.get("lagged_coefficients"):
            # each name -> when; a state coefficient (named) says it where a kernel reads its dependence
            lagged = {k: canonical("lag_when", v) for k, v in sub["lagged_coefficients"].items()}
            record["lagged_coefficients"] = lagged
            for name, when in lagged.items():
                if name in record.get("coefficients", {}):
                    record["coefficients"][name]["lagged"] = when
        if sub.get("initial_condition"):
            record["initial"] = _initial(sub, own, ranks, values, functions, dim, where)
        if sharp:
            record["regularized"] = {
                fn: dict({"by": by}, **({"width": to_code(width)} if width is not None else {}),
                         **({"of": of} if of else {}), **_cut_note(by, cut_fields))
                for fn, (by, width, _, of) in smooth.items() if fn in sharp}
        if sub.get("enforces"):
            try:
                parse_equation(sub["enforces"], space)
            except SymbolicError as exc:
                raise SymbolicError("%s, enforces: %s" % (where, exc)) from exc
        carried = {(s.get("introduces") or {}).get("approximates"): sub["introduces"]["name"]
                   for s in [sub] if (s.get("introduces") or {}).get("approximates")}
        indicators = {c: u for c, u in uncarried.items() if u in own}
        record["boundary_conditions"] = _conditions(strong, own, carried, space, dim,
                                                    lower, upper, where, indicators,
                                                    order=[s["name"] for s in subproblems], me=sub["name"])
        if "porosity" in record.get("coefficient_roles", {}):
            # the face weight of a Dirichlet condition of a sub-problem that carries the porosity is stated, not left to
            # the solver: omitted (proteus's n (p_bc - p)) unless the spec says included (ymf.boundaries.POROSITY_FACE)
            for entry_bc in record["boundary_conditions"]:
                if entry_bc.get("type") == "dirichlet":
                    entry_bc.setdefault("porosity_face", "omitted")
        out_subs.append(record)

    initial = {}
    for ic in strong.get("initial_conditions") or []:
        name = ic["field"]
        if ic.get("formula") is not None:
            value = parse_expression(ic["formula"], Space(dim, {}, numbers))
        else:
            value = sympy.Float(ic.get("value"))
        if ranks.get(name, 0) == 1 and not isinstance(value, sympy.MatrixBase):
            value = sympy.Matrix([value] * dim)
        if isinstance(value, sympy.MatrixBase):
            initial.update({"%s_%d" % (name, i): to_code(v) for i, v in enumerate(value)})
        else:
            initial[name] = to_code(value)
    return {"discretization": discretization, "dim": dim,
            "domain": dict({"lower": lower, "upper": upper},
                           **({"region": region} if region else {})), "time": time,
            "bound": {k: (v if isinstance(v, str) else to_code(v))
                      for k, v in _describe_bound(entry.get("binds") or {}, entry_bound).items()},
            "initial": initial, "subproblems": out_subs}


#: a phase indicator's value -> the sign of its level set there
_INDICATOR_SIGN = {0.0: -1, 0.5: 0, 1.0: 1}


def _conditions(strong, own, carried, space, dim, lower, upper, where,
                indicators=None, order=(), me=None) -> List[Dict[str, Any]]:
    """The boundary conditions one sub-problem imposes, as plain data.

    Those on its own unknowns, and those on a coefficient its introduced
    unknown carries (atmosphere's χ inflow is VOF's χh inflow). Conditions on
    what it only reads are another sub-problem's.

    ``indicators`` maps a phase indicator no sub-problem carries to the level
    set this one solves (χ := heaviside(φ), with no VOF): a condition on χ is
    then a condition on φ's sign, since heaviside(φ) = 1 says φ > 0 and no
    more. Such an entry has ``variable`` φ, ``sign`` (1, -1, or 0 for χ =
    1/2), ``indicator: {variable: χ, value}`` and no ``value``: a solver that
    imposes a value picks one with that sign. Atmosphere's χ inflow of 1
    (air enters) is CLSVOF's φ inflow, positive. Each entry has ``type``,
    ``variable``, ``region``, ``where`` (boolean code using ``tol``, None for
    the whole boundary; or ``flags``), ``set`` if it came from one, the
    ``components`` it acts on (one, for a Cartesian ``component`` x/y/z), and
    where it holds within its region: ``part`` (boolean code) for a condition
    with a part, ``excluding`` (a list of them) for one without a part whose
    region and variable (on an overlapping component) other conditions claim
    parts of -- it holds on the region less those parts -- and its data: ``value`` (code; per component for a vector,
    except slip's normal component), ``series``, ``trace`` (``{of, via, at}``: another sub-problem's boundary
    values), robin's ``alpha``/``beta``/``g``, or periodic's ``axes``.
    """
    from ymf.normalize import boundary_conditions
    from ymf.symbolic.problem import (_components, _given, _number, _periodic_axes,
                                      _robin_part, _robin_rhs, _series)
    from ymf.symbolic.problem import _selector
    from ymf.conditions import parts as claimed_parts
    regions = {r["name"]: r for r in strong.get("boundary_regions") or []}
    out = []
    try:
        conditions = boundary_conditions(strong)
    except ValueError as exc:
        raise SymbolicError("%s: %s" % (where, exc)) from exc
    claimed = claimed_parts(conditions)
    for bc in conditions:
        variable = bc["variable"]
        if variable in own:
            target, rank = variable, own[variable]
        elif variable in carried:
            target, rank = carried[variable], 0
        elif variable in (indicators or {}):
            entry = _indicator_condition(bc, indicators[variable], regions, strong, space, where)
            _restrict(entry, bc, claimed, space, where)
            out.append(entry)
            continue
        else:
            continue
        here = "%s, boundary condition %s on %s" % (where, bc["type"], bc["region"])
        if (bc.get("trace") or {}).get("via") == me:
            continue                  # its own trace is what it has: the condition is for the sub-problems that read it
        entry: Dict[str, Any] = {"type": bc["type"], "variable": variable,
                                 "region": bc["region"],
                                 **_selector(regions[bc["region"]], strong["domain"], space)}
        _restrict(entry, bc, claimed, space, where)
        if target != variable:
            entry["carried_by"] = target
        for key in ("component", "only", "imposed", "expanded_from", "porosity_face"):
            if bc.get(key) is not None:
                entry[key] = bc[key]
        _kind(entry, bc)
        entry["components"] = ([target] if rank == 0 else
                               ["%s_%d" % (target, i) for i in range(dim)])
        axis = AXES.get(bc.get("component"))
        if axis is not None:
            if rank == 0:
                raise SymbolicError("%s: the %s component of %s, which is a scalar"
                                    % (here, bc["component"], target))
            if axis >= dim:
                raise SymbolicError("%s: a %d-dimensional vector has no %s component"
                                    % (here, dim, bc["component"]))
            entry["components"] = ["%s_%d" % (target, axis)]
        kind = bc["type"]
        if kind == "periodic":
            if lower is None:
                raise SymbolicError("%s: periodic faces are a box's" % (here,))
            if regions[bc["region"]].get("where") is None:
                raise SymbolicError("%s: periodic faces are found by position, so the "
                                    "region needs where:, not tags:" % (here,))
            entry["axes"] = _periodic_axes(regions[bc["region"]]["where"], lower, upper,
                                           space, bc["region"])
            domain = strong["domain"]
            if isinstance(domain, dict) and domain.get("kind") == "piecewise_linear":
                from ymf.symbolic.problem import periodic_faces_match
                periodic_faces_match(domain, entry["axes"], lower, upper, bc["region"])
        elif kind == "robin":
            entry.update(alpha=_robin_part(bc, "alpha", space),
                         beta=_robin_part(bc, "beta", space), g=_robin_rhs(bc, space))
        elif bc.get("trace") is not None:
            entry["trace"] = _trace(bc, target, order, me, here)
        elif bc.get("series") is not None:
            entry["series"] = _series(bc, target, 0 if bc.get("component") else rank)
        elif bc.get("formula") is not None or bc.get("value") is not None:
            value = (parse_expression(bc["formula"], space) if bc.get("formula") is not None
                     else _number(bc["value"]))
            if bc.get("component") or rank == 0:      # a projection is one number
                entry["value"] = to_code(_given(value, space, here))
            else:
                if not isinstance(value, sympy.MatrixBase):
                    value = sympy.Matrix([value] * dim)
                entry["value"] = _components(value, target, rank, space, here)
        out.append(entry)
    return out


def _trace(bc, target, order, me, here) -> Dict[str, Any]:
    """A condition's value that is another sub-problem's trace, as ``{of, via, at}`` (``of`` filled in): the field's
    boundary values as ``via`` holds them, ``at`` the previous step's or, from an earlier sub-problem, this step's.
    The sub-problem ``via`` itself imposes nothing (see :func:`_conditions`)."""
    trace = bc["trace"]
    via = trace["via"]
    if via not in order:
        raise SymbolicError("%s: trace via %s, which is no sub-problem of this discretization (have: %s)"
                            % (here, via, ", ".join(order)))
    if trace["at"] == "current_step" and order.index(via) > order.index(me):
        raise SymbolicError("%s: trace via %s at current_step, but %s is solved after %s in the step; "
                            "say previous_step" % (here, via, via, me))
    return {"of": trace.get("of", bc["variable"]), "via": via, "at": trace["at"]}


def _restrict(entry: Dict[str, Any], bc: Dict[str, Any], claimed, space, where: str) -> None:
    """Where within its region a condition holds: its ``part`` as code, or, for one without a part, the parts of its
    region that conditions on the same variable claim, as ``excluding`` (ymf.conditions)."""
    def code(text):
        from ymf.symbolic.notation import NotationError, Parser
        here = "%s, boundary condition %s on %s, part %r" % (where, bc["type"], bc["region"], text)
        try:
            out = Parser(space).predicate(str(text))
        except NotationError as exc:
            raise SymbolicError("%s: %s" % (here, exc)) from exc
        if out is None:
            raise SymbolicError("%s: that is the whole region; give no part" % (here,))
        return out
    if bc.get("part") is not None:
        entry["part"] = code(bc["part"])
        return
    from ymf.conditions import excluded
    carved = excluded(bc, claimed)
    if carved:
        entry["excluding"] = [code(text) for text in carved]


def _kind(entry: Dict[str, Any], bc: Dict[str, Any]) -> None:
    """The condition's boundary kind (strong, weak, none; ymf.boundaries), and a weak one's penalty and form."""
    from ymf.boundaries import kind_of
    entry["kind"] = kind_of(bc)
    for key in ("penalty", "form"):
        if bc.get(key) is not None:
            entry[key] = float(bc[key]) if key == "penalty" else bc[key]


def _indicator_condition(bc, level_set, regions, strong, space, where) -> Dict[str, Any]:
    """A condition on a phase indicator, as the condition on its level set's
    sign (see :func:`_conditions`)."""
    from ymf.symbolic.problem import _selector
    here = "%s, boundary condition %s on %s" % (where, bc["type"], bc["region"])
    if bc["type"] != "dirichlet" or bc.get("value") is None or bc.get("component"):
        raise SymbolicError(
            "%s: %s is heaviside(%s), and no sub-problem carries it, so the condition is on "
            "%s's sign; only a constant value (0, 1/2 or 1, inflow or dirichlet) says one"
            % (here, bc["variable"], level_set, level_set))
    value = float(bc["value"])
    if value not in _INDICATOR_SIGN:
        raise SymbolicError(
            "%s: %s is heaviside(%s), whose values are 0, 1/2 and 1; %g says no sign of %s"
            % (here, bc["variable"], level_set, value, level_set))
    entry: Dict[str, Any] = {"type": "dirichlet", "variable": level_set, "region": bc["region"],
                             **_selector(regions[bc["region"]], strong["domain"], space)}
    for key in ("only", "imposed", "expanded_from"):
        if bc.get(key) is not None:
            entry[key] = bc[key]
    _kind(entry, bc)
    entry["components"] = [level_set]
    entry["sign"] = _INDICATOR_SIGN[value]
    entry["indicator"] = {"variable": bc["variable"], "value": value}
    return entry


def _bind(binds: Dict[str, Any], outer: Dict[str, Any], dim: int, where: str) -> Dict[str, Any]:
    """Resolve ``binds``: a symbol with only a ``meaning`` stays a symbol the
    solver supplies (h, the element size); one with a formula or value is
    that, in the others."""
    values = dict(outer)
    formulas = {}
    for name, b in binds.items():
        if b.get("value") is not None:
            values[name] = sympy.Float(b["value"])
        elif b.get("formula") is not None:
            formulas[name] = b["formula"]
        else:
            values[name] = sympy.Symbol(name, positive=True)
    for _ in range(len(formulas) + 1):
        for name, text in list(formulas.items()):
            try:
                values[name] = parse_expression(text, Space(dim, {}, values))
            except SymbolicError:
                continue
            del formulas[name]
    if formulas:
        raise SymbolicError("%s: %s could not be resolved" % (where, ", ".join(sorted(formulas))))
    return values


def _describe_bound(binds, values):
    return {name: (b.get("meaning") if b.get("formula") is None and b.get("value") is None
                   else values[name]) for name, b in binds.items()}


def _regularizations(entry, sub, bound, dim, where):
    """{sharp function: (by, width, smoother, of)} for this sub-problem
    (``of``: the unknown whose reciprocal ``inverse`` regularizes, else None)."""
    chosen = dict(entry.get("regularize") or {})
    chosen.update(sub.get("regularize") or {})
    out = {}
    for function, rule in chosen.items():
        smoothers = REGULARIZATIONS.get(function, {})
        if rule["by"] not in smoothers:
            raise SymbolicError("%s: %s is regularized by %r, which ymf does not know (have: %s)"
                                % (where, function, rule["by"], ", ".join(smoothers) or "none"))
        if rule.get("width") is None and rule["by"] != CUT_CELLS:
            raise SymbolicError("%s: regularizing %s needs a width" % (where, function))
        width = (parse_expression(rule["width"], Space(dim, {}, bound)) if rule.get("width") is not None else None)
        out[function] = (rule["by"], width, smoothers[rule["by"]], rule.get("of"))
    return out


def _inverse_cutoff(smooth, own, where):
    """The rewrite ``inverse`` asks for, as a function on expressions, or None.

    Every negative power of the scalar unknown it names (``h^(-1)``,
    ``h^(-7/3)``) becomes the same power of its regularized reciprocal, before
    anything is differentiated, so the derivatives are the regularized
    expression's."""
    if "inverse" not in smooth:
        return None
    _, width, smoother, of = smooth["inverse"]
    if of is None or own.get(of) != 0:
        raise SymbolicError("%s: regularize.inverse.of must name a scalar unknown this "
                            "sub-problem solves for (it names %r; it solves for %s)"
                            % (where, of, ", ".join(own)))
    symbol = sympy.Symbol(of, real=True)
    regular = smoother(symbol, width)

    def rewrite(expr):
        if isinstance(expr, sympy.MatrixBase):
            return expr.applyfunc(rewrite)
        return sympy.sympify(expr).replace(
            lambda p: p.is_Pow and p.base == symbol and p.exp.is_negative is True,
            lambda p: regular ** (-p.exp))
    return rewrite


def _written(texts, smooth) -> set:
    """The regularized sharp functions these texts use."""
    from ymf.symbolic.notation import tokens
    names = set()
    for text in texts:
        names |= {v for k, v, _ in tokens(str(text)) if k == "NAME"}
    return {fn for fn in smooth if fn in names}


def _initial(sub, own, ranks, values, functions, dim, where):
    """An introduced unknown's initial condition: an expression in the model
    unknowns at the start, which the solver reads as known fields."""
    target = sub.get("for") or sub["introduces"]["name"]
    model_fields = {n: r for n, r in ranks.items() if n not in own}
    space = Space(dim, {}, {k: v for k, v in values.items() if not _names_unknown(v, own)},
                  model_fields, functions=functions)
    try:
        value = parse_expression(sub["initial_condition"], space)
    except SymbolicError as exc:
        raise SymbolicError("%s, initial_condition: %s" % (where, exc)) from exc
    return {target: to_code(value),
            "reads": sorted({f.func.__name__ for f in sympy.sympify(value).atoms(
                sympy.core.function.AppliedUndef)})}


def _used(texts: List[str], spec: Dict[str, Any], declared: set, carried=()) -> set:
    """The coefficients the texts name, directly or through other coefficients'
    formulas; not through a ``carried`` one, which is read rather than
    computed. A run of letters that is not a declared name counts for each
    letter, as the notation reads an undeclared ``ρU`` as ``ρ·U``."""
    from ymf.symbolic.notation import _FUNCTIONS, tokens
    functions = set(_FUNCTIONS) | {"norm", "sym", "div", "grad", "lap"}

    def names(text):
        out = set()
        for kind, value, _ in tokens(str(text)):
            # a function's name is not a run of coefficients (sign(φs) is not s·i·g·n)
            if kind == "NAME" and value not in functions:
                out.update([value] if value in declared or len(value) == 1 else value)
        return out & set(spec)

    used, todo = set(), set().union(*[names(t) for t in texts]) if texts else set()
    while todo:
        name = todo.pop()
        used.add(name)
        if name in carried:
            continue
        entry = spec[name]
        formula = entry.get("formula") if isinstance(entry, dict) else entry
        if formula is not None:
            todo |= names(formula) - used
    return used


def _names_unknown(value, own) -> bool:
    entries = list(value) if isinstance(value, sympy.MatrixBase) else [value]
    names = set().union(*[sympy.sympify(e).free_symbols for e in entries])
    return any(s.name in own or s.name.rsplit("_", 1)[0] in own for s in names)
