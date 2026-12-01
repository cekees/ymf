"""How a discretization reduces the model to something computable: its method.

A discretization entry names its ``method`` -- how the infinite-dimensional
problem becomes a finite, computable one -- and each method knows what an
entry needs before it can plan an output:

    mesh      finite elements (or volumes) on a mesh: ``mesh: {cells | h,
              levels}``. The only method implemented; the default, so
              every entry written before ``method`` existed is a mesh one.
    neural    a neural network trained on the equations (PINNs, weak
              adversarial networks): ``neural: {width, depth, points}``.
    particle  a meshless particle method (RKPM, SPH):
              ``particle: {spacing, kernel}``.

``neural`` and ``particle`` are schemas so far: their fields validate and
:func:`Method.missing` names what an entry lacks, but they plan no outputs
until their fields are settled together with a solver that runs them. A
spec using them can be written and reach ``well-posed``, not
``discretized``.

Each method also says which of its fields a study may list (each value one
realization, see ymf.closure), and how a realization reads in an output's
key. Whether a given *solver* can run a method is the solver's question,
not this module's: ``ymf_state`` must not depend on what is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Missing", "Method", "METHODS", "DEFAULT", "method_of", "missing",
           "subproblem_solver"]


@dataclass(frozen=True)
class Missing:
    """Something a discretization entry lacks before it can plan an output:
    ``what`` (a noun phrase, "a mesh") and ``hint`` (how to supply it)."""
    what: str
    hint: str


#: studied by every method that steps in time
_DT = ("dt", ("discretization", "dt"))


def _get(entry: Dict[str, Any], path: Tuple[str, ...]) -> Any:
    for part in path:
        if not isinstance(entry, dict) or part not in entry:
            return None
        entry = entry[part]
    return entry


@dataclass(frozen=True)
class Method:
    """One way of reducing the model to a computable problem."""
    name: str
    #: the entry's mapping that holds this method's parameters
    block: str
    #: (axis, path in the entry) that a study may list, in key order
    studied: Tuple[Tuple[str, Tuple[str, ...]], ...]
    #: values an axis takes when the block is present but the axis is not
    defaults: Dict[str, Any]
    #: what an entry of this method lacks (block-level checks are shared),
    #: given the entry and the domain (or None)
    lacks: Callable[..., List[Missing]]
    #: False: the fields validate, but no output is planned yet
    implemented: bool = True

    def axes(self) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
        return self.studied + (_DT,)

    def missing(self, entry: Dict[str, Any], domain: Any = None) -> List[Missing]:
        """What ``entry`` still lacks before it can plan an output.

        ``domain`` is the strong form's domain, where it decides what a
        mesh needs: a domain that is already a mesh, or a file of one, fixes
        it (see :func:`mesh_from_domain`). Without it, a mesh needs a size.
        """
        out = []
        for other in METHODS.values():
            if other is not self and other.block in entry:
                out.append(Missing(
                    "a %s block that matches its method" % self.block,
                    "%s: belongs to method %s, and this entry's method is %s"
                    % (other.block, other.name, self.name)))
        out += self.lacks(entry, domain)
        if not out and not self.implemented:
            out.append(Missing(
                "an implementation",
                "method %s is a schema only so far: its fields validate, but ymf "
                "plans no outputs for it yet" % (self.name,)))
        return out

    def key_parts(self, realization: Dict[str, Any]) -> List[str]:
        """How a realization reads in an output key, before the digest."""
        if self.name == "mesh" and not ("cells" in realization or "h" in realization):
            # a mesh the domain fixes (a file of one, or a discrete domain):
            # only its levels of refinement are the discretization's
            parts = ["levels=%s" % (realization.get("levels", 1),)]
        elif self.name == "mesh":
            # the key format archives were first written with: cells or h,
            # then levels only when it is not 1
            size = "cells" if "cells" in realization else "h"
            parts = ["%s=%s" % (size, cells_text(realization[size]) if size == "cells" else realization[size])]
            if realization.get("levels", 1) != 1:
                parts.append("levels=%s" % (realization["levels"],))
        else:
            parts = ["%s=%s" % (axis, realization[axis])
                     for axis, _ in self.studied if axis in realization]
        if "dt" in realization:
            parts.append("dt=%s" % (realization["dt"],))
        return parts


#: file formats whose file is a mesh; the others (gmsh_geo) are meshed by h
MESH_FILE_FORMATS = ("2dm", "3dm", "hex", "tetgen", "ymf")


def mesh_from_domain(domain: Any) -> bool:
    """Whether the domain fixes the mesh: a ``discrete`` domain, or a
    ``file`` domain whose file is a mesh rather than a geometry."""
    if not isinstance(domain, dict):
        return False
    return domain.get("kind") == "discrete" or (
        domain.get("kind") == "file" and domain.get("format") in MESH_FILE_FORMATS)


#: the axes of a box, in order: ``cells: {x: 80, y: 40}`` says cells along each
AXES = ("x", "y", "z")


class CellsError(ValueError):
    """A cells-per-axis a spec states that does not make sense."""


def domain_dim(domain: Any) -> Optional[int]:
    """The number of space dimensions of a box domain, or None when this module cannot tell (a domain that is not a
    box: its cells are a mesh's, not a box's). The notation short form is read by its factors."""
    if isinstance(domain, dict):
        return len(domain["lower"]) if domain.get("kind") == "box" and "lower" in domain else None
    if isinstance(domain, str) and "=" in domain:
        import re
        space = re.split(r",\s*t\s*∈", domain.split("=", 1)[1])[0]
        power = re.search(r"\]\s*\^\s*(\d+)\s*$", space.strip())      # [0, 1]^3
        if power:
            return int(power.group(1))
        return space.count("×") + 1 if "[" in space else None
    return None


def cells_per_axis(cells: Any, dim: Optional[int] = None, where: str = "mesh.cells") -> List[int]:
    """The cells along each axis of a box, in axis order: ``cells: 49`` (one count for every axis) and ``cells: {x: 80,
    y: 40}`` (one per axis) are the two ways a spec states them. ``dim`` is the box's dimension (``domain_dim``); a
    single count needs it, a map is checked against it. A list is a *study* (one realization per value): ``cells:
    [10, 20]`` is two meshes, and ``cells: [{x: 80, y: 40}, {x: 160, y: 80}]`` two more; ask for one value's axes.
    Raises :class:`CellsError`."""
    if isinstance(cells, dict):
        unknown = sorted(set(map(str, cells)) - set(AXES))
        if unknown:
            raise CellsError("%s: no axis %s; the axes are %s" % (where, ", ".join(unknown), ", ".join(AXES)))
        stated = [a for a in AXES if a in cells]
        if dim is not None and stated != list(AXES[:dim]):
            raise CellsError("%s: a %dD box has the axes %s, and this gives %s" % (
                where, dim, ", ".join(AXES[:dim]), ", ".join(stated)))
        if dim is None and stated != list(AXES[:len(stated)]):
            raise CellsError("%s: the axes are x, then y, then z, with none skipped; this gives %s" % (
                where, ", ".join(stated)))
        counts = []
        for axis in stated:
            counts.append(_count(cells[axis], "%s.%s" % (where, axis)))
        return counts
    if isinstance(cells, (list, tuple)):
        raise CellsError("%s: a list is a study, and has no axes; give one value" % (where,))
    if dim is None:
        raise CellsError("%s: one count for every axis needs the box's dimension" % (where,))
    return [_count(cells, where)] * dim


def _count(value: Any, where: str) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise CellsError("%s: %r is not a whole number of cells" % (where, value)) from None
    if n < 1 or str(n) != str(value).strip():
        raise CellsError("%s: %r is not a whole number of cells, at least 1" % (where, value))
    return n


def cells_text(cells: Any) -> str:
    """How a cells value reads in an output key: ``49``, or ``80x40`` for one per axis (axis order)."""
    if isinstance(cells, dict):
        return "x".join(str(cells[a]) for a in AXES if a in cells)
    return str(cells)


def check_cells(entry: Dict[str, Any], domain: Any = None) -> None:
    """Every ``mesh.cells`` value of an entry (one, or each of a study) agrees with the box's dimension."""
    mesh = entry.get("mesh")
    cells = mesh.get("cells") if isinstance(mesh, dict) else None
    if cells is None:
        return
    values = cells if isinstance(cells, (list, tuple)) else [cells]
    dim = domain_dim(domain)
    where = "discretization %s mesh.cells" % (entry.get("name", "?"),)
    for value in values:
        cells_per_axis(value, dim, where)


class QuadratureError(ValueError):
    """A quadrature degree a spec states that does not make sense."""


def quadrature_degree(entry: Dict[str, Any]) -> Optional[int]:
    """The quadrature degree an entry states (``quadrature: {degree: 3}``), or None: the solver's own choice."""
    block = entry.get("quadrature")
    if not isinstance(block, dict) or block.get("degree") is None:
        return None
    return int(block["degree"])


def check_quadrature(entry: Dict[str, Any]) -> None:
    """A stated quadrature degree is a positive integer, and belongs to a method that integrates on a mesh."""
    block = entry.get("quadrature")
    if block is None:
        return
    where = "discretization %s quadrature" % (entry.get("name", "?"),)
    degree = block.get("degree") if isinstance(block, dict) else None
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise QuadratureError("%s: give degree: a positive integer (the degree the rule integrates exactly)" % (where,))
    if (entry.get("method") or "mesh") != "mesh":
        raise QuadratureError("%s: only the mesh method integrates by quadrature; this one is %s"
                         % (where, entry.get("method")))


def _mesh_lacks(entry: Dict[str, Any], domain: Any = None) -> List[Missing]:
    mesh = entry.get("mesh")
    if mesh_from_domain(domain):
        if not isinstance(mesh, dict):
            return [Missing("a mesh", "give mesh: {levels: 1}: the domain is the mesh, "
                                      "and levels refines it uniformly")]
        if "cells" in mesh or "h" in mesh:
            return [Missing("a mesh the domain does not fix",
                            "this %s domain is already a mesh; give mesh: {levels: ...} "
                            "only, not cells or h" % (domain.get("kind"),))]
        return []
    if not isinstance(mesh, dict) or not ("cells" in mesh or "h" in mesh):
        return [Missing("a mesh", "give mesh: {h: ...} (or {cells: ...} on a box), "
                                  "or --h (--cells) on the command line")]
    if "cells" in mesh and "h" in mesh:
        return [Missing("one mesh size", "give mesh cells or h, not both: cells "
                                         "is for a box, h for any other region")]
    return []


def _fields_lacking(block: str, required: Tuple[str, ...], meaning: Dict[str, str]):
    def lacks(entry: Dict[str, Any], domain: Any = None) -> List[Missing]:
        given = entry.get(block)
        given = given if isinstance(given, dict) else {}
        return [Missing("%s.%s" % (block, f), "give %s: {%s: ...}: %s" % (block, f, meaning[f]))
                for f in required if f not in given]
    return lacks


METHODS: Dict[str, Method] = {
    "mesh": Method(
        name="mesh", block="mesh",
        studied=(("cells", ("mesh", "cells")), ("h", ("mesh", "h")),
                 ("levels", ("mesh", "levels"))),
        defaults={"levels": 1},
        lacks=_mesh_lacks),
    "neural": Method(
        name="neural", block="neural",
        studied=(("width", ("neural", "width")), ("depth", ("neural", "depth")),
                 ("points", ("neural", "points"))),
        defaults={},
        lacks=_fields_lacking("neural", ("width", "depth", "points"), {
            "width": "neurons per hidden layer",
            "depth": "the number of hidden layers",
            "points": "the number of points the equations are enforced at"}),
        implemented=False),
    "particle": Method(
        name="particle", block="particle",
        studied=(("spacing", ("particle", "spacing")),),
        defaults={},
        lacks=_fields_lacking("particle", ("spacing", "kernel"), {
            "spacing": "the distance between particles",
            "kernel": "the kernel or shape function (e.g. cubic_spline, rk_linear)"}),
        implemented=False),
}

#: the method of an entry that names none: every entry written before
#: ``method`` existed reduces the model on a mesh
DEFAULT = "mesh"


def method_of(entry: Dict[str, Any]) -> Method:
    """The entry's method (``method:``, default mesh)."""
    name = entry.get("method", DEFAULT)
    if name not in METHODS:
        raise ValueError("discretization %r: method %r is not one of %s"
                         % (entry.get("name"), name, ", ".join(METHODS)))
    return METHODS[name]


def missing(entry: Dict[str, Any], domain: Any = None) -> List[Missing]:
    """What ``entry`` lacks before it can plan an output (empty: nothing);
    ``domain`` as in :meth:`Method.missing`."""
    return method_of(entry).missing(entry, domain)


def subproblem_solver(entry: Dict[str, Any], subproblem: Dict[str, Any]) -> Dict[str, Any]:
    """A sub-problem's solver: the entry's ``solver``, refined by its own.

    The entry's solver is the default every sub-problem starts from; a key a
    sub-problem's ``solver:`` gives replaces the entry's for that sub-problem
    alone (``max_iterations: 50`` for the transport solves, say), and
    ``petsc_options`` merge key by key.
    """
    base = dict(entry.get("solver") or {})
    own = dict(subproblem.get("solver") or {})
    options = dict(base.get("petsc_options") or {})
    options.update(own.pop("petsc_options", None) or {})
    base.update(own)
    if options:
        base["petsc_options"] = options
    return base
