"""The YMF archive core: the approximation data model, plus YAML read/write.

This is the module simulation codes depend on. Its **only** third-party
dependency is ``pyyaml`` -- deliberately, so that a solver like Proteus can
write YMF archives without inheriting ``strictyaml``, ``pint`` or ``sympy``
(see ``ymf.schema`` / ``ymf.units``, which are behind the ``ymf[spec]`` and
``ymf[units]`` extras).

The trust boundary
------------------
Validation and writing are different jobs with different dependency
budgets:

- A **front-end** (``ymf.schema`` + ``ymf.units``, plus whatever tooling
  wraps them) validates YMF *input* authored by a human or an LLM. It does
  schema validation, unit coherence, dimensional analysis, standard-name
  checking. It runs once, off the compute path, and may be as slow and as
  thorough as it likes.
- A **solver** reads validated input and writes archive *output*. It
  trusts the input's semantics and does not re-derive them.

So nothing here checks units, dimensional consistency or standard names.
What it *does* check is **structure**: that required keys are present, that
closed-set fields hold legal values, and that declared ``Dimensions`` match
the arrays they claim to describe. Those checks are O(1) per field and
fail loudly, naming the field. Trust, but verify cheaply.

Why not strictyaml here
-----------------------
``strictyaml`` is the right tool for human-authored documents -- schema
validation, comment preservation, exact round-tripping -- and the wrong
tool for machine-written archive metadata. Measured on a realistic archive
document (100 timesteps x 16 ranks x 10 attributes):

======================================  =========
serializer                              time
======================================  =========
``json.dumps``                            0.017 s
``xml.etree`` (what Proteus did before)    0.078 s
``pyyaml`` ``CSafeDumper`` (libyaml)       0.704 s
``pyyaml`` ``safe_dump`` (pure Python)     2.258 s
``strictyaml.as_document``                18.778 s
======================================  =========

That is ~240x the ElementTree code it replaces. This module therefore uses
``pyyaml``, and prefers the libyaml-backed C dumper/loader -- the 3.2x gap
between ``CSafeDumper`` and the pure-Python fallback is large enough to be
worth knowing about, so :func:`require_libyaml` is provided for callers on
a hot path to assert on it rather than silently degrade.

The approximation tree
----------------------
The tree a solver writes is an *approximation*: the name the archive of a
spec gives it (``outputs[key].approximation``), and the name of the
functions that build and check it (:func:`new_approximation`,
:func:`validate_approximation`, ...). ``domain`` is left meaning the region
a problem is posed on, ``model.strong_form.domain`` (see ``ymf.domain``).
The older names (``new_domain``, ``validate_domain``, ...) are aliases of
the new ones, kept for one release. A solver's own ``.ymf`` file still
stores the tree under its ``domain:`` key; that is the file format, and it
changes only with ``ymf_archive_version``. Below, and in parameter names,
"domain" still means this tree.

The domain model
----------------
A *domain* is a plain dict -- no classes, no schema objects, so it costs
nothing to build, gathers across MPI natively, and serializes directly::

    {"times": [{"time": float, "spaces": {name: space, ...}}, ...]}

There is a *mapping* of spaces inside each instant, not one grid, because a
solver writes one mesh per finite-element space: a real Proteus archive
commonly holds both ``Mesh Spatial_Domain`` (the linear base mesh) and
``Mesh_c0p2_Lagrange`` (the quadratic space, on the same elements with more
nodes). 195 of the 814 archives surveyed when this model was designed had
two. A space first archived late is absent from the earlier instants. The
order of the names is the order they were first archived in.

Format 1 nested the other way, ``{"time_collections": [{"name": str, "data":
[step, ...]}, ...]}``; it is still accepted everywhere and
:func:`canonicalize_approximation` upgrades it. See
docs/design/time-outside-space.md.

A space at an instant takes exactly one of two forms:

*uniform* -- a single grid, which is what a serial run or a globally
synchronized parallel write produces::

    {"topology": T, "geometry": G, "attributes": [A, ...]}

*spatial* -- a collection of grids, one per MPI rank, which is what a
subdomain-per-rank write produces::

    {"spatial_collection": [grid, ...]}

and the pieces are::

    grid = {"name": str?, "topology": T, "geometry": G, "attributes": [A, ...]}
    T    = {"type": str, "number_of_elements": int,
            "nodes_per_element": int?, "data_item": D}
    G    = {"type": str, "data_item": D}
    A    = {"name": str, "attribute_type": str, "center": str, "data_item": D}
    D    = {"format": str, "data_type": str, "precision": int,
            "dimensions": [int, ...], "data": str}      # Format="HDF"
         | {"format": "XML", ..., "include": str}       # text sidecar file
         | {"format": "XML", ..., "values": [num, ...]} # inline, row-major

Inline ``Values`` make an archive self-contained -- no HDF5 file, no
sidecar -- which suits small problems and solvers that avoid an HDF5
dependency. ``ymf2xmf`` writes them as the DataItem's text, as XDMF does.

Build these with the constructor helpers below (:func:`data_item`,
:func:`attribute`, :func:`topology`, :func:`geometry`, :func:`grid`,
:func:`new_approximation`, :func:`add_uniform_step`, :func:`add_spatial_step`)
rather than by hand -- they apply defaults consistently, which is what
makes :func:`canonicalize_approximation` able to state a complete list of
defaultable fields instead of guessing.

``ymf.xdmf`` converts a domain built here into an ``.xmf`` file that
ParaView and VisIt read natively. Nothing in this module knows about XML.
"""

from __future__ import annotations

import re
import os
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

try:  # pragma: no cover - depends on how pyyaml was built
    from yaml import CSafeDumper as _YamlDumper, CSafeLoader as _YamlLoader

    HAVE_LIBYAML = True
except ImportError:  # pragma: no cover
    from yaml import SafeDumper as _YamlDumper, SafeLoader as _YamlLoader

    HAVE_LIBYAML = False


__all__ = [
    "append_step",
    "YmfArchiveError",
    "HAVE_LIBYAML",
    "require_libyaml",
    "KNOWN_TOPOLOGY_TYPES",
    "ATTRIBUTE_TYPES",
    "CENTERINGS",
    "DATA_TYPES",
    "DATA_ITEM_FORMATS",
    "GEOMETRY_TYPES",
    "FACET_VIEWS",
    "QUADRATIC_EDGES",
    "geometry_order",
    "nodes_per_cell",
    "data_item",
    "data_item_for",
    "attribute",
    "topology",
    "geometry",
    "grid",
    "facets",
    "provenance",
    "check_facet_tags",
    "new_approximation",
    "add_instant",
    "uniform_grid",
    "spatial_grid",
    "space_names",
    "series",
    "time_collections",
    "transpose_collections",
    "add_collection",
    "add_uniform_step",
    "add_spatial_step",
    "canonicalize_approximation",
    "fold_archive_keys",
    "validate_approximation",
    "check_dimensions",
    "write_ymf",
    "is_archive_text",
    "read_document",
    "write_document",
    "check_version",
    "package_version",
    "load_array",
    "inline_approximation",
    "approximation_arrays",
    "rebase_approximation",
    "select_approximation",
    "step_indices",
    "read_ymf",
    "dump_grid",
    "load_grid",
    "ARCHIVE_FORMAT_VERSION",
    # the names before 2026-11, kept for one release (see the module docstring)
    "new_domain",
    "validate_domain",
    "canonicalize_domain",
    "select_domain",
    "rebase_domain",
    "inline_domain",
    "domain_arrays",
]


class YmfArchiveError(ValueError):
    """A YMF archive document is structurally invalid.

    Raised by :func:`validate_approximation` and :func:`check_dimensions`. The
    message always names the offending path within the document (e.g.
    ``TimeCollections[0].Data[3].Attributes[1].Center``) so a failure points at
    the field that caused it rather than at the serializer.
    """


#: Bumped when the on-disk archive layout changes incompatibly. Written
#: into every document by :func:`write_ymf` and checked by :func:`read_ymf`,
#: so a version mismatch produces a clear error instead of a confusing
#: parse failure somewhere downstream.
ARCHIVE_FORMAT_VERSION = 2

#: Document formats :func:`read_ymf` accepts. Format 1 nests time inside
#: space (``time_collections``, one per space); format 2 nests space inside
#: time (``times``, each instant holding its ``spaces``). A format 1
#: document is upgraded in memory on read and never written; see
#: docs/design/time-outside-space.md.
_READABLE_FORMAT_VERSIONS = (1, 2)

#: Separators framing an appended step. The end marker is YAML's explicit
#: document-end token, and it is what lets a reader tell a complete record
#: from a truncated one -- see :func:`append_step`.
_STEP_START = "---\n"
_STEP_END = "...\n"

#: XDMF 2.0 topology types. Closed on purpose: getting one of these wrong
#: yields an ``.xmf`` that a viewer rejects (or worse, silently misdraws),
#: and the set a solver can legitimately emit is knowable. Structured-mesh
#: types are included because XDMF defines them, even though the current
#: Proteus writers only emit unstructured ones.
KNOWN_TOPOLOGY_TYPES = frozenset(
    {
        # unstructured, linear
        "Polyvertex",
        "Polyline",
        "Polygon",
        "Triangle",
        "Quadrilateral",
        "Tetrahedron",
        "Pyramid",
        "Wedge",
        "Hexahedron",
        # unstructured, quadratic
        "Edge_3",
        "Tri_6",
        "Triangle_6",
        "Quad_8",
        "Quadrilateral_8",
        "Tet_10",
        "Tetrahedron_10",
        "Pyramid_13",
        "Wedge_15",
        "Hex_20",
        "Hexahedron_20",
        # heterogeneous
        "Mixed",
        # structured
        "2DSMesh",
        "2DRectMesh",
        "2DCoRectMesh",
        "3DSMesh",
        "3DRectMesh",
        "3DCoRectMesh",
    }
)

#: Legal ``AttributeType`` values -- the rank of a field.
ATTRIBUTE_TYPES = frozenset({"Scalar", "Vector", "Tensor", "Tensor6", "Matrix", "GlobalID"})

#: Legal ``Center`` values -- what mesh entity a field is attached to.
CENTERINGS = frozenset({"Node", "Cell", "Face", "Edge", "Grid"})

#: Legal ``DataType`` values for a DataItem.
DATA_TYPES = frozenset({"Float", "Int", "UInt", "Char", "UChar"})

#: Legal ``Format`` values. ``HDF`` references an HDF5 dataset; ``XML``
#: means the values live in a text sidecar file pulled in by reference;
#: ``Binary`` references a raw binary file.
DATA_ITEM_FORMATS = frozenset({"HDF", "XML", "Binary"})

#: Legal ``Geometry`` types.
GEOMETRY_TYPES = frozenset({"XYZ", "XY", "X_Y_Z", "X_Y", "VXVYVZ", "ORIGIN_DXDYDZ", "ORIGIN_DXDY"})

#: Where a grid's facet list sits: ``"global"``, a mesh as a whole, whose
#: tags are 0 (untagged) or a condition (>0); or ``"subdomain"``, one rank's
#: piece, whose tags may also be -1 for a face on the interface between
#: ranks. -1 is a partitioner's product, so a global mesh never stores it.
FACET_VIEWS = frozenset({"global", "subdomain"})

#: Vertices of each unstructured cell type with a fixed node count.
_VERTICES = {
    "Edge_3": 2,
    "Triangle": 3, "Tri_6": 3, "Triangle_6": 3,
    "Quadrilateral": 4, "Quad_8": 4, "Quadrilateral_8": 4,
    "Tetrahedron": 4, "Tet_10": 4, "Tetrahedron_10": 4,
    "Pyramid": 5, "Pyramid_13": 5,
    "Wedge": 6, "Wedge_15": 6,
    "Hexahedron": 8, "Hex_20": 8, "Hexahedron_20": 8,
}

#: The node order of the quadratic cell types. The vertices come first, in
#: the linear type's order; then one node on each edge, node
#: ``n_vertices + k`` sitting on the edge between the two vertices
#: ``QUADRATIC_EDGES[type][k]``. This is VTK's order, which is what a
#: viewer draws, since ParaView's XDMF readers pass connectivity through
#: unpermuted. Mesh generators do not all agree with it -- one widely used
#: generator numbers the last two edge nodes of a 10-node tetrahedron the
#: other way round, (2,3) before (1,3) -- so a writer whose source orders
#: edge nodes differently permutes them first; see
#: :func:`ymf.mesh.edge_node_permutation`.
QUADRATIC_EDGES = {
    "Edge_3": ((0, 1),),
    "Tri_6": ((0, 1), (1, 2), (2, 0)),
    "Quad_8": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "Tet_10": ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    "Pyramid_13": ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)),
    "Wedge_15": ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
    "Hex_20": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
               (0, 4), (1, 5), (2, 6), (3, 7)),
}
for _long, _short in (("Triangle_6", "Tri_6"), ("Quadrilateral_8", "Quad_8"),
                      ("Tetrahedron_10", "Tet_10"), ("Hexahedron_20", "Hex_20")):
    QUADRATIC_EDGES[_long] = QUADRATIC_EDGES[_short]
del _long, _short

#: The facet types a cell type's facet list may hold. A 1D cell's facets are
#: points, a 2D cell's are edges and a 3D cell's are faces, of the cell's
#: own geometry order; a wedge or pyramid has faces of two shapes, so its
#: facet list may be ``Mixed``.
_FACET_TYPES = {
    "Polyline": {"Polyvertex"}, "Edge_3": {"Polyvertex"},
    "Triangle": {"Polyline"}, "Quadrilateral": {"Polyline"}, "Polygon": {"Polyline"},
    "Tri_6": {"Edge_3"}, "Triangle_6": {"Edge_3"},
    "Quad_8": {"Edge_3"}, "Quadrilateral_8": {"Edge_3"},
    "Tetrahedron": {"Triangle"}, "Hexahedron": {"Quadrilateral"},
    "Wedge": {"Triangle", "Quadrilateral", "Mixed"},
    "Pyramid": {"Triangle", "Quadrilateral", "Mixed"},
    "Tet_10": {"Tri_6", "Triangle_6"}, "Tetrahedron_10": {"Tri_6", "Triangle_6"},
    "Hex_20": {"Quad_8", "Quadrilateral_8"}, "Hexahedron_20": {"Quad_8", "Quadrilateral_8"},
    "Wedge_15": {"Tri_6", "Triangle_6", "Quad_8", "Quadrilateral_8", "Mixed"},
    "Pyramid_13": {"Tri_6", "Triangle_6", "Quad_8", "Quadrilateral_8", "Mixed"},
}

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def geometry_order(topology_type: str) -> Optional[int]:
    """The geometry order a topology type carries: 1 linear, 2 quadratic.

    The order is the type's, never a separate field, so the two cannot
    disagree: a ``Tet_10`` grid is a quadratic tetrahedral mesh. ``Mixed``
    has no single order and gives ``None``.
    """
    if topology_type not in KNOWN_TOPOLOGY_TYPES:
        raise YmfArchiveError(
            f"{topology_type!r} is not a known topology type. "
            f"Known types: {sorted(KNOWN_TOPOLOGY_TYPES)}")
    if topology_type == "Mixed":
        return None
    return 2 if topology_type in QUADRATIC_EDGES else 1


def nodes_per_cell(topology_type: str) -> Optional[int]:
    """The node count a cell of this type has, or ``None`` where the type does
    not fix it: ``Polyvertex``, ``Polyline`` and ``Polygon`` (which say so in
    ``nodes_per_element``), ``Mixed`` and the structured types."""
    if topology_type not in _VERTICES:
        return None
    return _VERTICES[topology_type] + len(QUADRATIC_EDGES.get(topology_type, ()))


# XDMF's own documented default for DataItem/@Precision. Faithful to the
# format rather than to what a solver usually writes -- use data_item_for()
# to infer the right value from an actual array instead of relying on this.
_DEFAULT_PRECISION = 4
_DEFAULT_TIME_COLLECTION_NAME = "TimeCollection"


def require_libyaml() -> None:
    """Raise unless ``pyyaml`` was built with its libyaml C extension.

    The pure-Python fallback is ~3.2x slower to dump and load. That is
    tolerable for a one-off read but not for a solver writing an archive
    every timestep, so a caller on that path should assert on it at
    startup rather than discover it as unexplained slowness later.
    """
    if not HAVE_LIBYAML:
        raise YmfArchiveError(
            "pyyaml is installed without its libyaml C extension, which makes "
            "YMF archive read/write about 3.2x slower. Install a pyyaml built "
            "with libyaml (the conda-forge and manylinux wheels both are), or "
            "call write_ymf/read_ymf without require_libyaml() to accept the "
            "slower pure-Python path."
        )


# ---------------------------------------------------------------------------
# constructors
#
# These exist so that defaults are applied in exactly one place. That is
# what lets canonicalize_approximation() enumerate every defaultable field rather
# than covering only the ones that happened to surface in a test.
# ---------------------------------------------------------------------------


def data_item(
    dimensions: Sequence[int],
    data: Optional[str] = None,
    *,
    include: Optional[str] = None,
    values: Optional[Sequence[Any]] = None,
    data_type: str = "Float",
    precision: int = _DEFAULT_PRECISION,
    fmt: Optional[str] = None,
) -> Dict[str, Any]:
    """Describe where an array lives.

    Parameters
    ----------
    dimensions:
        The array's shape, as a sequence of ints.
    data:
        An HDF5 reference of the form ``"file.h5:/dataset_name"``. Give
        this for ``Format="HDF"`` (the default).
    include:
        Path to a text sidecar file holding the values. Give this instead
        of ``data`` for ``Format="XML"``, the no-HDF5 fallback.
    values:
        The values themselves, flattened in row-major order, for an inline
        ``Format="XML"`` DataItem: the archive then needs no other file.
        Exactly one of ``data`` / ``include`` / ``values`` must be given.
    data_type:
        One of :data:`DATA_TYPES`.
    precision:
        Bytes per value. Defaults to XDMF's own default of 4, which is
        very often *not* what you want -- ``float64`` needs 8. Prefer
        :func:`data_item_for`, which reads it off the array.
    fmt:
        One of :data:`DATA_ITEM_FORMATS`. Inferred from which of
        ``data``/``include``/``values`` was given, so it rarely needs passing.
    """
    if sum(x is not None for x in (data, include, values)) != 1:
        raise YmfArchiveError(
            "data_item() needs exactly one of data= (an HDF5 reference like "
            "'out.h5:/u_t3'), include= (a path to a text sidecar file) or "
            "values= (the values inline); "
            f"got data={data!r}, include={include!r}, "
            f"values={'<%d values>' % len(values) if values is not None else None}"
        )
    if fmt is None:
        fmt = "HDF" if data is not None else "XML"
    item: Dict[str, Any] = {
        "format": fmt,
        "data_type": data_type,
        "precision": int(precision),
        "dimensions": _FlowList(int(d) for d in dimensions),
    }
    if data is not None:
        item["data"] = str(data)
    elif include is not None:
        item["include"] = str(include)
    else:
        item["values"] = _inline_values(values, data_type, "data_item()")
        check_dimensions(item, [len(item["values"])], where="data_item()")
    return item


class _FlowList(list):
    """A list written as one ``[a, b, c]`` line rather than one per item.

    ``Dimensions`` and inline ``Values`` use it, so a shape reads
    ``[8, 3]`` and an array costs one (wrapped) line rather than a line
    per number. It is a plain list in every other respect.
    """


#: DataTypes whose values are integers.
_INTEGER_DATA_TYPES = frozenset({"Int", "UInt", "Char", "UChar"})


def _flatten(values: Any) -> List[Any]:
    """Flatten nested sequences (or anything with ``.tolist()``) row-major."""
    if hasattr(values, "tolist"):  # numpy arrays, without importing numpy
        values = values.tolist()
    if not isinstance(values, (list, tuple)):
        return [values]
    flat: List[Any] = []
    for v in values:
        flat.extend(_flatten(v) if isinstance(v, (list, tuple)) else [v])
    return flat


def _inline_values(values: Any, data_type: str, where: str) -> "_FlowList":
    """Inline values as a flat list of numbers of the declared type."""
    integral = data_type in _INTEGER_DATA_TYPES
    result = _FlowList()
    for i, v in enumerate(_flatten(values)):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise YmfArchiveError(
                f"{where}.values[{i}]: {v!r} is not a number")
        if integral:
            if v != int(v):
                raise YmfArchiveError(
                    f"{where}.values[{i}]: {v!r} is not an integer, but the "
                    f"DataType is {data_type}")
            v = int(v)
        else:
            v = float(v)
        result.append(v)
    return result


#: numpy dtype kind -> XDMF DataType. Covers the kinds that can appear in a
#: mesh or field array; anything else is rejected rather than guessed at.
_DTYPE_KIND_TO_DATA_TYPE = {"f": "Float", "i": "Int", "u": "UInt", "b": "UChar"}


def data_item_for(
    array: Any,
    data: Optional[str] = None,
    *,
    include: Optional[str] = None,
    inline: bool = False,
    dimensions: Optional[Sequence[int]] = None,
    check: bool = True,
) -> Dict[str, Any]:
    """Build a DataItem by reading shape and dtype off ``array``.

    With ``inline=True`` the values are copied into the DataItem itself
    (``Format="XML"``, ``Values``) instead of being referenced, so the
    archive needs no HDF5 file or sidecar.

    Prefer this over :func:`data_item` whenever the array is in hand. It
    removes the three fields a caller can most easily get wrong --
    ``Dimensions``, ``DataType`` and ``Precision`` -- by deriving all three
    from the array itself, so a ``float64`` field cannot be described as
    4-byte, and a connectivity array cannot claim the wrong element count.

    ``array`` needs a numpy-style ``.shape`` and ``.dtype``; numpy is not
    imported here, so anything with those attributes works.

    Pass ``dimensions`` only to declare a deliberately different shape from
    the array's own -- flattening an ``(N, k)`` connectivity array to
    ``[N*k]`` is the normal case. It is still checked for consistency, so a
    genuine mismatch is rejected.

    Pass ``check=False`` when ``array`` is deliberately *not* the whole of
    what the DataItem describes, and is present only to supply the dtype.
    That is the case for a collective parallel write: the DataItem covers
    the assembled global array while this caller holds one rank's slice, so
    the declared dimensions are larger than the array by design and
    checking them would reject a correct write.
    """
    try:
        shape, dtype = array.shape, array.dtype
    except AttributeError as exc:  # pragma: no cover - defensive
        raise YmfArchiveError(
            "data_item_for() needs an array with .shape and .dtype; got "
            f"{type(array).__name__}. Use data_item() to state Dimensions, "
            "DataType and Precision explicitly."
        ) from exc

    kind = dtype.kind
    if kind not in _DTYPE_KIND_TO_DATA_TYPE:
        raise YmfArchiveError(
            f"data_item_for(): dtype {dtype!r} (kind {kind!r}) has no XDMF "
            f"DataType equivalent. Supported kinds: "
            f"{sorted(_DTYPE_KIND_TO_DATA_TYPE)}"
        )

    if inline and (data is not None or include is not None):
        raise YmfArchiveError(
            "data_item_for(): inline=True copies the values in, so it takes "
            "no data= or include= reference")
    item = data_item(
        list(shape) if dimensions is None else dimensions,
        data,
        include=include,
        values=array if inline else None,
        data_type=_DTYPE_KIND_TO_DATA_TYPE[kind],
        precision=dtype.itemsize,
    )
    if dimensions is not None and check:
        check_dimensions(item, shape, where="data_item_for()")
    return item


def attribute(
    name: str,
    item: Dict[str, Any],
    *,
    center: str = "Node",
    attribute_type: str = "Scalar",
) -> Dict[str, Any]:
    """Describe one field defined over a grid.

    ``center`` and ``attribute_type`` are the XDMF ``Center`` and
    ``AttributeType``; both are validated against closed sets, so a
    malformed field is not representable.
    """
    return {
        "name": str(name),
        "attribute_type": attribute_type,
        "center": center,
        "data_item": item,
    }


def topology(
    topology_type: str,
    n_elements: int,
    item: Dict[str, Any],
    *,
    nodes_per_element: Optional[int] = None,
) -> Dict[str, Any]:
    """Describe a grid's element connectivity.

    ``nodes_per_element`` is only meaningful for the types that don't imply
    it -- ``Polyvertex`` and ``Polyline`` -- and is omitted otherwise.
    """
    topo: Dict[str, Any] = {
        "type": topology_type,
        "number_of_elements": int(n_elements),
        "data_item": item,
    }
    if nodes_per_element is not None:
        topo["nodes_per_element"] = int(nodes_per_element)
    return topo


def geometry(item: Dict[str, Any], *, geometry_type: str = "XYZ") -> Dict[str, Any]:
    """Describe a grid's node coordinates."""
    return {"type": geometry_type, "data_item": item}


def facets(
    topo: Dict[str, Any],
    tags: Dict[str, Any],
    *,
    view: str = "global",
) -> Dict[str, Any]:
    """Describe a grid's tagged facets: boundary faces (or edges, in 2D) and
    an integer tag on each.

    ``topo`` is a :func:`topology` of the facets, as tuples of the grid's
    node numbers (a triangle's facets are ``Polyline`` with
    ``nodes_per_element=2``, a ``Tet_10``'s are ``Tri_6``); ``tags`` is a
    data item of one integer per facet: 0 untagged, >0 a condition. The
    names of conditions belong to the specification, not to the mesh.
    ``view`` is ``"global"`` for a whole mesh, or ``"subdomain"`` for one
    rank's piece, where -1 marks a face on the interface between ranks
    (:data:`FACET_VIEWS`). A face per facet, not a tag per node: a node at
    a corner belongs to two faces that may carry different conditions.
    """
    return {"topology": topo, "tags": {"data_item": tags}, "view": view}


#: The method name of :func:`ymf.mesh.fingerprint`'s digest, recorded beside
#: it so that a later definition can be told apart from this one.
FINGERPRINT_METHOD = "ymf-mesh-1"


def provenance(
    tool: str,
    *,
    version: Optional[str] = None,
    files: Iterable[Dict[str, str]] = (),
    extra: Optional[Dict[str, Any]] = None,
    fingerprint: Optional[str] = None,
) -> Dict[str, Any]:
    """Describe where a grid came from: the tool that made it, its version,
    the files it was made from with their SHA-256 checksums, and the mesh's
    own fingerprint.

    ``files`` is a list of ``{"name": ..., "sha256": ...}``;
    :func:`ymf.mesh.file_provenance` computes the checksums from paths. The
    tool is free text -- the archive names no tools -- and ``extra`` is a
    mapping the writer may fill with anything else it wants kept.
    ``fingerprint`` is :func:`ymf.mesh.fingerprint` of the mesh in its input
    order (a SHA-256 hex digest), recorded as ``{method, sha256}``; a reader
    recomputes it to check it holds the mesh it expects before reading data
    on it.
    """
    block: Dict[str, Any] = {"tool": str(tool)}
    if version is not None:
        block["version"] = str(version)
    block["files"] = [dict(f) for f in files]
    if fingerprint is not None:
        block["fingerprint"] = {"method": FINGERPRINT_METHOD, "sha256": str(fingerprint).lower()}
    if extra:
        block["extra"] = dict(extra)
    return block


def _mesh_keys(facet_list: Optional[Dict[str, Any]],
               source: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    keys: Dict[str, Any] = {}
    if facet_list is not None:
        keys["facets"] = facet_list
    if source is not None:
        keys["provenance"] = source
    return keys


def grid(
    topo: Dict[str, Any],
    geom: Dict[str, Any],
    attributes: Optional[Iterable[Dict[str, Any]]] = None,
    *,
    name: Optional[str] = None,
    facets: Optional[Dict[str, Any]] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble one uniform grid: connectivity, coordinates, and fields.

    A mesh may also carry its tagged ``facets`` (:func:`facets`) and its
    ``provenance`` (:func:`provenance`).
    """
    g: Dict[str, Any] = {"topology": topo, "geometry": geom}
    if name is not None:
        g["name"] = str(name)
    g["attributes"] = list(attributes) if attributes is not None else []
    g.update(_mesh_keys(facets, provenance))
    return g


def new_approximation(name: Optional[str] = None) -> Dict[str, Any]:
    """Create an empty domain.

    The domain is ``{"times": []}``: add instants with :func:`add_instant`.
    ``name`` is the format 1 spelling, which started a domain with one named
    time collection; given, it still does, and :func:`add_uniform_step` and
    friends then keep building format 1 (which :func:`canonicalize_approximation`
    upgrades). New code should not pass it.
    """
    if name is None:
        return {"times": []}
    return {"time_collections": [{"name": str(name), "data": []}]}


def uniform_grid(
    topo: Dict[str, Any],
    geom: Dict[str, Any],
    attributes: Optional[Iterable[Dict[str, Any]]] = None,
    *,
    facets: Optional[Dict[str, Any]] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The value of a space at an instant, as one grid: ``{topology, geometry, attributes}``,
    and for a mesh optionally its ``facets`` and ``provenance`` (see :func:`grid`)."""
    space = {"topology": topo, "geometry": geom,
             "attributes": list(attributes) if attributes is not None else []}
    space.update(_mesh_keys(facets, provenance))
    return space


def spatial_grid(grids: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """The value of a space at an instant, as one grid per subdomain."""
    return {"spatial_collection": list(grids)}


def add_instant(
    domain: Dict[str, Any], time: float, spaces: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """Append one instant holding ``spaces`` (name -> :func:`uniform_grid` or
    :func:`spatial_grid`). Returns the new instant.

    The order of ``spaces`` is the order the archive records its spaces in,
    which a hot start depends on.
    """
    if "time_collections" in domain:
        raise YmfArchiveError(
            "domain is in format 1 (time_collections); add_instant needs a "
            "format 2 domain, from new_approximation() with no name")
    instant = {"time": float(time), "spaces": dict(spaces)}
    times = domain.setdefault("times", [])
    if times and times[-1]["time"] == instant["time"]:
        # a hot start reaching a time the archive holds replaces that instant
        times[-1] = instant
        _record_replaced(domain, instant["time"])
    else:
        times.append(instant)
    return instant


def _record_replaced(domain: Dict[str, Any], time: float, count: int = 1) -> None:
    """Note in ``domain["replaced_instants"]`` that ``count`` instants at ``time`` were replaced."""
    records = domain.setdefault("replaced_instants", [])
    for record in records:
        if record["time"] == time:
            record["count"] += count
            return
    records.append({"time": float(time), "count": int(count)})


def add_collection(domain: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Format 1 spelling: append a new named time collection. Returns it.

    On a format 2 domain this does nothing, and returns ``None``: a space
    exists once an instant holds it, so there is nothing to declare.
    """
    if "times" in domain:
        return None
    collections = domain.setdefault("time_collections", [])
    if any(c.get("name") == name for c in collections):
        raise YmfArchiveError(
            f"domain already has a time collection named {name!r}; collection "
            "names are how a reader tells the meshes apart, so they must be unique"
        )
    collection: Dict[str, Any] = {"name": str(name), "data": []}
    collections.append(collection)
    return collection


def _resolve_collection(domain: Dict[str, Any], collection: Any) -> Dict[str, Any]:
    """Find a collection by index or by name, with a legible failure."""
    collections = domain.get("time_collections")
    if not collections:
        raise YmfArchiveError(
            "domain has no time collections; build it with new_approximation(name)"
        )
    if isinstance(collection, int):
        try:
            return collections[collection]
        except IndexError:
            raise YmfArchiveError(
                f"domain has {len(collections)} time collection(s); no index "
                f"{collection}"
            ) from None
    for c in collections:
        if c.get("name") == collection:
            return c
    names = [c.get("name") for c in collections]
    raise YmfArchiveError(
        f"domain has no time collection named {collection!r}; it has {names}"
    )


def _add_to_space(domain: Dict[str, Any], time: float, collection: Any,
                  grid_like: Dict[str, Any]) -> Dict[str, Any]:
    """Set ``collection``'s value at ``time`` in a format 2 domain.

    Joins the last instant if it is at that time and lacks the space, else
    starts one, which is how a writer that goes space by space within a
    step builds the instant. Returns the instant.
    """
    if collection is None:
        collection = _DEFAULT_TIME_COLLECTION_NAME
    elif isinstance(collection, int):
        names = space_names(domain)
        if not -len(names) <= collection < len(names):
            raise YmfArchiveError(
                "domain has %d space(s); no index %d. On a format 2 domain "
                "a space is named." % (len(names), collection))
        collection = names[collection]
    t = float(time)
    times = domain.setdefault("times", [])
    # A writer fills an instant space by space, so the instant to join is the
    # last one; a space already present there means this is a new instant.
    if times and times[-1]["time"] == t and collection not in times[-1]["spaces"]:
        times[-1]["spaces"][collection] = grid_like
        return times[-1]
    # the space is already there at that time: this instant replaces the old
    return add_instant(domain, t, {collection: grid_like})


def add_uniform_step(
    domain: Dict[str, Any],
    time: float,
    topo: Dict[str, Any],
    geom: Dict[str, Any],
    attributes: Optional[Iterable[Dict[str, Any]]] = None,
    *,
    collection: Any = None,
) -> Dict[str, Any]:
    """Append a timestep holding a single grid. Returns the new step.

    ``collection`` selects which time collection to append to, by index or
    by name; it defaults to the first, which is the only one in a
    single-mesh archive. On a format 2 domain it names the space, and the
    step joins the instant at ``time``.
    """
    grid_like = uniform_grid(topo, geom, attributes)
    if "times" in domain:
        _add_to_space(domain, time, collection, grid_like)
        return grid_like
    step: Dict[str, Any] = {"time": float(time), **grid_like}
    _resolve_collection(domain, 0 if collection is None else collection)["data"].append(step)
    return step


def add_spatial_step(
    domain: Dict[str, Any],
    time: float,
    grids: Iterable[Dict[str, Any]],
    *,
    collection: Any = None,
) -> Dict[str, Any]:
    """Append a timestep holding one grid per subdomain. Returns the new step."""
    grid_like = spatial_grid(grids)
    if "times" in domain:
        _add_to_space(domain, time, collection, grid_like)
        return grid_like
    step = {"time": float(time), **grid_like}
    _resolve_collection(domain, 0 if collection is None else collection)["data"].append(step)
    return step


def space_names(domain: Dict[str, Any]) -> List[str]:
    """The spaces of a format 2 domain, in the order they first appear."""
    names: List[str] = []
    seen = set()
    for instant in domain.get("times", []):
        for name in instant["spaces"]:
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def series(domain: Dict[str, Any], name: str) -> List[Tuple[float, Dict[str, Any]]]:
    """``[(time, grid), ...]`` for one space, in instant order.

    The grid is the space's own dict (not a copy), so editing it edits the
    domain.
    """
    return [(i["time"], i["spaces"][name])
            for i in domain.get("times", []) if name in i["spaces"]]


def time_collections(domain: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The format 1 view of a format 2 domain: ``[{name, data: [step, ...]}]``.

    For code that thinks one space at a time. A copy of the structure; the
    grids inside are shared. A domain still in format 1 is returned as it is.
    """
    if "times" not in domain and "time_collections" in domain:
        return domain["time_collections"]
    return [{"name": name,
             "data": [{"time": t, **grid_like} for t, grid_like in series(domain, name)]}
            for name in space_names(domain)]


class _Joiner:
    """Builds instants out of per-space steps, joining on exact time.

    A step is keyed by ``(time, occurrence)``, where ``occurrence`` counts
    the earlier steps of the same space at that same time, so a time that
    legitimately recurs pairs up correctly. Times are compared exactly:
    they are written with ``repr(float)`` and YAML returns them unchanged,
    and a tolerance would merge instants that are really distinct.
    """

    def __init__(self) -> None:
        self.times: List[Dict[str, Any]] = []
        self._by_key: Dict[Tuple[float, int], Dict[str, Any]] = {}
        self._seen: Dict[Tuple[str, float], int] = {}

    def add(self, space: str, step: Dict[str, Any]) -> None:
        t = float(step["time"])
        occurrence = self._seen.get((space, t), 0)
        self._seen[(space, t)] = occurrence + 1
        instant = self._by_key.get((t, occurrence))
        if instant is None:
            instant = {"time": t, "spaces": {}}
            self._by_key[(t, occurrence)] = instant
            self.times.append(instant)
        instant["spaces"][space] = {k: v for k, v in step.items() if k != "time"}


def transpose_collections(collections: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Turn format 1 time collections into format 2 instants.

    Instants are ordered by time when every collection's own steps are in
    non-decreasing time order (a space first archived late then lands among
    the instants it belongs to, and equal times keep first-appearance order);
    otherwise by first appearance, walking step 0 of every collection, then
    step 1, and so on. Equal-length series zip either way. A space missing at
    an instant is omitted from it. Collections keep their list order inside
    each instant.
    """
    collections = [c for c in collections]
    joiner = _Joiner()
    longest = max((len(c.get("data", [])) for c in collections), default=0)
    for i in range(longest):
        for c in collections:
            data = c.get("data", [])
            if i < len(data):
                joiner.add(c.get("name", _DEFAULT_TIME_COLLECTION_NAME), data[i])
    order = [c.get("name", _DEFAULT_TIME_COLLECTION_NAME) for c in collections]
    for instant in joiner.times:
        instant["spaces"] = {n: instant["spaces"][n] for n in order if n in instant["spaces"]}
    if all(all(a["time"] <= b["time"] for a, b in zip(c.get("data", []), c.get("data", [])[1:]))
           for c in collections):
        return sorted(joiner.times, key=lambda instant: instant["time"])   # stable
    return joiner.times


def collapse_repeated_times(
    instants: Iterable[Dict[str, Any]],
    replaced: Optional[Iterable[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Instants with no time twice: the later instant replaces the earlier.

    A hot start that reaches a time the archive already holds replaces that
    instant (the rule decided 2026-12-16): the replacement takes the place of
    the instant it replaces, whole, with the spaces it has and none of the
    old one's. A reader therefore never sees two instants at one time.

    Times are compared exactly, as everywhere in the archive (they are written
    with ``repr(float)`` and read back unchanged). Returns ``(instants,
    replaced)``, ``replaced`` being ``[{"time": t, "count": n}, ...]``: ``n``
    earlier instants at ``t`` were discarded. Earlier records in ``replaced``
    (a document that already says so) are kept and their counts added to.
    """
    out: List[Dict[str, Any]] = []
    where: Dict[float, int] = {}
    counts: Dict[float, int] = {}
    for record in (replaced or []):
        counts[float(record["time"])] = counts.get(float(record["time"]), 0) + int(record["count"])
    for instant in instants:
        t = float(instant["time"])
        if t in where:
            out[where[t]] = instant
            counts[t] = counts.get(t, 0) + 1
        else:
            where[t] = len(out)
            out.append(instant)
    return out, [{"time": t, "count": n} for t, n in sorted(counts.items())]


def _with_replaced(domain: Dict[str, Any], instants: List[Dict[str, Any]]) -> Dict[str, Any]:
    """``domain`` with ``instants`` as its times, repeats collapsed and recorded."""
    times, replaced = collapse_repeated_times(instants, domain.get("replaced_instants"))
    domain = dict(domain, times=times)
    if replaced:
        domain["replaced_instants"] = replaced
    else:
        domain.pop("replaced_instants", None)
    return domain


# ---------------------------------------------------------------------------
# canonicalization
# ---------------------------------------------------------------------------


def _canonicalize_data_item(item: Dict[str, Any], where: str) -> Dict[str, Any]:
    """Fill in every defaultable DataItem field.

    Serialization loses the distinction between "field omitted, assume the
    default" and "field explicitly set to the default" -- both come back
    explicit. So comparing a sparse hand-written dict against one that has
    been through a write/read cycle only works if the sparse one is
    canonicalized first. This is the single place that decides what those
    defaults are.
    """
    if "dimensions" not in item:
        raise YmfArchiveError(f"{where}: data_item has no 'dimensions'")
    present = [k for k in ("data", "include", "values") if k in item]
    if len(present) != 1:
        raise YmfArchiveError(
            f"{where}: data_item needs exactly one of 'data' (HDF5 reference), "
            f"'include' (text sidecar path) or 'values' (inline values); got "
            f"{' and '.join(present) if present else 'none'}"
        )
    has_data = present == ["data"]
    fmt = item.get("format", "HDF" if has_data else "XML")
    canonical: Dict[str, Any] = {
        "format": fmt,
        "data_type": item.get("data_type", "Float"),
        "precision": int(item.get("precision", _DEFAULT_PRECISION)),
        "dimensions": _FlowList(int(d) for d in item["dimensions"]),
    }
    if has_data:
        canonical["data"] = str(item["data"])
    elif "include" in item:
        canonical["include"] = str(item["include"])
    else:
        canonical["values"] = _inline_values(
            item["values"], canonical["data_type"], where)
    return canonical


def _canonicalize_attribute(attr: Dict[str, Any], where: str) -> Dict[str, Any]:
    for key in ("name", "data_item"):
        if key not in attr:
            raise YmfArchiveError(f"{where}: Attribute has no {key!r}")
    return {
        "name": str(attr["name"]),
        "attribute_type": attr.get("attribute_type", "Scalar"),
        "center": attr.get("center", "Node"),
        "data_item": _canonicalize_data_item(attr["data_item"], f"{where}.data_item"),
    }


def _canonicalize_topology(topo: Dict[str, Any], where: str) -> Dict[str, Any]:
    for key in ("type", "number_of_elements", "data_item"):
        if key not in topo:
            raise YmfArchiveError(f"{where}: Topology has no {key!r}")
    canonical: Dict[str, Any] = {
        "type": topo["type"],
        "number_of_elements": int(topo["number_of_elements"]),
        "data_item": _canonicalize_data_item(topo["data_item"], f"{where}.data_item"),
    }
    # NodesPerElement is genuinely optional rather than defaultable: there is
    # no correct value to invent for a Tetrahedron, so an absent key stays
    # absent and round-trips as absent.
    if "nodes_per_element" in topo:
        canonical["nodes_per_element"] = int(topo["nodes_per_element"])
    return canonical


def _canonicalize_geometry(geom: Dict[str, Any], where: str) -> Dict[str, Any]:
    if "data_item" not in geom:
        raise YmfArchiveError(f"{where}: geometry has no 'data_item'")
    return {
        "type": geom.get("type", "XYZ"),
        "data_item": _canonicalize_data_item(geom["data_item"], f"{where}.data_item"),
    }


def _canonicalize_facets(f: Dict[str, Any], where: str) -> Dict[str, Any]:
    for key in ("topology", "tags"):
        if key not in f:
            raise YmfArchiveError(f"{where}: facets has no {key!r}")
    if not isinstance(f["tags"], dict) or "data_item" not in f["tags"]:
        raise YmfArchiveError(f"{where}.tags: must be {{data_item: ...}}")
    return {
        "topology": _canonicalize_topology(f["topology"], f"{where}.topology"),
        "tags": {"data_item": _canonicalize_data_item(
            f["tags"]["data_item"], f"{where}.tags.data_item")},
        "view": str(f.get("view", "global")),
    }


def _canonicalize_provenance(p: Dict[str, Any], where: str) -> Dict[str, Any]:
    if not isinstance(p, dict) or "tool" not in p:
        raise YmfArchiveError(f"{where}: provenance has no 'tool'")
    unknown = sorted(set(p) - {"tool", "version", "files", "fingerprint", "extra"})
    if unknown:
        raise YmfArchiveError(
            f"{where}: provenance takes tool, version, files, fingerprint and extra, "
            f"not {', '.join(unknown)}; put anything else under extra")
    canonical: Dict[str, Any] = {"tool": str(p["tool"])}
    if p.get("version") is not None:
        canonical["version"] = str(p["version"])
    files = []
    for i, entry in enumerate(p.get("files") or []):
        if not isinstance(entry, dict) or set(entry) != {"name", "sha256"}:
            raise YmfArchiveError(
                f"{where}.files[{i}]: a file is {{name, sha256}}, got {entry!r}")
        files.append({"name": str(entry["name"]), "sha256": str(entry["sha256"]).lower()})
    canonical["files"] = files
    if p.get("fingerprint") is not None:
        f = p["fingerprint"]
        if not isinstance(f, dict) or set(f) != {"method", "sha256"}:
            raise YmfArchiveError(
                f"{where}.fingerprint: a fingerprint is {{method, sha256}}, got {f!r}")
        canonical["fingerprint"] = {"method": str(f["method"]), "sha256": str(f["sha256"]).lower()}
    if p.get("extra"):
        if not isinstance(p["extra"], dict):
            raise YmfArchiveError(f"{where}.extra: must be a mapping")
        canonical["extra"] = dict(p["extra"])
    return canonical


def _canonicalize_mesh_keys(src: Dict[str, Any], canonical: Dict[str, Any],
                            where: str) -> None:
    """Carry a grid's optional ``facets`` and ``provenance`` into its canonical form."""
    if "facets" in src:
        canonical["facets"] = _canonicalize_facets(src["facets"], f"{where}.facets")
    if "provenance" in src:
        canonical["provenance"] = _canonicalize_provenance(
            src["provenance"], f"{where}.provenance")


def _canonicalize_grid(g: Dict[str, Any], where: str) -> Dict[str, Any]:
    canonical: Dict[str, Any] = {}
    if "name" in g:
        canonical["name"] = str(g["name"])
    canonical["topology"] = _canonicalize_topology(g["topology"], f"{where}.topology")
    canonical["geometry"] = _canonicalize_geometry(g["geometry"], f"{where}.geometry")
    canonical["attributes"] = [
        _canonicalize_attribute(a, f"{where}.attributes[{i}]")
        for i, a in enumerate(g.get("attributes", []))
    ]
    _canonicalize_mesh_keys(g, canonical, where)
    return canonical


def _canonicalize_step(step: Dict[str, Any], where: str) -> Dict[str, Any]:
    if "time" not in step:
        raise YmfArchiveError(f"{where}: step has no 'Time'")
    is_spatial = "spatial_collection" in step
    is_uniform = "topology" in step or "geometry" in step
    if is_spatial and is_uniform:
        raise YmfArchiveError(
            f"{where}: step has both 'SpatialCollection' and inline "
            "'Topology'/'Geometry'; a step is either one uniform grid or a "
            "collection of subdomain grids, not both"
        )
    if not is_spatial and not is_uniform:
        raise YmfArchiveError(
            f"{where}: step has neither 'SpatialCollection' nor "
            "'Topology'/'Geometry'"
        )
    canonical: Dict[str, Any] = {"time": float(step["time"])}
    if is_spatial:
        canonical["spatial_collection"] = [
            _canonicalize_grid(g, f"{where}.spatial_collection[{i}]")
            for i, g in enumerate(step["spatial_collection"])
        ]
    else:
        for key in ("topology", "geometry"):
            if key not in step:
                raise YmfArchiveError(f"{where}: uniform step has no {key!r}")
        canonical["topology"] = _canonicalize_topology(step["topology"], f"{where}.topology")
        canonical["geometry"] = _canonicalize_geometry(step["geometry"], f"{where}.geometry")
        canonical["attributes"] = [
            _canonicalize_attribute(a, f"{where}.attributes[{i}]")
            for i, a in enumerate(step.get("attributes", []))
        ]
        _canonicalize_mesh_keys(step, canonical, where)
    return canonical


#: Capitalized spellings accepted on read and folded to the canonical ones.
#:
#: The archive's vocabulary came from XDMF, which capitalizes everything --
#: elements (``Topology``, ``DataItem``) and their attributes
#: (``NumberOfElements``, ``Precision``) alike -- and YMF followed by analogy,
#: including for keys XDMF does not have (``TimeCollections``,
#: ``SpatialCollection``, ``Attributes`` as a list). Keys are
#: ``lower_case_with_underscores`` now; see "Naming" in
#: docs/problem-specification.md.
#:
#: Values are not folded. ``Triangle``, ``Node``, ``Scalar``, ``Float``,
#: ``XYZ`` name types, so they stay as they are -- which is also what XDMF
#: needs when ymf2xmf writes them back out.
_ARCHIVE_KEY_ALIASES = {
    "TimeCollections": "time_collections", "TimeCollection": "time_collection",
    "SpatialCollection": "spatial_collection",
    "NumberOfElements": "number_of_elements",
    "NodesPerElement": "nodes_per_element",
    "AttributeType": "attribute_type", "DataItem": "data_item",
    "DataType": "data_type", "Dimensions": "dimensions",
    "Attributes": "attributes", "Precision": "precision",
    "Topology": "topology", "Geometry": "geometry", "Include": "include",
    "Center": "center", "Format": "format", "Values": "values",
    "Name": "name", "Data": "data", "Time": "time", "Type": "type",
}


def fold_archive_keys(obj: Any) -> Any:
    """Rename any capitalized archive key to its canonical spelling.

    Applied on read, so an archive written before the naming rule -- or by a
    writer not yet updated -- still loads. A document that already uses the
    canonical spelling passes through unchanged.
    """
    if isinstance(obj, dict):
        return {_ARCHIVE_KEY_ALIASES.get(k, k): fold_archive_keys(v)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [fold_archive_keys(v) for v in obj]
    return obj


def canonicalize_approximation(domain: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``domain`` in format 2, with every defaultable field filled in.

    Accepts both shapes and always returns ``{"times": [...]}``: a format 1
    domain (``time_collections``, or the singular ``time_collection``) is
    upgraded with :func:`transpose_collections`. Use this before comparing a
    hand-written sparse domain against one read back from a file -- see
    :func:`_canonicalize_data_item` for why a direct ``==`` can otherwise
    fail without anything having been lost.

    The defaults applied are exactly: ``DataItem.format`` (inferred from
    ``data`` vs ``include``), ``DataItem.data_type`` (``Float``),
    ``DataItem.precision`` (4, XDMF's default), ``attribute_type``
    (``Scalar``), ``center`` (``Node``), ``geometry.type`` (``XYZ``),
    ``attributes`` (empty list), and a format 1 collection's ``name``. Every
    other field is required, and ``nodes_per_element`` is optional-absent
    rather than defaulted.
    """
    domain = fold_archive_keys(domain)
    if "times" in domain:
        if "time_collections" in domain or "time_collection" in domain:
            raise YmfArchiveError(
                "domain has both 'times' and 'time_collections'; a domain is "
                "in one format or the other")
        instants = domain["times"]
    else:
        collections = domain.get("time_collections")
        if collections is None:
            single = domain.get("time_collection")
            if single is None:
                return {}
            # Singular form is input sugar; the canonical output is always the list.
            collections = [single]
        seen: Dict[str, int] = {}
        canonical_collections = []
        for ci, collection in enumerate(collections):
            name = collection.get("name", _DEFAULT_TIME_COLLECTION_NAME)
            if name in seen:
                raise YmfArchiveError(
                    f"time_collections[{ci}].name: duplicate collection name {name!r} "
                    f"(also at time_collections[{seen[name]}]); names are how a reader "
                    "tells the meshes apart, so they must be unique"
                )
            seen[name] = ci
            canonical_collections.append(
                {
                    "name": name,
                    "data": [
                        _canonicalize_step(step, f"time_collections[{ci}].data[{i}]")
                        for i, step in enumerate(collection.get("data", []))
                    ],
                }
            )
        return _with_replaced({}, transpose_collections(canonical_collections))
    result = []
    for i, instant in enumerate(instants):
        where = f"times[{i}]"
        if "time" not in instant:
            raise YmfArchiveError(f"{where}: instant has no 'time'")
        spaces = instant.get("spaces")
        if not isinstance(spaces, dict) or not spaces:
            raise YmfArchiveError(f"{where}.spaces: must name at least one space")
        canonical_spaces = {}
        for name, space in spaces.items():
            step = _canonicalize_step(dict(space, time=instant["time"]),
                                      f"{where}.spaces[{name}]")
            del step["time"]
            canonical_spaces[str(name)] = step
        result.append({"time": float(instant["time"]), "spaces": canonical_spaces})
    canonical = {"times": result}
    if domain.get("replaced_instants"):
        canonical["replaced_instants"] = _canonicalize_replaced(domain["replaced_instants"])
    return canonical


def _canonicalize_replaced(records: Any) -> List[Dict[str, Any]]:
    """``replaced_instants``: ``[{time, count}, ...]``, the hot-start replacements the archive records."""
    if not isinstance(records, list):
        raise YmfArchiveError("replaced_instants: must be a list of {time, count}")
    out = []
    for i, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != {"time", "count"}:
            raise YmfArchiveError(f"replaced_instants[{i}]: takes exactly time and count")
        count = record["count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise YmfArchiveError(f"replaced_instants[{i}].count: must be a positive integer, not {count!r}")
        out.append({"time": float(record["time"]), "count": count})
    return out


# ---------------------------------------------------------------------------
# structural validation -- the cheap half of the trust boundary
# ---------------------------------------------------------------------------


def _validate_data_item(item: Dict[str, Any], where: str) -> None:
    fmt = item["format"]
    if fmt not in DATA_ITEM_FORMATS:
        raise YmfArchiveError(
            f"{where}.format: {fmt!r} is not one of {sorted(DATA_ITEM_FORMATS)}"
        )
    if item["data_type"] not in DATA_TYPES:
        raise YmfArchiveError(
            f"{where}.data_type: {item['data_type']!r} is not one of {sorted(DATA_TYPES)}"
        )
    if item["precision"] <= 0:
        raise YmfArchiveError(f"{where}.precision: must be positive, got {item['precision']}")
    dims = item["dimensions"]
    if not dims:
        raise YmfArchiveError(f"{where}.dimensions: must not be empty")
    if any(d < 0 for d in dims):
        raise YmfArchiveError(f"{where}.dimensions: must be non-negative, got {dims}")
    if fmt == "XML" and "include" not in item and "values" not in item:
        raise YmfArchiveError(f"{where}: format='XML' requires 'include' or 'values'")
    if "values" in item:
        if fmt != "XML":
            raise YmfArchiveError(
                f"{where}: inline 'values' need format='XML', not {fmt!r}")
        check_dimensions(item, [len(item["values"])], where=where)
    if fmt == "HDF" and "data" not in item:
        raise YmfArchiveError(f"{where}: format='HDF' requires 'data'")


def _validate_grid_like(g: Dict[str, Any], where: str) -> None:
    topo = g["topology"]
    if topo["type"] not in KNOWN_TOPOLOGY_TYPES:
        raise YmfArchiveError(
            f"{where}.topology.Type: {topo['type']!r} is not a known XDMF "
            f"topology type. Known types: {sorted(KNOWN_TOPOLOGY_TYPES)}"
        )
    _validate_data_item(topo["data_item"], f"{where}.topology.data_item")

    geom = g["geometry"]
    if geom["type"] not in GEOMETRY_TYPES:
        raise YmfArchiveError(
            f"{where}.geometry.Type: {geom['type']!r} is not one of {sorted(GEOMETRY_TYPES)}"
        )
    _validate_data_item(geom["data_item"], f"{where}.geometry.data_item")

    seen: Dict[Tuple[str, str], int] = {}
    for i, attr in enumerate(g["attributes"]):
        at = f"{where}.attributes[{i}]"
        if attr["attribute_type"] not in ATTRIBUTE_TYPES:
            raise YmfArchiveError(
                f"{at}.attribute_type: {attr['attribute_type']!r} is not one of "
                f"{sorted(ATTRIBUTE_TYPES)}"
            )
        if attr["center"] not in CENTERINGS:
            raise YmfArchiveError(
                f"{at}.center: {attr['center']!r} is not one of {sorted(CENTERINGS)}"
            )
        # Viewers keep fields on different entities apart (point data and
        # cell data are separate namespaces in VTK), so the same name may
        # appear once per centering -- exporters commonly write T both
        # cell- and node-centred. Twice on the same entity is a duplicate.
        key = (attr["name"], attr["center"])
        if key in seen:
            raise YmfArchiveError(
                f"{at}.name: duplicate {attr['center']}-centred attribute name "
                f"{attr['name']!r} (also at {where}.attributes[{seen[key]}]); "
                "viewers key fields by name, so duplicates silently shadow "
                "each other"
            )
        seen[key] = i
        _validate_data_item(attr["data_item"], f"{at}.data_item")

    if "facets" in g:
        _validate_facets(g, f"{where}.facets")
    if "provenance" in g:
        for i, entry in enumerate(g["provenance"]["files"]):
            if not _SHA256.match(entry["sha256"]):
                raise YmfArchiveError(
                    f"{where}.provenance.files[{i}].sha256: {entry['sha256']!r} is "
                    "not a SHA-256 digest (64 hexadecimal digits)")
        f = g["provenance"].get("fingerprint")
        if f is not None and not _SHA256.match(f["sha256"]):
            raise YmfArchiveError(
                f"{where}.provenance.fingerprint.sha256: {f['sha256']!r} is not a "
                "SHA-256 digest (64 hexadecimal digits)")


def _validate_facets(g: Dict[str, Any], where: str) -> None:
    """The facet list's structure, and its tags where they are inline.

    Tags held in an HDF5 file are not read here (validation stays O(1) per
    field); :func:`ymf.mesh.check_facets` reads them.
    """
    f = g["facets"]
    cell_type = g["topology"]["type"]
    facet_topo = f["topology"]
    allowed = _FACET_TYPES.get(cell_type)
    if allowed is None and cell_type != "Mixed":
        raise YmfArchiveError(
            f"{where}: a {cell_type} grid cannot carry a facet list; facets are "
            "for unstructured grids")
    if allowed is not None and facet_topo["type"] not in allowed:
        raise YmfArchiveError(
            f"{where}.topology.type: the facets of {cell_type} cells are "
            f"{' or '.join(sorted(allowed))}, not {facet_topo['type']!r}")
    if facet_topo["type"] not in KNOWN_TOPOLOGY_TYPES:
        raise YmfArchiveError(
            f"{where}.topology.type: {facet_topo['type']!r} is not a known topology type")
    _validate_data_item(facet_topo["data_item"], f"{where}.topology.data_item")
    if facet_topo["data_item"]["data_type"] not in _INTEGER_DATA_TYPES:
        raise YmfArchiveError(f"{where}.topology.data_item: node numbers must be integers")
    if f["view"] not in FACET_VIEWS:
        raise YmfArchiveError(
            f"{where}.view: {f['view']!r} is not one of {sorted(FACET_VIEWS)}")
    tags = f["tags"]["data_item"]
    _validate_data_item(tags, f"{where}.tags.data_item")
    if tags["data_type"] not in ("Int", "UInt"):
        raise YmfArchiveError(
            f"{where}.tags.data_item.data_type: tags are integers (Int), not "
            f"{tags['data_type']!r}")
    n = facet_topo["number_of_elements"]
    dims = list(tags["dimensions"])
    if dims not in ([n], [n, 1]):
        raise YmfArchiveError(
            f"{where}.tags.data_item.dimensions: one tag per facet, {[n]}, got {dims}")
    if "values" in tags:
        check_facet_tags(tags["values"], f["view"], f"{where}.tags")


def check_facet_tags(tags: Iterable[int], view: str, where: str = "facets.tags") -> None:
    """Refuse facet tags the view cannot hold: below -1 anywhere, and -1 in a
    global mesh (a rank interface exists only once the mesh is partitioned)."""
    lowest = min((int(t) for t in tags), default=0)
    if lowest < -1:
        raise YmfArchiveError(
            f"{where}: tag {lowest} is not a tag; 0 is untagged, >0 a condition, "
            "-1 a rank interface")
    if lowest == -1 and view == "global":
        raise YmfArchiveError(
            f"{where}: tag -1 marks a rank interface, which a global mesh never "
            "stores; the partitioner (or a per-rank reader) sets it, in a "
            "subdomain view")


def validate_approximation(domain: Dict[str, Any]) -> Dict[str, Any]:
    """Check ``domain`` is structurally sound; return it canonicalized.

    This is the solver-side half of the trust boundary: it verifies
    structure, not semantics. It checks that required keys are present,
    that closed-set fields (``AttributeType``, ``Center``, ``DataType``,
    ``Format``, topology and geometry types) hold legal values, and that no
    grid has two attributes of the same name. It does **not** check units,
    dimensional consistency, or standard names -- see the module docstring.

    Raises :class:`YmfArchiveError` naming the offending path.
    """
    canonical = canonicalize_approximation(domain)
    seen: Dict[float, int] = {}
    for i, instant in enumerate(canonical.get("times", [])):
        if instant["time"] in seen:
            raise YmfArchiveError(
                f"times[{i}]: time {instant['time']!r} is also times[{seen[instant['time']]}]; an archive holds "
                "one instant per time (a hot start that reaches a time replaces it: see "
                "collapse_repeated_times)")
        seen[instant["time"]] = i
        for name, space in instant["spaces"].items():
            where = f"times[{i}].spaces[{name}]"
            if "spatial_collection" in space:
                if not space["spatial_collection"]:
                    raise YmfArchiveError(f"{where}.spatial_collection: must not be empty")
                for j, g in enumerate(space["spatial_collection"]):
                    _validate_grid_like(g, f"{where}.spatial_collection[{j}]")
            else:
                _validate_grid_like(space, where)
    return canonical


def check_dimensions(item: Dict[str, Any], shape: Sequence[int], where: str = "data_item") -> None:
    """Assert a DataItem's declared ``Dimensions`` match an array's shape.

    The cheapest high-value check at the boundary: a mismatch here is the
    failure mode where an archive is written without error and then loads
    as garbage, or not at all, in a viewer. Call it where the array is
    still in hand.

    ``shape`` is compared flattened-length-wise as well as element-wise, so
    declaring ``[N*k]`` for an ``(N, k)`` array is accepted -- that is a
    normal and intentional thing to do for XDMF connectivity arrays.
    """
    declared = [int(d) for d in item["dimensions"]]
    actual = [int(s) for s in shape]
    if declared == actual:
        return
    n_declared, n_actual = 1, 1
    for d in declared:
        n_declared *= d
    for s in actual:
        n_actual *= s
    if n_declared != n_actual:
        raise YmfArchiveError(
            f"{where}.dimensions: declared {declared} ({n_declared} values) but "
            f"the array has shape {actual} ({n_actual} values)"
        )


# ---------------------------------------------------------------------------
# YAML serialization
# ---------------------------------------------------------------------------


class _ArchiveDumper(_YamlDumper):
    """The libyaml dumper, writing inline ``Values`` on one line."""

    def ignore_aliases(self, data):
        # An archive repeats a record (the ADR form, the software versions)
        # in each output; written out each time, so each output reads alone.
        return True


def _represent_str(dumper, data):
    # multi-line text (derivations, solution formulas) as a readable | block
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


_SHORT_LIST = 72


def _represent_list(dumper, data):
    # a short list of scalars on one line: unknowns: [v, p], cells: [4, 8]
    scalar = all(isinstance(x, (int, float, bool, type(None)))
                 or isinstance(x, str) and "\n" not in x for x in data)
    flow = scalar and sum(len(str(x)) + 2 for x in data) <= _SHORT_LIST
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_ArchiveDumper.add_representer(str, _represent_str)
_ArchiveDumper.add_representer(list, _represent_list)
_ArchiveDumper.add_representer(
    _FlowList,
    lambda dumper, data: dumper.represent_sequence(
        "tag:yaml.org,2002:seq", data, flow_style=True))


def _dump(obj: Any) -> str:
    if not HAVE_LIBYAML:
        warnings.warn(
            "pyyaml has no libyaml C extension; YMF archive writes are about "
            "3.2x slower than they need to be. Call "
            "ymf.archive.require_libyaml() at startup to make this an error.",
            RuntimeWarning,
            stacklevel=3,
        )
    return yaml.dump(
        obj, Dumper=_ArchiveDumper, default_flow_style=False, sort_keys=False,
        allow_unicode=True,
    )


# PyYAML implements YAML 1.1, whose float grammar wants a decimal point and
# a signed exponent. So "1.0e-10" is a number while "1e-10", "1E-10",
# "1e+10", "-1e-10" and "1.5e3" all come back as *strings*. strictyaml,
# which reads a spec as written, accepts every one of them as a number.
#
# That left the same file meaning two different things depending on which
# reader saw it: a spec validated as a file had a numeric tolerance, and the
# same spec carried inside an archive had a string. Nothing warned; the
# value simply stopped being a number somewhere downstream.
#
# This resolver adds the exponent forms YAML 1.2 and JSON accept. It is
# registered on a subclass, so pyyaml's own SafeLoader -- which other code
# in the same process may be using -- is left exactly as it was.
_YAML12_FLOAT = re.compile(
    r"^[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)[eE][-+]?[0-9]+$"
)


class _SpecLoader(_YamlLoader):  # noqa: D401 - a loader, not a function
    """``_YamlLoader`` that also reads YAML 1.2 scientific notation."""


_SpecLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float", _YAML12_FLOAT, list("-+.0123456789")
)


def _load(text: str) -> Any:
    return yaml.load(text, Loader=_SpecLoader)


def write_ymf(
    domain: Dict[str, Any],
    path: str | Path,
    extra: Optional[Any] = None,
    *,
    validate: bool = True,
) -> None:
    """Write a domain as a ``.ymf`` YAML document.

    Parameters
    ----------
    domain:
        The domain dict. Canonicalized on the way out, so the file always
        has every defaultable field explicit.
    extra:
        Optional non-archive YMF content (``model``, ``solution_paths``,
        ``vvuq``, ...) to carry alongside. Unlike the XDMF path, which has
        to base64 it into an ``<Information>`` element, YAML holds it
        directly and readably.
    validate:
        Run :func:`validate_approximation` first. Leave this on unless you are
        deliberately writing a document you know to be partial.
    """
    checked = validate_approximation(domain) if validate else canonicalize_approximation(domain)
    document: Dict[str, Any] = {"ymf_archive_version": ARCHIVE_FORMAT_VERSION, "domain": checked}
    if extra is not None:
        document["extra"] = extra
    Path(path).write_text(_dump(document), encoding="utf-8")


def append_step(
    path: str | Path,
    instant_or_collection: Any,
    step: Optional[Dict[str, Any]] = None,
    *,
    fsync: bool = False,
) -> None:
    """Append one instant to a ``.ymf`` file, without rewriting it.

    A writer that produces a timestep at a time should not have to rewrite
    the whole document to record it. Rewriting is O(steps) per step, which
    is O(steps^2) over a run -- an inheritance from XML, where a document
    has to be closed to be well formed. YAML has no such requirement: a
    stream of documents separated by ``---`` is valid after any complete
    document, so an instant can simply be appended and flushed.

    The file therefore has two shapes, and :func:`read_ymf` accepts both:

    * **one document**, what :func:`write_ymf` produces, with every instant
      in ``times``. This is the canonical form and what a completed run
      leaves behind.
    * **a stream**: that same document first, then one document per
      instant. This is what a run in progress leaves, and what a run that
      was killed leaves for good.

    ``instant`` is ``{"time": t, "spaces": {name: grid_or_spatial}}``. It
    holds every space known at that instant, so a record names no collection
    and a space first archived at step 40 is just a key that first appears
    in the 41st record. An instant is also the unit of atomicity: a run
    killed mid-write loses a whole instant or none of it, never one space of
    it.

    The format 1 call, ``append_step(path, collection, step)``, still works
    and appends a record for one space at one time; :func:`read_ymf` joins
    such records into instants on read.

    ``fsync`` forces the write to disk rather than to the page cache. It is
    off by default: a flush already survives the process dying, which is the
    case this exists for, and only a machine losing power needs more.
    """
    if step is None:
        record = {"step": instant_or_collection}
    else:
        record = {"collection": instant_or_collection, "step": step}
    text = _dump(record)
    with open(path, "a", encoding="utf-8") as stream:
        # One write, so a concurrent reader sees a whole record or none. The
        # trailing "..." is YAML's explicit document-end marker, and it is
        # what makes truncation detectable: a half-written step is usually
        # still *valid* YAML -- cutting inside a mapping leaves a shorter
        # mapping -- so a reader cannot tell a partial record from a complete
        # one by parsing it. It can tell by the marker being absent.
        stream.write(_STEP_START + text + _STEP_END)
        stream.flush()
        if fsync:
            os.fsync(stream.fileno())


def read_ymf(path: str | Path) -> Tuple[Dict[str, Any], Optional[Any]]:
    """Read a ``.ymf`` document written by :func:`write_ymf`.

    Returns a ``(domain, extra)`` tuple, the domain always in format 2
    (a format 1 document is upgraded; see :func:`transpose_collections`). Raises :class:`YmfArchiveError` on
    a format-version mismatch, so an archive from an incompatible writer
    fails with a clear message rather than a confusing downstream
    ``KeyError``.

    Reads both shapes described in :func:`append_step`: a single document,
    or that document followed by one per appended step. An appended instant
    is added to ``times``; a format 1 record, which names its collection, is
    joined into the instant at its time.

    A trailing partial document -- a run killed mid-write -- is dropped,
    with every complete step before it kept. That is the whole point of
    appending: the archive degrades by one step rather than by all of them.
    """
    text = Path(path).read_text(encoding="utf-8")
    documents, truncated = _load_stream(text)
    if not documents:
        raise YmfArchiveError(f"{path}: no YAML document found")
    document = documents[0]
    if not isinstance(document, dict):
        raise YmfArchiveError(f"{path}: expected a YAML mapping at the top level")
    version = document.get("ymf_archive_version")
    if version not in _READABLE_FORMAT_VERSIONS:
        raise YmfArchiveError(
            f"{path}: archive format version {version!r}, but this ymf writes "
            f"version {ARCHIVE_FORMAT_VERSION} and reads "
            f"{', '.join(str(v) for v in _READABLE_FORMAT_VERSIONS)}"
        )
    domain = _upgrade_domain(document.get("domain", {}))
    for record in documents[1:]:
        if not isinstance(record, dict) or "step" not in record:
            raise YmfArchiveError(
                f"{path}: appended document is not a step record; got "
                f"{sorted(record) if isinstance(record, dict) else type(record).__name__}"
            )
        if "collection" in record:
            _fold_step(domain, record["collection"], record["step"])
        elif version == 1:
            raise YmfArchiveError(
                f"{path}: a format 1 document holds records that name a "
                "collection; this one holds an instant")
        else:
            domain.setdefault("times", []).append(fold_archive_keys(record["step"]))
    if truncated:
        warnings.warn(
            f"{path}: the last appended step is incomplete and was dropped "
            f"-- the run that wrote it did not finish. The {len(documents) - 1} "
            f"complete steps before it were kept.",
            RuntimeWarning,
            stacklevel=2,
        )
    if isinstance(domain.get("times"), list):
        domain = _with_replaced(domain, domain["times"])
    return domain, document.get("extra")


def _upgrade_domain(domain: Any) -> Dict[str, Any]:
    """A domain in format 2 shape, without canonicalizing it.

    Cheaper than :func:`canonicalize_approximation`, which :func:`read_ymf` leaves
    to the caller as it always has: this only moves format 1's steps into
    instants.
    """
    domain = fold_archive_keys(domain)
    if not isinstance(domain, dict) or "times" in domain:
        return domain
    collections = domain.get("time_collections")
    if collections is None and domain.get("time_collection") is not None:
        collections = [domain["time_collection"]]
    if collections is None:
        return domain
    return _with_replaced({k: v for k, v in domain.items()
                           if k not in ("time_collections", "time_collection")},
                          transpose_collections(collections))


def _fold_step(domain: Dict[str, Any], collection: str, step: Dict[str, Any]) -> None:
    """Put a record that names its collection into the instant at its time.

    The format 1 record: one space at one time. It joins the last instant if
    that is at the same time and lacks the space, as a writer that goes
    space by space within a step produces them, and otherwise starts one.
    """
    step = fold_archive_keys(step)
    grid_like = {k: v for k, v in step.items() if k != "time"}
    _add_to_space(domain, step["time"], collection, grid_like)


def _load_stream(text: str) -> Tuple[List[Any], bool]:
    """Every complete document in ``text``, and whether a partial one followed.

    Completeness is decided by the document-end marker :func:`append_step`
    writes, not by whether the text parses. A writer killed mid-record
    usually leaves something that still parses -- truncating a mapping
    gives a shorter mapping -- so parsing is not evidence of completeness.
    Anything after the last marker is a partial write and is dropped.
    """
    end = text.rfind(_STEP_END)
    if end == -1:
        # no appended steps; a partial first one may still be there
        start = text.find(_STEP_START)
        if start == -1:
            return list(yaml.load_all(text, Loader=_SpecLoader)), False
        return list(yaml.load_all(text[:start], Loader=_SpecLoader)), True
    complete = text[: end + len(_STEP_END)]
    truncated = text[end + len(_STEP_END):].strip() != ""
    return list(yaml.load_all(complete, Loader=_SpecLoader)), truncated


def load_array(item: Dict[str, Any], base_dir: str | Path = "."):
    """The array a DataItem holds or points at, as a numpy array.

    Inline ``Values`` are reshaped to ``Dimensions``; an HDF5 reference
    ``"file.h5:/dataset"`` is read with the file relative to ``base_dir``
    (the archive's directory). Needs numpy, and h5py for references --
    imported here, so the archive core still needs neither.
    """
    import numpy
    if "values" in item:
        dtype = "f%d" % item["precision"] if item["data_type"] == "Float" else (
            "u%d" if item["data_type"] in ("UInt", "UChar") else "i%d") % item["precision"]
        return numpy.array(item["values"], dtype=dtype).reshape(item["dimensions"])
    if item.get("format") == "HDF" and "data" in item:
        import h5py
        filename, dataset = str(item["data"]).rsplit(":", 1)
        with h5py.File(Path(base_dir) / filename, "r") as f:
            return f[dataset][()]
    raise YmfArchiveError("load_array: no inline Values or HDF5 reference in %r" % (item,))


def _data_items(domain: Dict[str, Any]):
    """Every DataItem dict of a canonical domain, with a readable path.

    Paths are ``<space>/<n>/...`` where ``n`` counts that space's own
    steps, so they do not depend on which other spaces an instant holds.
    """
    for name in space_names(domain):
        for i, (_, space) in enumerate(series(domain, name)):
            for j, g in enumerate(space.get("spatial_collection", [space])):
                where = "%s/%d%s" % (name, i, "" if "topology" in space else "/%d" % j)
                yield where + "/Topology", g["topology"]
                yield where + "/Geometry", g["geometry"]
                for a in g["attributes"]:
                    yield "%s/%s/%s" % (where, a.get("center", "Node"), a["name"]), a
                if "facets" in g:
                    yield where + "/Facets/Topology", g["facets"]["topology"]
                    yield where + "/Facets/Tags", g["facets"]["tags"]


def step_indices(spec: Any, n: int) -> List[int]:
    """The step indices ``spec`` picks out of ``n`` steps, in order.

    ``spec`` is a comma-separated list of Python indices and slices --
    ``"-1"`` the last step, ``"0,5,9"``, ``"2:8"``, ``"::10"`` every tenth,
    ``"-3:"`` the last three -- or a sequence of ints. Negative indices
    count from the end as in Python; an index outside ``range(n)`` is
    refused rather than silently dropped, since it names a step the
    archive does not have.
    """
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
    else:
        parts = [str(int(i)) for i in spec]
    chosen: List[int] = []
    for part in parts:
        if ":" in part:
            try:
                bounds = [int(b) if b.strip() else None for b in part.split(":")]
            except ValueError:
                raise YmfArchiveError("step selection %r is not a slice" % (part,)) from None
            if len(bounds) > 3:
                raise YmfArchiveError("step selection %r has too many colons" % (part,))
            indices = list(range(n))[slice(*bounds)]
        else:
            try:
                index = int(part)
            except ValueError:
                raise YmfArchiveError(
                    "step selection %r is neither an index nor a slice" % (part,)) from None
            if not -n <= index < n:
                raise YmfArchiveError(
                    "step %d does not exist; the archive holds %d step(s)" % (index, n))
            indices = [index % n]
        for i in indices:
            if i not in chosen:
                chosen.append(i)
    return chosen


def select_approximation(
    domain: Dict[str, Any],
    *,
    collections: Optional[Sequence[str]] = None,
    fields: Optional[Sequence[str]] = None,
    steps: Any = None,
) -> Dict[str, Any]:
    """A copy of ``domain`` holding only the chosen collections, fields and steps.

    An archive of a long run with several spaces and a dozen fields is more
    than a viewer wants to open at once, and more than anyone wants to copy;
    this is the cherry-picking behind ``ymf2xmf --collection/--field/--steps``.

    ``collections`` names the time collections to keep, each either a
    collection's exact name or a substring of one (``"c0p2"`` for
    ``Mesh_c0p2_Lagrange``). ``fields`` names the attributes to keep on
    every grid; ``steps`` is a :func:`step_indices` selection applied to
    every collection. ``None`` keeps everything. A name that matches
    nothing is refused, with what the archive does hold, rather than
    yielding an emptier archive than was asked for.
    """
    import copy

    domain = canonicalize_approximation(domain)
    names = space_names(domain)
    chosen_names = names
    if collections is not None:
        chosen_names = []
        for want in collections:
            matched = [n for n in names if n == want or want in n]
            if not matched:
                raise YmfArchiveError(
                    "no collection matches %r; the archive holds %s" % (want, names))
            for n in matched:
                if n not in chosen_names:
                    chosen_names.append(n)
        # keep the archive's own order of spaces, not the order asked for
        chosen_names = [n for n in names if n in chosen_names]

    def grids_of(space: Dict[str, Any]):
        if "spatial_collection" in space:
            return space["spatial_collection"]
        return [space]

    if fields is not None:
        present = set()
        for instant in domain.get("times", []):
            for n in chosen_names:
                for g in grids_of(instant["spaces"].get(n, {"attributes": []})):
                    present.update(a["name"] for a in g.get("attributes", []))
        missing = [f for f in fields if f not in present]
        if missing:
            raise YmfArchiveError(
                "no field named %s; the archive holds %s"
                % (", ".join(repr(f) for f in missing), sorted(present)))

    # An instant that holds none of the chosen spaces is not in the selection,
    # and `steps` then counts the instants that remain.
    kept = [i for i in domain.get("times", [])
            if any(n in i["spaces"] for n in chosen_names)]
    indices = (step_indices(steps, len(kept)) if steps is not None
               else list(range(len(kept))))
    new_times = []
    for k in indices:
        instant = kept[k]
        spaces = {}
        for n in chosen_names:
            if n not in instant["spaces"]:
                continue
            space = copy.deepcopy(instant["spaces"][n])
            if fields is not None:
                for g in grids_of(space):
                    g["attributes"] = [a for a in g.get("attributes", [])
                                       if a["name"] in fields]
            spaces[n] = space
        new_times.append({"time": instant["time"], "spaces": spaces})
    return dict(domain, times=new_times)


def inline_approximation(domain: Dict[str, Any], base_dir: str | Path = ".") -> Dict[str, Any]:
    """A copy of ``domain`` with every referenced array copied in as ``Values``.

    The result needs no HDF5 file or sidecar: the ``.ymf`` (and the ``.xmf``
    derived from it) is self-contained.
    """
    import copy
    out = copy.deepcopy(canonicalize_approximation(domain))
    for _, owner in _data_items(out):
        item = owner["data_item"]
        if "values" in item:
            continue
        array = load_array(item, base_dir)
        owner["data_item"] = data_item_for(array, inline=True, dimensions=item["dimensions"])
    return validate_approximation(out)


def rebase_approximation(domain: Dict[str, Any], from_dir: str | Path,
                  to_dir: str | Path) -> Dict[str, Any]:
    """A copy of ``domain`` whose HDF5 references resolve from ``to_dir``.

    References are relative to the archive that holds them. An output
    carried into an archive in another directory (by ``extends``) keeps
    pointing at the same files.
    """
    import copy
    import os
    out = copy.deepcopy(canonicalize_approximation(domain))
    if Path(from_dir).resolve() == Path(to_dir).resolve():
        return out
    for _, owner in _data_items(out):
        item = owner["data_item"]
        if item.get("format") == "HDF" and "data" in item:
            filename, dataset = str(item["data"]).rsplit(":", 1)
            moved = os.path.relpath(Path(from_dir).resolve() / filename,
                                    Path(to_dir).resolve())
            item["data"] = "%s:%s" % (Path(moved).as_posix(), dataset)
    return out


def approximation_arrays(domain: Dict[str, Any], base_dir: str | Path = "."):
    """{path: array} for every DataItem, however each is stored."""
    return {where: load_array(owner["data_item"], base_dir)
            for where, owner in _data_items(canonicalize_approximation(domain))}


# ---------------------------------------------------------------------------
# documents: a specification, or an archive -- the specification plus the
# outputs computed from it (see ymf.closure)
# ---------------------------------------------------------------------------


def _release(version: str) -> Tuple[int, ...]:
    """(major, minor, patch) of a version string; () if it has none."""
    import re
    m = re.match(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(version))
    return tuple(int(g) for g in m.groups() if g is not None) if m else ()


def package_version() -> str:
    """The installed ymf version: the version every document is written as."""
    from ymf import __version__
    return __version__


def check_version(document: Dict[str, Any], where: str = "document") -> None:
    """Refuse a document written by a newer ymf than this one.

    The ``ymf:`` key holds the package version that wrote a document; the
    schema version is the package version. A newer writer may use fields
    this reader does not know, so it is refused rather than half-read. An
    unversioned (development) reader cannot tell, and does not refuse.
    """
    written = _release(document.get("ymf", ""))
    reader = _release(package_version())
    if written and reader and reader != (0, 0, 0) and written > reader:
        raise YmfArchiveError(
            "%s was written by ymf %s, newer than this ymf %s; upgrade ymf to read it"
            % (where, document["ymf"], package_version()))


def is_archive_text(text: str) -> bool:
    """True if this YMF text is an archive rather than a bare specification.

    An archive carries the ``ymf:`` version it was written by and its
    ``outputs:``; a specification carries neither, so the top-level keys
    are enough to tell them apart.

    Deliberately a test on the *text*, and deliberately here in the core.
    Which loader to use is the one decision that has to be made before any
    loader runs -- an archive holds arrays and must go to the fast pyyaml
    path, a specification to the validating one -- so asking cannot be
    allowed to require the validating stack. It lived in ymf.compose until
    2026-10-13, which meant a core-only install could not ask the question
    at all: proteus's ymf_run imported it and died on "No module named
    'strictyaml'" (cekees/proteus#46).
    """
    return re.search(r"^(ymf|outputs):", text, re.M) is not None


def read_document(path: str | Path) -> Dict[str, Any]:
    """Load a YMF document (spec or archive) as plain data, quickly.

    pyyaml with libyaml, no schema: archives hold arrays, and strictyaml
    is far too slow for them. Validate the specification part with
    ymf.schema (ymf.closure.load does).
    """
    document = _load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise YmfArchiveError(f"{path}: expected a YAML mapping at the top level")
    check_version(document, str(path))
    return document


def write_document(path: str | Path, document: Dict[str, Any]) -> None:
    """Write a spec or archive: ``ymf:`` first, then the rest in order.

    Each output's ``approximation`` is validated and canonicalized, and
    written with one-line Dimensions and Values.
    """
    out: Dict[str, Any] = {"ymf": package_version()}
    for key, value in document.items():
        if key == "ymf":
            continue
        if key == "outputs":
            value = {k: _canonical_output(k, v) for k, v in value.items()}
        out[key] = value
    Path(path).write_text(_dump(out), encoding="utf-8")


def _canonical_output(key: str, output: Dict[str, Any]) -> Dict[str, Any]:
    output = dict(output)
    if "approximation" in output:
        try:
            output["approximation"] = validate_approximation(output["approximation"])
        except YmfArchiveError as exc:
            raise YmfArchiveError("outputs[%s].approximation: %s" % (key, exc)) from exc
    return output


def dump_grid(g: Dict[str, Any]) -> str:
    """Serialize one grid to a YAML string.

    For metadata that travels rather than lands in a file: a per-subdomain
    grid fragment stashed in an HDF5 dataset, or gathered across MPI. Pairs
    with :func:`load_grid`.
    """
    return _dump(g)


def load_grid(text: str) -> Dict[str, Any]:
    """Inverse of :func:`dump_grid`."""
    return _load(text)


# ---------------------------------------------------------------------------
# The names before 2026-11 (docs/changes.md), kept for one release. They are
# the same function objects, so a caller sees no difference, keyword
# arguments included; a release should warn before they go.
# ---------------------------------------------------------------------------
new_domain = new_approximation
validate_domain = validate_approximation
canonicalize_domain = canonicalize_approximation
select_domain = select_approximation
rebase_domain = rebase_approximation
inline_domain = inline_approximation
domain_arrays = approximation_arrays
