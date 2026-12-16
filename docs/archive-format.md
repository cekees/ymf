# The YMF archive format

A YMF archive is how a simulation records its output: the heavy arrays go
in HDF5, and a small YAML document (`.ymf`) says what each array is — which
mesh, which time, which field, what shape and type. This half of YMF is
implemented, tested against real solver output, and is what Proteus writes
on its 2.0 line (`main`).

The code is `ymf.archive` (data model and YAML I/O), `ymf.xdmf` (conversion
to XDMF), and the `ymf2xmf` command. All three depend on `pyyaml` alone.

If you know XDMF, [xdmf-model.yaml](xdmf-model.yaml) goes through XDMF's
model element by element, in the order of its specification, and says
which parts a `.ymf` archive represents.

An archive takes two forms. **The archive of a spec** is the problem
specification as realized, followed by every output computed from it;
`ymf.closure` reads and writes it, and Proteus's `ymf_run` produces it.
Its outputs each hold an approximation in **the solver's form**: the
time/space/field tree a solver writes, which the rest of this page describes.
The same tree is called `domain` at the top of a solver's own document and
`approximation` inside an output of the archive of a spec.

- [The archive of a spec](#the-archive-of-a-spec)
- [Files on disk](#files-on-disk)
- [The `.ymf` document](#the-ymf-document)
- [The domain model](#the-domain-model)
- [Writing an archive](#writing-an-archive)
- [Self-contained archives: inline values](#self-contained-archives-inline-values)
- [Parallel output](#parallel-output)
- [What the writer checks, and what it doesn't](#what-the-writer-checks-and-what-it-doesnt)
- [Viewing: converting to XDMF](#viewing-converting-to-xdmf)
- [Why pyyaml and not strictyaml](#why-pyyaml-and-not-strictyaml)
- [Use in Proteus](#use-in-proteus)
- [Limits](#limits)

## The archive of a spec

A spec is a function's input; its archive is the closure: the input as it
was realized, then what was computed from it.

```yaml
ymf: 0.2.1                      # the ymf that wrote it; a newer one is refused on read
model: {...}                    # the spec, composed and as realized: no extends,
solution_paths: {...}           #   every override listed under composition
vvuq: {...}
composition: {sources: [...], overrides: [...]}
outputs:
  P1_linear/cells=8/2365d177bb1f:          # <discretization>/<realization>/<digest>
    input: {sha256: 2365d177bb1f...}       # the whole digest
    realization: {cells: 8, levels: 1}
    transformations:                        # how the approximation was reached
      strong_to_adr: {by: ymf.symbolic 0.2.1, adr: {...}}     # the ADR form, as data
      adr_to_discrete:                                        # what Proteus built
        by: proteus.ADRProblem 2.0.0.dev
        spaces: {u: C0_AffineLinearOnSimplexWithNodalBasis}
        quadrature: {element: 4, boundary: 4}
        mesh: {nodes_per_side: 9, levels: 1}
        nonlinear_solver: {type: Newton, atol: 1.0e-12, max_iterations: 25}
        linear_solver: LU
        stabilization: none
      solve: {by: {ymf: ..., proteus_git: ..., numpy: ..., platform: ...}, created: ...}
    storage: poisson_2365d177bb1f.h5        # or: inline
    verification: {l2_errors: {u: 0.0105...}}
    approximation: {times: [...]}           # the solver's time/space/field tree
    reproduced: [{created: ..., by: {...}}] # each rerun that matched, bitwise
```

The top level holds nothing that is not the spec, apart from `ymf` and
`outputs`, so an archive is also a spec: it validates as one, and
`extends` can name it.

**Keys.** An output's key hashes its slice of the input, whole: the
`model` without its weak forms, the one weak form the discretization uses
(`from_weak_form`), the analytical solutions, the one discretization entry
it ran and its realization. Prose counts, so the key fingerprints the text
as well as the numbers. Changing anything in the slice changes the key.
Changing another discretization, another weak form, or the `vvuq` plan,
does not, so adding a formulation leaves existing outputs current.

*Migrating keys from before 2026-10-18.* Until then the slice held the
whole `model` block, every weak form included, so adding a weak form made
every output stale. No release wrote those keys. An archive that has them
needs no rerun: loading it recognises each output keyed the old way whose
input is otherwise unchanged and keeps it under its new key, with
`input.sha256` updated and `input.rekeyed_from` naming the old key. The
next write (any `ymf_run` of the archive) records the new keys. The
output's files keep their names, since an output records its own
(`storage`). An output whose input did change is still dropped, as it
would have been.

**Studies.** A discretization's `mesh: {cells: [4, 8, 16], levels: 1}`
(and its `discretization.dt`) may be a list. Each combination is one
*realization* and one output. Within the slice, the list is replaced by
the realization's value, so adding a mesh to a study leaves the keys of
the meshes already there unchanged.

**One archive per input.** `ymf_run poisson.ymf` writes
`poisson.archive.ymf`, beside one `poisson_<digest>.h5` and `.xmf` per
output. With `--inline` the arrays go in the archive itself instead.

**Make.** Running a spec, or its archive, computes only the outputs the
archive lacks. `--cells` and `--levels` override the spec's `mesh`, and the
archive records each override under `composition.overrides`. An archive
holding outputs of an *earlier* version of the input is refused, since its
spec could not reproduce them; `--prune` drops them.

**Reproduction.** `--check` reruns the outputs already present and compares
each with its record: the ADR form, the errors and every array, bitwise. A
match is appended to `reproduced`. A difference is refused, with the
differences listed (which arrays, how many values, by how much), unless
`--keep-different` keeps the rerun as a second output, `<key>~2`.

**Extending an archive.** A file can `extends:` an archive and override
anything. The outputs it inherits are kept only if their keys, recomputed
against the composed input, still match, and their `.h5` references are
rebased to the new archive's directory. See
[plane_poiseuille_refined.ymf](../examples/navier_stokes/plane_poiseuille_refined.ymf),
which adds a mesh to one branch's study: running it solves that mesh and
inherits the other eight outputs. Overriding the problem instead (μ, say)
inherits nothing, because no output solved the new problem.

**Viewing.** `ymf2xmf poisson.archive.ymf` writes one `.xmf` per output
(`--key` picks some). Each carries the realized spec and the output's
record, everything but its arrays, as the `YMF` information element.

In code:

```python
from ymf import closure
spec, outputs, dropped = closure.load("poisson.archive.ymf")   # or a spec
for key, name, realization in closure.planned_outputs(spec):
    print(key, "done" if key in outputs else "missing")
closure.write("poisson.archive.ymf", spec, outputs)
```

## Files on disk

The rest of this page is about the solver's form: what a solver writes for
one run, and what an output's `approximation` holds.

```text
run.h5     heavy data: node coordinates, connectivity, field values
run.ymf    the archive of record: YAML metadata pointing into run.h5
run.xmf    optional, derived from run.ymf by `ymf2xmf`, for ParaView/VisIt
```

The `.ymf` refers to datasets as `run.h5:/T_t3`, with the file path
relative to the `.ymf` itself, so the three files move together as a
directory. The `.xmf` refers to the same datasets; it holds no data of its
own.

An archive can also hold its arrays **inline**, with no HDF5 file at all;
see [Self-contained archives](#self-contained-archives-inline-values).

The `.xmf` is a *view* of the archive. A solver writes `.ymf` and nothing
else, and the `.xmf` is produced on demand. A solver that writes both
formats has to keep two representations consistent, and eventually won't.

## The `.ymf` document

A solver's document has three top-level keys:

```yaml
ymf_archive_version: 2        # refused on read if it isn't a version this ymf knows
domain:                       # the time/space/field tree -- see below
  times: [...]
extra:                        # optional: anything with no XDMF equivalent
  model: {...}                #   typically the problem spec that produced the run
  solution_paths: {...}
```

`extra` is free-form. The example archives carry the whole
`examples/heat_equation.ymf` problem specification in it, so the output
says what problem it solved. The archive writer doesn't interpret `extra`;
it stores it. When the run starts from a spec, prefer the archive of the
spec ([above](#the-archive-of-a-spec)), which puts the spec at the top
level and the solver's domain in an output's `approximation`.

Here is one time step of `heat.ymf` from
[`examples/write_archive.py`](../examples/write_archive.py):

```yaml
ymf_archive_version: 2
domain:
  times:
  - time: 0.0
    spaces:
      Mesh Spatial_Domain:
        topology:
          type: Triangle
          number_of_elements: 512
          data_item: {format: HDF, data_type: Int, precision: 4,
                     dimensions: [512, 3], data: 'heat.h5:/elements'}
        geometry:
          type: XYZ
          data_item: {format: HDF, data_type: Float, precision: 8,
                     dimensions: [289, 3], data: 'heat.h5:/nodes'}
        attributes:
        - name: T
          attribute_type: Scalar
          center: Node
          data_item: {format: HDF, data_type: Float, precision: 8,
                     dimensions: [289], data: 'heat.h5:/T_t0'}
        - name: q
          attribute_type: Vector
          center: Node
          data_item: {format: HDF, data_type: Float, precision: 8,
                     dimensions: [289, 3], data: 'heat.h5:/q_t0'}
  - time: 10.0
    ...
extra:
  model:
    name: Transient heat conduction, unit square
    ...
```

(The file on disk is block-style YAML throughout; flow style is used here
only to keep the listing short.)

## The domain model

The functions that build and check this tree are named for what it is in
the archive of a spec, an *approximation*: `new_approximation`,
`validate_approximation`, `canonicalize_approximation`,
`select_approximation`, `inline_approximation`, `rebase_approximation`,
`approximation_arrays`. The names they had before 2026-11 (`new_domain`,
...) are aliases, kept for one release, so that `domain` can mean the region
a problem is posed on. The solver file's `domain:` key is unchanged: it is
part of `ymf_archive_version: 2`.

A domain is plain dicts and lists — no classes — so it costs nothing to
build, gathers across MPI natively, and serializes directly.

The structure follows XDMF, so the conversion is a direct mapping, but the
*names* are YMF's own: keys are `lower_case_with_underscores` like
everything else in the format, and `ymf2xmf` supplies the capitalization
XDMF wants. (The correspondence was never one-to-one anyway —
`times`, `spaces`, `spatial_collection` and `attributes` as a list are
YMF's, with no XDMF element behind them.) Values that name a type —
`Triangle`, `Node`, `Scalar`, `Float`, `XYZ` — keep their capitals, which
is both the naming rule and what XDMF needs. An archive written with the
old capitalized keys still reads: they are folded on load.

```text
domain
└── times: [instant, ...]                      one per archived instant, in time order
    └── instant: {time, spaces: {name: space, ...}}
        └── space: the state of one finite-element space at that instant,
                   in one of two forms
            ├── uniform:  {topology, geometry, attributes}
            └── spatial:  {spatial_collection: [grid, ...]}   one grid per subdomain
                          grid = {name?, topology, geometry, attributes}

topology   {type, number_of_elements, nodes_per_element?, data_item}
geometry   {type, data_item}
attribute  {name, attribute_type, center, data_item}
data_item  {format: HDF, data_type, precision, dimensions, data: "file.h5:/dataset"}
         | {format: XML, data_type, precision, dimensions, include: "sidecar.txt"}
         | {format: XML, data_type, precision, dimensions, values: [1.0, 2.5, ...]}
```

**Why spaces inside each instant.** A solver writes one mesh per
finite-element space: a Proteus run with quadratic velocity holds both
`Mesh Spatial_Domain` (the linear base mesh) and `Mesh_c0p2_Lagrange` (same
elements, more nodes). 195 of the 814 Proteus archives surveyed when this
model was designed had two. The instants are the archive's own sampling of
the run, and every space is archived at every instant it exists at, so the
instant is the outer level: "which instants does this archive hold?" is
`[i["time"] for i in domain["times"]]`, and an appended record is one whole
instant. A space that is first archived late is simply absent from the
earlier instants. The key order of `spaces` is the order the spaces were
first archived in, and it is part of the format (a hot start depends on it).

XDMF nests the other way round (a temporal collection per grid type), so
`ymf2xmf` writes one temporal collection per space, in that order, and
`read_xdmf` joins them back into instants on time. For a space-by-space view
of a domain, `space_names(domain)` and `series(domain, name)`;
`time_collections(domain)` is the format 1 shape as a view.

**Format 1.** Until `ymf_archive_version` 2 the domain was a list of
`time_collections`, each `{name, data: [step, ...]}` with a step
`{time, <the space>}`. It is still read, in memory, as the transposed domain
(`transpose_collections`): steps of different spaces are joined on exact
time, a repeated time pairs up by occurrence (the later instant then replaces
the earlier, see below), and a space missing at a time is omitted from that
instant. Nothing is rewritten on disk. Code that built
a domain with `new_approximation(name)` / `add_collection` / `add_uniform_step(...,
collection=)` keeps working and is upgraded when the domain is validated or
written; `{"time_collection": {...}}` (singular) is accepted as before.

**Closed sets.** These fields take a fixed set of values, and anything else
is rejected when the archive is written:

| Field | Legal values |
|---|---|
| `topology.type` | `Polyvertex Polyline Polygon Triangle Quadrilateral Tetrahedron Pyramid Wedge Hexahedron`, the quadratic `Edge_3 Tri_6 Triangle_6 Quad_8 Quadrilateral_8 Tet_10 Tetrahedron_10 Pyramid_13 Wedge_15 Hex_20 Hexahedron_20`, `Mixed`, and the structured `2DSMesh 2DRectMesh 2DCoRectMesh 3DSMesh 3DRectMesh 3DCoRectMesh` |
| `geometry.type` | `XYZ XY X_Y_Z X_Y VXVYVZ ORIGIN_DXDYDZ ORIGIN_DXDY` |
| `attribute_type` | `Scalar Vector Tensor Tensor6 Matrix GlobalID` |
| `center` | `Node Cell Face Edge Grid` |
| `data_type` | `Float Int UInt Char UChar` |
| `format` | `HDF XML Binary` |

**Defaults.** `canonicalize_approximation()` fills every defaultable field
explicitly, and the file on disk is always canonical. The one default worth
knowing is that XDMF's default `Precision` is **4** bytes, which is wrong
for `float64`. Use `data_item_for()`, which reads the precision off the
array.

## Writing an archive

The constructor helpers build the dicts and apply defaults consistently.
`data_item_for()` is the one to reach for: it takes the array and derives
`dimensions`, `data_type` and `precision` from it, so the metadata can't
disagree with what's in the file.

```python
import h5py, numpy as np
from ymf.archive import (new_approximation, add_instant, uniform_grid, topology, geometry,
                         attribute, data_item_for, write_ymf)

domain = new_approximation()
with h5py.File("heat.h5", "w") as h5:
    h5["nodes"], h5["elements"] = nodes, elements          # mesh written once
    topo = topology("Triangle", len(elements), data_item_for(elements, "heat.h5:/elements"))
    geom = geometry(data_item_for(nodes, "heat.h5:/nodes"))
    for k, t in enumerate(times):
        h5["T_t%d" % k] = T = solve_to(t)
        add_instant(domain, t, {"Mesh Spatial_Domain": uniform_grid(topo, geom, [
            attribute("T", data_item_for(T, "heat.h5:/T_t%d" % k)),
        ])})

write_ymf(domain, "heat.ymf", extra=problem)    # the spec: model, solution_paths, ...
```

[`examples/write_archive.py`](../examples/write_archive.py) is the
complete, runnable version, including a vector field, a cell-centred field,
and a per-subdomain archive. [`examples/read_archive.py`](../examples/read_archive.py)
reads one back.

Reading is `domain, extra = read_ymf("heat.ymf")`. Each DataItem's `Data`
splits on its last `:` into a file (relative to the `.ymf`) and a dataset
path.

## Self-contained archives: inline values

A DataItem can hold its values itself instead of pointing at them, as
XDMF's XML format does. The `.ymf` and the `.xmf` derived from it are then
each complete on their own: no HDF5 file, no sidecar, and no HDF5
dependency for the solver that writes them. This suits small problems,
test cases, and solvers that would rather not depend on HDF5. For large
arrays, HDF5 remains the right choice; inline values are text.

```python
topo = topology("Triangle", len(cells), data_item_for(cells, inline=True))
geom = geometry(data_item_for(nodes, inline=True))
# or, without an array library:
geom = geometry(data_item([4, 3], values=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, ...], precision=8))
```

```yaml
data_item:
  format: XML
  data_type: Int
  precision: 4
  dimensions: [2, 3]
  values: [0, 1, 3, 0, 3, 2]
```

`values` is flat, in row-major order, as in XDMF's element text; nested
lists and arrays are flattened on the way in. The values are coerced to
the declared `data_type` (a non-integer under `Int` is refused) and their
count is checked against `dimensions`. `ymf2xmf` writes them as the
DataItem's text, one row per line, with floats written exactly, so a
`.ymf` → `.xmf` → `.ymf` round trip loses nothing. Inline and referenced
DataItems can be mixed freely in one archive.
`python examples/write_archive.py --inline` writes the examples this way,
and runs without h5py installed.

## Parallel output

There are two ways to write from many MPI ranks, and the archive represents
both:

- **Global arrays** (`uniform` steps): ranks write their slices of
  one global array per field, collectively. The archive has one grid per
  step, describing the assembled array. A rank holding only its own slice
  calls `data_item_for(local, ref, dimensions=global_shape, check=False)`:
  the array supplies the dtype, and the dimension check is skipped because
  the global shape is larger than the slice on purpose.
- **Per-subdomain** (`spatial` steps): each rank writes its own piece with
  its own local numbering, and the step is a `SpatialCollection` holding
  one grid per rank. Nodes on subdomain boundaries appear in more than one
  grid. `heat_split.ymf` in the examples is laid out this way.

For the per-subdomain case, `dump_grid()` / `load_grid()` turn one grid into
a YAML string and back. That string is what travels: Proteus gathers the
per-rank grid metadata as these strings and stores them in fixed-width HDF5
datasets. (Parallel HDF5 rejects variable-length strings, so the width is
agreed across ranks with an `allreduce` of the maximum length.)

## Meshes: facets, provenance and the cell type's order

A mesh is a grid: a document with one instant whose one space is the mesh
(proteus names it `Mesh Spatial_Domain`, as in its run archives). Two
optional keys, on a uniform space or on any grid of a spatial collection,
carry what only a mesh needs:

```yaml
topology: {type: Triangle, number_of_elements: 2, data_item: ...}
geometry: {type: XYZ, data_item: ...}
attributes: [...]
facets:
  topology: {type: Polyline, number_of_elements: 4, nodes_per_element: 2,
             data_item: ...}          # node numbers of each facet
  tags: {data_item: ...}              # one integer per facet
  view: global                        # or subdomain
provenance:
  tool: a mesh converter              # free text: the archive names no tools
  version: '0.1'
  files: [{name: square.msh, sha256: 3f5a...}]
  fingerprint: {method: ymf-mesh-1, sha256: 4631...}   # of the mesh itself
  extra: {...}                        # anything else the writer keeps
```

**Facets** are the tagged faces of the mesh (edges in 2D, points in 1D),
listed by their node numbers, with an integer tag each: **0 untagged, >0 a
condition**. The names of the conditions belong to the specification; the
mesh holds integers. A tag per facet, not per node, because a node at a
corner belongs to two faces that may carry different conditions. The facet
type follows the cell type and has the same order: `Polyline` facets for
`Triangle` and `Quadrilateral` cells, `Edge_3` for `Tri_6`, `Triangle` for
`Tetrahedron`, `Tri_6` for `Tet_10`, `Quadrilateral` for `Hexahedron`
(wedges and pyramids may use `Mixed`).
**-1 marks a face on the interface between two ranks.** It is the
partitioner's product, so a mesh as a whole (`view: global`, the default)
never stores it; one rank's piece (`view: subdomain`) may. `write_ymf`
refuses a -1 in a global view, and any tag below -1, when the tags are
inline; `ymf.mesh.check_facets(grid, base_dir)` reads tags held in an HDF5
file and also checks that every facet node is a node of the grid and every
facet a face of some cell.

**Provenance** says where the mesh came from: the tool, its version, and
each source file's name and SHA-256 (`ymf.mesh.file_provenance(tool, paths)`
computes them), so a reader can tell whether the mesh still matches the
files beside it. It takes no other keys; `extra` holds the rest.

**The fingerprint** identifies the mesh itself: `ymf.mesh.fingerprint(nodes,
cells)` is the SHA-256 of its coordinates (float64, three columns) and its
cells' node numbers (int64), in the input order, with the shapes and a tag
naming the method (`ymf-mesh-1`, recorded beside the digest so a later
definition can be told apart). A writer that stores the rows in another
order -- a partitioned run writing each rank's rows contiguously -- records
the digest of the input order, so it does not depend on the rank count. A
reader that is about to read data on a mesh (a restart, a gauge) recomputes
it: `ymf.mesh.check_fingerprint(grid, base_dir, digest=None)` returns the
recorded digest, None when there is none, and raises when the grid holds
another mesh; `digest` is the input-order digest the caller computed when the
rows are permuted. Coordinates are hashed exactly: the digest identifies
these numbers, not a mesh up to round-off.

**Geometry order is the cell type's.** `Tri_6` is a quadratic triangle and
`Tet_10` a quadratic tetrahedron; there is no separate order field to
disagree with the type (`geometry_order(type)` reads it off). A quadratic
cell lists its vertices first, in the linear type's order, then one node on
each edge, in the order of `QUADRATIC_EDGES`:

| type | edge nodes after the vertices sit on |
|---|---|
| `Edge_3` | (0,1) |
| `Tri_6` | (0,1) (1,2) (2,0) |
| `Quad_8` | (0,1) (1,2) (2,3) (3,0) |
| `Tet_10` | (0,1) (1,2) (2,0) (0,3) (1,3) (2,3) |
| `Pyramid_13` | (0,1) (1,2) (2,3) (3,0) (0,4) (1,4) (2,4) (3,4) |
| `Wedge_15` | (0,1) (1,2) (2,0) (3,4) (4,5) (5,3) (0,3) (1,4) (2,5) |
| `Hex_20` | (0,1) (1,2) (2,3) (3,0) (4,5) (5,6) (6,7) (7,4) (0,4) (1,5) (2,6) (3,7) |

This is VTK's order, which is what a viewer draws: ParaView's XDMF readers
pass the connectivity through unpermuted. Sources do not all agree with it.
A common mesh generator numbers the last two edge nodes of a 10-node
tetrahedron (2,3) then (1,3); proteus's own quadratic tetrahedron numbers
them (0,1) (1,2) (2,3) (0,2) (1,3) (0,3). A writer states its source's
convention as data and permutes:

```python
from ymf.mesh import reorder_cells, edge_midpoint_offsets
source = ((0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3))
cells = reorder_cells(cells, "Tet_10", source)          # columns 8 and 9 swap
assert edge_midpoint_offsets("Tet_10", nodes, cells).max() < 1e-12   # straight-sided sample
```

`edge_midpoint_offsets` is the check: on a straight-sided mesh every edge
node sits at its edge's midpoint once the order is right, and about half an
edge away when two are swapped.

`ymf2xmf` writes the grid as before; the facet list and the provenance are
not written to the `.xmf` (XDMF's `Set` is not supported, see
`docs/xdmf-model.yaml`).

## What the writer checks, and what it doesn't

YMF splits checking across a trust boundary:

- A **front-end** (`ymf.schema` + `ymf.units`, see
  [problem-specification.md](problem-specification.md)) validates input a
  human or an LLM wrote: schema, units, dimensional consistency. It runs
  once, before the simulation, and can afford to be slow.
- A **solver** trusts the validated input and writes the archive. On that
  path the checks are only structural and cost O(1) per field.

`write_ymf()` runs `validate_approximation()` by default. It checks required keys,
the closed sets above, and that no grid has two fields with the same name
and centering (viewers key fields by name within point data and within
cell data, so a duplicate silently hides the first; the same name cell-
and node-centred is fine).
`data_item_for()` and `check_dimensions()` compare the declared
`dimensions` against the actual array while it is still in hand. A
flattened declaration (`[N*k]` for an `(N, k)` array) is accepted; a
genuine mismatch is not. Errors name the offending field:

```text
data_item_for().dimensions: declared [81] (81 values) but the array has shape [25] (25 values)
times[0].spaces[Mesh].topology.type: 'Triangel' is not a known XDMF topology type. ...
```

The first of these is a real bug this check found in Proteus: a field
sized per mesh vertex (25 values) archived through a quadratic space that
declared 81. The archive had been written that way without any error.

The writer does **not** check units, physical meaning, or standard names.
That is the front-end's job.

## Viewing: converting to XDMF

```bash
ymf2xmf run.ymf                 # writes run.xmf beside it
ymf2xmf -v run.ymf -o view.xmf  # -v summarizes what the archive holds
ymf2xmf --show run.ymf          # summarizes and converts nothing
ymf2xmf run.ymf -c c0p2 -f u -s -1 -o last.xmf   # one space, one field, the last step
ymf2xmf -i run.ymf              # asks which collections, fields and steps
```

```text
run.ymf
  1. Mesh Spatial_Domain: 6 steps, t=0..50, Triangle topology, fields: T, q, side
wrote view.xmf
```

`-c/--collection` (a name or part of one), `-f/--field` and `-s/--steps`
(Python indices and slices: `-1`, `0:10`, `::5`) cherry-pick what the `.xmf`
describes; the `.ymf` is never changed. In code the same selection is
`ymf.archive.select_approximation(domain, collections=, fields=, steps=)`.

ParaView and VisIt open the `.xmf` directly. `extra` is carried into it as
a base64-encoded JSON `<Information Name="YMF" Value="..."/>` element, a
child of `<Domain>`, which the XDMF DTD permits
(`<!ELEMENT Domain (Information*, Grid+)>`). Viewers parse it and ignore
it. `ymf.xdmf.read_xdmf()` recovers both the domain and `extra` from an
`.xmf`, and the round trip is exact. `examples/read_archive.py` confirms
this on every run, and the example `.xmf` files have been opened in
ParaView 6.0.1, both the uniform and the per-subdomain one.

## Why pyyaml and not strictyaml

`strictyaml` is the right tool for documents people write (the problem
spec), and the wrong one for metadata a machine writes. Serializing a
realistic archive document (100 time steps × 16 ranks × 10 fields):

| serializer | time |
|---|---|
| `json.dumps` | 0.017 s |
| `xml.etree` (what Proteus did before) | 0.078 s |
| `pyyaml` `CSafeDumper` (libyaml) | 0.704 s |
| `pyyaml` `safe_dump` (pure Python) | 2.258 s |
| `strictyaml.as_document` | 18.778 s |

So the archive core uses pyyaml and prefers the libyaml C extension.
`require_libyaml()` lets a caller on a hot path fail loudly rather than
silently run 3× slower. YAML is also about 1.5× the bytes of the equivalent
XML. Proteus keeps the per-step cost O(1) by serializing each step's grids
as they are written and the full document once, at close.

## Use in Proteus

Proteus's 2.0 line (`main`, since the `ymf_io` branch merged) replaces its
hand-built XDMF XML with this model:

- Every field goes through one `write_field` call, which builds its
  `Attribute` + `DataItem`. Fields beyond the solution itself are declared
  by the physics class, which yields `ArchiveField`s from an
  `archiveFields` hook, rather than written by hand-built XML.
- Per-step, per-rank grid metadata is stored in the HDF5 file as YAML
  (`dump_grid`). At close, `assemble_domain()` builds one domain from it and
  writes `run.ymf`.
- The HDF5 root carries a metadata format version. Archives from Proteus
  ≤ 1.9, which stored XDMF XML fragments instead, are still read, so hot
  start and post-processing keep working on old output.
- Proteus writes no `.xmf`: `ymf2xmf run.ymf` derives one for viewers. A
  hot start takes the collection names and their order from the HDF5 file
  rather than from an `.xmf`; only a ≤ 1.9 archive, which never recorded
  the order, still needs the `.xmf` written beside it.

## Time outside, space inside

Decided 2026-10-25 (cekees), after being recorded as open on 2026-10-23. The
domain used to hold one temporal collection per function space, each with
its own list of instants, because XDMF does; it now holds one list of
instants with the spaces inside each. The reasons, the migration and the
Proteus changes are in
[design/time-outside-space.md](design/time-outside-space.md). In short:
the Proteus writer already refused a space missing at an instant; an
instant is now the unit of an appended record, so a killed run loses a whole
instant and never one space of it; and `append_step` no longer names
collections.

Proteus's HDF5 metadata version (`ymf_archive_metadata_version`, 2) is a
different number and did not change.

**One instant per time.** A hot start that reaches a time the archive already
holds replaces that instant (decided 2026-12-16): the replacement takes the
place of the old instant, whole (its spaces, none of the old one's), and the
domain records it as `replaced_instants: [{time, count}]`, `count` being the
number of earlier instants at that `time` that were discarded. A reader never
sees two instants at one time: `read_ymf` collapses a stream or a format 1
upgrade that has them, `validate_approximation` refuses a domain that does,
and `ymf2xmf` writes one grid per time. Times compare exactly, so two times that
differ in the last bit are two instants. A space first archived at a later
step is a key that first appears in a later instant; the instants before it
simply lack it.

## Limits

- Fields carry no units. The archive says what shape and type a field is,
  not what physical quantity it is. Today that information lives in the
  problem spec in `extra`.
- One level of spatial nesting: a space at an instant is a single grid or a
  flat collection of subdomain grids.
- `extra` is stored as-is and not validated.
- Format version 2 is written. Version 1 is read (and upgraded in memory); a
  reader refuses any other version rather than guess.
