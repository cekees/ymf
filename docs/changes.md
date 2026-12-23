# Closed gaps and the decisions behind them

The guides describe what YMF does. This page records the gaps that have been
closed, newest first, with the commit that closed each, so that nobody has to
rediscover why a thing is the way it is. Open gaps are in
[problem-specification.md § Known gaps](problem-specification.md#known-gaps).

## 2026-12

- **2026-12-23: the legacy model library (C50 capture round).** `src/ymf/library/legacy/` holds 50 strong-form specs captured from
  proteus's hand-written coefficient classes before those are retired: scalar ADR classes (linear and nonlinear VADR, Burgers,
  level set, eikonal, Richards with Mualem-van Genuchten, Brooks-Corey and J-Leverett laws, groundwater transport) and the model
  families (Navier-Stokes, Stokes-p, two-phase with VOF, moving mesh, k-epsilon, multiphase groundwater, heat transport; each with a
  2D companion for the solve test). Every spec names its legacy class and commit in its header and is evaluated against the legacy
  C routine in `proteus/test/capture`. `docs/legacy-model-families.md`, `legacy-numerical-flux-formulas.md` and
  `legacy-stabilization-formulas.md` record the equations of what has no spec yet, and the ymf gaps (interior flux words, DG
  diffusion, shock-capturing words, a gradient-dependent coefficient). `tests/test_library_legacy.py` checks that every spec reads
  and classifies. The specs ship as package data.

- **2026-12-20: the porosity convention of a Dirichlet face term (C18).** Proteus's pressure Dirichlet face term is `n (p_bc − p)`
  without the porosity, where the porous spec's `θ ∇p` implies `θ n (p_bc − p)`. A condition now states `porosity_face: omitted |
  included`; unstated is `omitted`, the convention of Proteus and of the engine's `vms_faces.h`. `split_problem` writes the word on
  every Dirichlet condition of a sub-problem that uses the porosity (`dambreak_porous.ymf`), nothing on a model without one. 5 new tests
  in `tests/test_porosity_face.py`.

- **2026-12-20: the two RDLS words (C18).** A sub-problem takes `interface_dirichlet` (Proteus's `freezeLevelSet = 0`: the weak
  Dirichlet reaction `S (factor/h_phi) D(εr, φs)(φs − φ)` holding the level set to its start value on the interface band, `S` the
  driver's per-solve switch) and `elliptic_redistancing` (`ELLIPTIC_REDISTANCING` 1, 2, 3: `nonlinear_potential`,
  `linear_reconstruction`, `nonlinear_reconstruction`, with the potential, the penalty `α`, the background dissipation and the
  reconstruction the driver supplies). Each is recorded by `split_problem` as plain data beside `pin` and `background_diffusion`,
  checked on load (words, ranges) and when split (the fields read, the unknown solved). The ADR form is untouched: `split_problem` of
  all 18 split discretizations of the fixtures hashes the same before and after (so with `freezeLevelSet = 1` and
  `ELLIPTIC_REDISTANCING = 0`, the words absent, `rdls_proteus` is today's byte for byte); 21 new tests in
  `tests/test_rdls_words.py`. The UFL emitter does not read them (a sub-problem's form is the eikonal one).

- **2026-12-20: boundary values in x, y, z and t, and a series in the UFL (C5 R2).** Checked what the readers accept: a
  Dirichlet, Neumann or Robin `formula` in `x y z t` (scalar or vector) already reached `adr_problem`, `split_problem` and the
  UFL emitter; now locked by `tests/test_boundary_values_x_t.py` and stated in problem-specification.md ("What a boundary value
  may depend on"). The one gap was a tabulated `series`, which the UFL emitter refused ("data a driver interpolates"): it is read as
  the piecewise-linear function of `t` it is (`ymf.symbolic.ufl.series_expression`: linear between samples, end values held), for
  Dirichlet and Neumann data of the whole discretization and of a sub-problem, with the numpy code for the driver. A series on a
  vector unknown is refused by name (one condition per component), as before. No existing form changes.

- **2026-12-20: run control (C5 R1, for `pro run SPEC.ymf`).** A discretization entry takes `run:` (`hot_start`,
  `hot_start_time`, `hot_start_mode`, `state`, `wall_limit`, `archive_all_steps`, `petsc_file`, `partition_type`),
  `step_control` takes `dt_init` and `dt_fixed`, and `solver` takes `nonlinear_atol` and `nonlinear_rtol`
  (`max_iterations` was there). Each key is one proteus option (problem-specification.md, "Run control"; the table is
  `ymf.vocabulary.RUN_KEYS`), checked on load with refusals by name. `run` is left out of an output's key; the other words
  change what is computed and are in it. No existing spec changes: hashes of every fixture's outputs are unchanged
  (full suite 1365 passed, 2 skipped before; 1384 passed, 2 skipped after, 19 new tests in `tests/test_run_block.py`).

- **2026-12-18: N1curl order 0 in the UFL (C53 close-out, d).** `forms()` reads `curl(curl(u)) + u = f` with a tangential
  Dirichlet condition (strong or weak symmetric Nitsche) in the lowest-order Nedelec space, the four specs of Proteus's
  `HcurlProblem` (copied into `tests/fixtures/ufl/hcurl_curl_curl_*.ymf`, built in pure UFL by `tests/test_ufl.py`). dolfinx 0.11
  vs `pro run` (Proteus 74640085), L2 |u-uh| / |curl(u-uh)|:

  | spec, cells | proteus | dolfinx (ymf UFL) |
  |---|---|---|
  | 2D strong 4 | 3.1204e-1 / 8.0728e-1 | 3.1161e-1 / 8.0728e-1 |
  | 2D strong 8 | 1.5651e-1 / 4.0622e-1 | 1.5645e-1 / 4.0623e-1 |
  | 2D strong 16 | 7.8294e-2 / 2.0342e-1 | 7.8288e-2 / 2.0342e-1 |
  | 2D strong 32 | 3.9150e-2 / 1.0175e-1 | 3.9149e-2 / 1.0175e-1 |
  | 2D weak 4 | 3.1228e-1 / 8.0731e-1 | 3.1153e-1 / 8.0730e-1 |
  | 2D weak 16 | 7.8331e-2 / 2.0354e-1 | 7.8287e-2 / 2.0342e-1 |
  | 2D weak 32 | 3.9166e-2 / 1.0188e-1 | 3.9149e-2 / 1.0175e-1 |
  | 3D strong 3 | 6.3051e-1 / 2.3634 | 6.3294e-1 / 2.3887 |
  | 3D strong 6 | 3.2445e-1 / 1.2110 | 3.2486e-1 / 1.2172 |
  | 3D strong 12 | 1.6348e-1 / 6.0861e-1 | 1.6355e-1 / 6.1008e-1 |
  | 3D weak 12 | 1.6352e-1 / 6.0913e-1 | 1.6355e-1 / 6.0993e-1 |

  Rates (u, curl u): proteus 1.00 / 0.99 to 1.00 in 2D, 0.96-0.99 in 3D; dolfinx 0.99-1.00 / 0.99-1.00 and 0.96-0.99 / 0.97-1.00. The
  2D differences are the weak penalty (Proteus's edge-circulation penalty against the same one as a face integral, at most 0.05 %);
  the 3D ones are the cube's tetrahedra (dolfinx's split differs from Proteus's), shrinking 1.1 -> 0.24 % in curl u. 1 and 4
  ranks give the same errors to every printed digit.

- **2026-12-18: the UFL on 4 ranks and on quadrilateral/hexahedral cells (C53 close-out, c).** No code change: Kovasznay
  `current` (triangles, metric reference and equilateral), Q2/Q1 and Q1/Q1 ASGS on quadrilaterals, and 3D Poisson on
  tetrahedra and hexahedra (P1/P2, Q1/Q2) give the same errors on 1 and 4 ranks to every printed digit (docs/ufl.md);
  `tests/test_ufl.py` builds the forms on quadrilateral and hexahedral domains (pure UFL, no dolfinx).

- **2026-12-18: `stabilization.metric: reference | equilateral` (C53 close-out, b).** The element metric of a metric tau: `reference`
  (unstated; the UFL is unchanged, hashes of F and J of five cases equal before and after) or `equilateral`, `G = K^T R^T R K`,
  the metric of the unit-edge equilateral simplex (Proteus's `SubgridError.metric_inverse_j`, cekees/proteus#445). A vertex
  permutation then leaves tau alone: dolfinx, one-cell triangle in 6 orders, tau_v spread 3.5e-1 -> 5.7e-16 through `forms()`
  (tetrahedron, 24 orders, 4.2e-1 -> 3.5e-16). Refused off simplices.
  Firedrake (docker `firedrakeproject/firedrake`, a mixed space's cell is a `CellSequence`: handled) = dolfinx with `equilateral` in 9
  of 9 series (Pe 1000 SUPG P1 and P2 and Kovasznay equal-order ASGS at 16, 32, 64 cells): identical to 7 digits (Pe 1000 P1 16 cells
  2.554744e-3 in both; Kovasznay 16 cells v_0 8.527263e-2, p 6.681847e-2), while `reference` differs by 3-19 % (Pe 1000 P1 16 cells
  2.631e-3 dolfinx, 2.404e-3 Firedrake).

- **2026-12-17: `stabilization.advecting_velocity` and the transposed SUPG/PSPG term in the UFL (C53 close-out, D13a).**
  ASGS reads `advecting_velocity: current | lagged | lagged_divergence_free` (the velocity of the test function's convective
  adjoint; checked on load, part of the schema, unstated = `current` in the UFL as in Proteus's kernel). `ymf.symbolic.ufl`
  adds `tau_v rho v_i R_{m,j} d_j w_i` for `current`: the adjoint of the conservative flux, which Proteus's kernel has
  (C51 round 4). Kovasznay equal order, dolfinx = Proteus to <= 0.02 % at 16 to 128 cells (was 5.5 % in v_0 and 11-15 % in p).
- **2026-12-18: `lagged` and `lagged_divergence_free` emit the same UFL (cekees's decision on #31; supersedes 438702d).**
  The strong residual is conservative, `div(rho a (x) v)`; for a frozen `a` its adjoint gives the test function `rho a.grad w +
  nu lap w + grad q` with no `div(a)` term (the reaction half `-rho div(a) w` of the split cancels the advective half). The
  words stay separate because Proteus tells them apart (RANS2P implements `lagged_divergence_free`, refuses `lagged`).
  438702d's term and its Kovasznay `lagged` numbers are void.
- **2026-12-16: the closure's relaxed equations are recorded (C42 round 10, item e; the last "not done" of round 5).**
  `ymf.dispersion.resolve` adds to each auxiliary an `equation` (`form: transport`, `relaxes_to`, `length`) and the block a
  `relaxation` summary, from what the roles already mean (written with the spec's own names), so `split_problem` and a reader
  see which equation each of hη, hw, hβ solves. No new key in a spec, no change to an archive's key; no closure/archive module
  edited (`dispersion.py` only). Read as "relaxed" = the hyperbolic relaxation of the dispersive family; the rate
  `LAMBDA_MGN` and the momentum sources stay the solver's. `tests/test_dispersion.py`.
- **2026-12-16: `trace`, normal/tangential components and `only` in one system are refused by design (C42 round 10, item d).**
  cekees's decision 5 (the round-9 decision for `trace`, extended). `adr_problem`'s message now names which of the three it is,
  why it has no meaning in one system, and points at `split_problem` on a split discretization; documented in
  problem-specification.md (boundary conditions). The old wording ("runs in a split discretization's solver") is gone from
  the message; four tests were reworded and `test_each_refusal_says_why_and_points_at_split_problem` added.
- **2026-12-16: the pin and the 1e-12 of RDLS (C42 round 10, item c).** `pin: {unknown, within}` on a sub-problem (dofs whose
  starting value is within `within` of zero keep it; a recorded constraint, not a weak-form term) and `regularize: {norm: {by:
  derivative_shift, width}}` (value exact, derivative `v/(norm(v) + width)`, Proteus's `dH` denominator). The shifted
  derivative `S ∇φ/(|∇φ| + 1e-12)` is printed as the generator's hand-written one. `tests/test_pin_and_norm_shift.py`.
- **2026-12-16: RDLS background diffusion as a word (C42 round 10, item b).** `stabilization: {background_diffusion: {factor,
  of, beyond}}`: the viscosity `factor h_e` where `|of| > beyond`. Resolved by `ymf.stabilization` (all three keys required, factor
  >= 0, not for the graph/entropy methods), checked on load, carried by the archive; `split_problem` adds the numpy `coefficient`
  and `mesh_symbols: [h_e]` to the sub-problem's `stabilization`, byte for byte the expression the C19 generator wrote
  (`make_inputs.rdls_proteus`); the UFL emitter refuses it. `tests/test_background_diffusion.py`.
- **2026-12-16: the cut-cell word reaches the iterate (C42 round 10, item a).** `regularize: {heaviside: {by: exact_cut_cells}}`
  accepts an argument that adds the sub-problem's unknowns to its fields with constant coefficients (`heaviside(φ + φc)`,
  MCorr's `useExact`). `split_problem` reads two per-point fields `via: driver`, `H_φ_φc` and the surface Dirac `D_φ_φc`
  (`derivative_of: H_φ_φc`), with `r = (H - χh) θ` and `dr = D θ` by the chain rule, and records `derivative: surface_dirac`.
  A non-linear argument, a coordinate or a gradient is refused by name. The C19 generator's `exact_iterate` wrote this by hand
  (HANDOFF 12-12). `tests/test_driver_fields.py`.
- **2026-12-09: a spec as UFL forms (C53 round 1).** `ymf.symbolic.ufl.forms(doc, discretization)` writes the ADR
  classification as a UFL residual `F(u; w)` and `J = derivative(F, u)` (extra `ymf[ufl]` = `fenics-ufl`, pure Python):
  Galerkin (backward Euler, steady without a time interval, Dirichlet as data, Neumann and Robin as boundary
  integrals), and the stabilization the spec states: SUPG for a scalar equation, ASGS (SUPG/PSPG) for velocity-pressure,
  with Proteus's metric or element-size tau, `lagged`, and residual shock capturing (scalar). Entropy viscosity, FCT,
  graph viscosity, `exact_cut_cells`, split sub-problems, `mprans` kernels and weak (Nitsche) Dirichlet are refused by
  name. dolfinx on the same meshes agrees with Proteus's `ADRProblem` to 4 digits for Galerkin and scalar SUPG and
  differs by 1-3% (velocity) and 3-15% (pressure) for equal-order SUPG/PSPG, with the same rates (docs/ufl.md,
  `tests/test_ufl.py`).
- **2026-12-08: two words a kernel generator constructed by hand (C19 row E).** (1) `lags: {θ: {via: driver, at:
  current_step}}`: a coefficient of the model the solver supplies at each point (Proteus's `q_porosity`) in place of its
  formula; the split reads it as a known field. (2) `regularize: {sign: {by: exact_cut_cells}}` (and `heaviside`): the
  cut-cell sign of Proteus's `useExact`, a field `H_a` per point the solver supplies (`via: driver`), `sign` = `2 H_a - 1`;
  width optional and unread; an unknown as argument refused. Both are new keys/words, no existing spec changes
  (`tests/test_driver_fields.py`). The C19 generator's `make_inputs.py` wrote both by editing the split's JSON.
- **2026-12-06: a split discretization's output owes its weak form; the meaning of `lagged` (C51 round 2).**
  `ymf.state.owes_weak_form` exempted an output with no `adr_to_discrete` (a split discretization's
  `transformations.dispatch`); proteus's dispatcher now records the weak form it solves per sub-problem
  (`discrete_to_weak.weak_forms`), so such an output owes one too, and `reached(doc, weak_forms=True)` keeps an archive
  at `discretized` while one lacks it. The loader's check still does not ask: an old archive that declares `closed`
  still loads. No schema change. `stabilization.lagged` has a stated meaning (problem-specification.md, Stabilization):
  the advective velocity in tau is the previous time level's; the residual, the adjoint terms and the other arguments of
  tau keep the current iterate. Before it read "the subgrid error taken from the previous step", which names a proteus
  class's lag that freezes more than that.
- **2026-12-04: a gauge's time window.** A point, line or line-integral gauge carries `active_time: [t0, t1]` (a deck's
  `activeTime=(t0, t1)`): it samples only in that window, and none means the whole run. Checked on load: two numbers, t0
  less than t1; a boundary-integral gauge takes none (Proteus's force history files have no window). Before this a spec
  with a gauge that starts late wrote the rows before it too (Proteus's Torino-style gauges start at t = 0.01).
- **2026-12-04: a weak form states its stabilization as terms; closed needs the weak form that was solved (C51 round 1).**
  A weak form said its stabilization in one word (`stabilization_method: SUPG/PSPG`) and a prose line in `bilinear`: no
  tau, no constants, no shock capturing, no lag. It may now carry a `stabilization:` block (`method`, `tau`, `lagged`,
  `shock_capturing` as in a sub-problem's, and `tau_formulas`, `constants`, `symbols`, `terms`), checked on load and
  readable as a resolved block with `ymf.stabilization.of_weak_form`; every existing weak form validates unchanged
  (`tests/test_weak_stabilization.py`). `ymf.state.reached(doc, weak_forms=True)` (what `closure.write(..., weak_forms=True)` uses; a writer that does not record the weak form, an older proteus, keeps the state it always reached) keeps an
  archive at `discretized` while an output made from an ADR form (`transformations.adr_to_discrete`) records no
  `transformations.discrete_to_weak`; the loader's check does not ask, so an old archive that declares `closed`
  still loads. An output with no ADR form (a split discretization's dispatch) owes none yet.
- **2026-12-02: a part of a boundary and a Cartesian component in one ADR system.** `adr_problem` refused any
  condition with a `part` or a Cartesian `component` ("runs in a split discretization's solver"), so a scalar ADR spec
  could not set a Dirichlet value on part of a side. Its `dirichlet`, `neumann` and `robin` entries now carry `part`
  (boolean code using `tol`) when the condition has one and `excluding` (a list of codes) when it has none and other
  conditions on its variable, on an overlapping component, claim parts of its region: the same words `split_problem`
  gives, with the same rule (an entry holds where its region does and, if it has a part, the part does, or, if it has
  none, none of the excluded ones do). A vector's `x`, `y`, `z` component is the entry of that component alone
  (`v_0`, ...), its value a scalar. No entry of a spec without a part or a component gains a key (checked over every
  example that is one ADR system). Still refused in one system: the normal and tangential part of a vector, `only`,
  and `trace` (another sub-problem's boundary values: one system has none, so it does not fall out and stays a split
  discretization's).

## 2026-11

- **2026-11-30: a weakly imposed Dirichlet condition and a stated quadrature degree.** `adr_problem` refused any
  condition with `imposed: weak` ("runs in a split discretization's solver"), so the 1.x Introduction notebook's
  `Diffusion_SIPG_exterior` Poisson problem could not be a spec. A weak Dirichlet condition on a whole variable now
  reaches the plain data: its `dirichlet` entry gains `imposed: weak` and, only when the spec states them, `penalty` (the
  constant in `penalty / h`) and `form` (`symmetric`, `nonsymmetric`, `incomplete`); a strong condition's entry has no
  new key, so every existing spec gives the same plain data. A weak condition that is not Dirichlet is refused by name;
  restricted conditions (`component`, `only`, `part`, `trace`) still belong to a split discretization. The quadrature
  was not in the spec (a solver picked degree 2k + 2, the 1.x cells use 3, and the two solves differ by about 3% in L2
  error): a discretization of the mesh method may now say `quadrature: {degree: 3}`. It is validated (a positive
  integer; only the mesh method has one), read by `ymf.discretizations.quadrature_degree`, and part of the input, so a
  different degree is a different output. Found writing the notebook's linear Poisson example as a spec.

- **2026-11-28: a nonlinear potential, `∇·(−a∇φ(u))`.** The Kirchhoff form of a nonlinear diffusion equation (`φ: u² +
  10u`, a coefficient that names the unknown, or the same written under the gradient) was refused: "the potential u**2
  is not an unknown". `classify` now gathers the terms of one unknown's gradients (`Space.d` splits `∇(u² + 10u)` into
  `∇(u²) + 10∇u`) back into one tensor and one potential, scaled so the potential's last term in sympy's order (the
  highest power) has coefficient 1, and refuses terms whose tensors are not multiples by a number, or a potential of
  more than one unknown or of the coordinates. The ADR form's diffusion entry then carries `potential: {phi, dphi,
  depends_on}`; a potential that is the unknown itself reads as before (no key), so every existing spec gives the same
  plain data. The named form substitutes a coefficient of the state that sits under a second derivative (it is a
  potential, which a known field cannot be) and keeps `phi` in its diffusion slot; `ymf.units` takes the potential's
  dimension from its expression. Found writing the 1.x Introduction notebook's nonlinear Poisson problem as a spec.

- **2026-11-25: C42 round 7, `reference` optional at `beta` 1.** `missing()` asked for `shock_capturing.reference` of every
  stated shock-capturing block, though a `beta: 1` kernel (the classical `factor |R|/sqrt(∇uᵀ G ∇u)`, proteus's RDLS)
  never reads it. It no longer does when `beta` is stated as 1 (any spelling: `beta`, `sc_beta`); stating a reference
  there is still allowed and checked (positive), and any other or unstated `beta` still needs it. Nothing is defaulted.

- **2026-11-25: C42 round 7, a boundary value from another sub-problem's trace.** NCLS's inflow penalty is written
  against RDLS's face values (C19 gap note G8), which a condition could not say: its value was an expression. Now a
  Dirichlet, `inflow` or `characteristic` condition may give `trace: {of, via, at}` instead of a value; `split_problem`
  carries it to the sub-problems that solve the variable (not `via` itself) and refuses a `via` that is not in the
  discretization or a `current_step` read of a later sub-problem. It is part of an archive's key.

- **2026-11-25: C42 round 7, `atan`.** santos_step's bed, `0.1 (0.5 + arctan(x/0.075)/π)`, could not be written (`atan`
  was not a function of the notation). Now `atan(e)` parses, prints back (the printer's round trip), is `numpy.arctan`
  in code, and differentiates (the bed slope in the momentum equation). Fixture `santos_step.ymf`: the deck's solitary
  wave over the step, dispersive, with its own hw. One test that used `atan` as its example of a function with no
  notation now uses `asin`.

- **2026-11-25: C42 round 7, a state on part of a boundary.** The SWFlow decks impose their inflow node by node on
  part of one boundary (`X[0] == 0`) and on one Cartesian component (`x_mom`, `y_mom`), which a spec could not say: a
  `component` was the normal or tangential part only (it needs the side's orientation), and a condition held on its
  whole region. Now a condition may carry `part`, a predicate like a region's `where`, and there it replaces the
  region's conditions on the same variable without a part on an overlapping component; a `component` may be `x`, `y`,
  `z`; and predicates take comparisons (`x = 0 and 0.4 ≤ y ≤ 0.6`). `split_problem` gives `part` and `excluding`
  (codes), so a reader applies each entry as written. Fixtures: `transcritical_bump.ymf` (the deck's three conditions)
  and `obstacle_inflow.ymf` (obstacle_flow's boundary on its box: the outflow set with the state on x = 0).

- **2026-11-18: 0.3.1, a stabilization without a method (C42 round 6).** ymf 0.3.0 required `method` in every
  `stabilization:` block, so proteus's RDLS block (`stabilization: {shock_capturing: {factor: 0.9, lag: false}}`, read
  as a free map by ymf 0.2) no longer loaded, and `test/dispatch` broke on every proteus PR. Now `method: none` is a
  word (no residual-based method; it reads only `shock_capturing`), the bare `stabilization: none` says a sub-problem is
  not stabilized at all (MCorr, PresInc), and a block that states only `shock_capturing` loads and means exactly
  that, `method: none` plus that shock capturing; ymf picks no method for it and fills in no key. `tau` or `lagged`
  without a method are refused (they belong to one). `ymf.stabilization.missing(block)` still lists what a reader that
  must not guess needs: under `none` an unstated `shock_capturing` is not missing (the word says there is none), a
  stated block must be complete (`beta`, `reference` for RDLS's). A spec written before 2026-11-17 loads unchanged:
  proteus's own `test/dispatch/dambreak.ymf` and `two_phase_level_set.ymf` (`cekees/main` b9d98f5d) are fixtures
  (`tests/fixtures/proteus_dispatch_0_2/`), loaded, resolved and round-tripped through an archive with the same key.
  Suite 1032 -> 1048. What proteus's RDLS actually applies (SUPG with `tau: metric`, not lagged, and a classical
  `beta` 1 shock capturing) is in `HANDOFF_2026-11-18_ymf-r6.md`: the old block was incomplete, not wrong to load.

- **2026-11-17: C42 round 5, the formulation a generator and a dispatcher read (C19 spike report, C5 step 4 part 2).**
  The generator spike could not generate what the spec did not say (stabilization, shock capturing, lagging, boundary
  kind, porosity) and C5 could not state a dispersive model or a mesh of a box that is not square. Now the spec states
  each, checked on load, carried by `split_problem`, and part of an archive's key: `stabilization: {method, tau, lagged,
  shock_capturing: {factor, beta, reference, lagged}}` (`ymf.stabilization`; proteus's `lag`, `sc_beta`, `sc_uref` are
  aliases; nothing is defaulted); `lagged_coefficients: {name: previous_step | previous_iterate}`; `imposed: strong |
  weak | none` with a weak condition's `penalty` and `form` (`ymf.boundaries`; the kind of an alias goes to its Dirichlet
  part; `split_problem` gives every condition its `kind`); a two-phase model with a `porosity` coefficient
  (`dambreak_porous.ymf`) and `coefficient_roles` in each sub-problem's record; `dispersion: {closure:
  hyperbolic_relaxation, closes, auxiliaries}` with the roles `relaxed_depth`, `relaxed_divergence`, `relaxed_bed_flux`
  (`ymf.dispersion`; coefficient roles `dispersive_pressure`, `dispersive_bed_force`); `mesh: {cells: {x: 80, y: 40}}`
  (`cells_per_axis`). One fix on the way: `_used` read the function `sign` as the coefficients `s i g n` and put the
  gravity among RDLS's. Not done, listed in the handoff: a condition whose value is another sub-problem's trace, the
  relaxed equations of the closure, `atan`, a state imposed on part of a boundary.

- **2026-11-16: C42 round 4, the spaces vocabulary (C8's choices).** A `finite_element` entry stated only family and
  order; C8 (proteus FemTools rounds 1-5) added the basis, the node set, the Bernstein operator and the geometry order as
  choices a run depends on. `ymf.spaces`: `basis` (`lagrange`, `bernstein`, `monomial`), `nodes` (`gll`, `equispaced`),
  `bernstein_operator`, and `geometry_order` beside the spaces, each checked on load (nodes only with a Lagrange basis,
  the Bernstein operator only with a Bernstein basis, the vector families RT/BDM/RTF/N1curl take neither, lowest orders
  RT0, BDM1, N1curl0, geometry order >= 1); `resolve` fills the defaults proteus uses (`lagrange`, `gll`, exact
  Bernstein conversion, affine geometry), so two spellings of one space resolve equal. `implemented_in_proteus` records
  what FemTools has (information, never a refusal). Existing specs are unchanged. proteus CI installs ymf from
  `proteustoolkit/ymf@main`, so proteus sees this only after the ymf merge.

- **2026-11-08: C42 round 3, the words a dispatcher maps (C5 decisions
  16, 18-21 of 2026-11-06).** proteus's DispatchTable coined the labels it
  matched on; they are `ymf.vocabulary` now, stated by the spec, checked on
  load, and the derived ones (a model's `family`, each sub-problem's
  `role`) written by closure without counting towards a key. Renamed where
  ymf had a better word, the old one kept as an alias: `vbdf` -> `bdf2`,
  `SSP_RK3` -> `ssp_rk3`, `shock_capturing` -> `residual_shock_capturing`,
  `pressure_initial` -> `pressure_spin_up`, `entropy_viscosity_cE` ->
  `entropy_viscosity_coefficient`. Coefficients carry a `role` (`density`,
  `gravity`, `bed_elevation`, ...), so a solver stops looking them up by
  name. `linear_solver: direct | iterative`, shared by every solver path. A
  condition on a phase indicator no sub-problem carries (χ with no VOF) is a
  condition on its level set's sign, so CLSVOF gets the atmosphere's air
  inflow. Three fixes: an archive's spec part reads back as written (`1.0e6`
  had come back `'1000000.0'`, another input digest: `--check` broke); a
  power of a sum keeps its decimals on sympy 1.13 (`(x − 47.5)²` had become
  `2256.25 (0.0210526 x − 1)²`); `extends` pairs `initial_conditions` by
  `field`.

- **2026-11-06: `hypot(a, b)` in the notation.** C5 step 2 (proteus runs a
  split discretization from the spec and compares it bitwise with the deck):
  the dam break's initial signed distance written `sqrt(max(x − 1.2, 0)² +
  max(y − 0.6, 0)²) + …` rounds twice, and differs from
  `damBreakLevelSet.py`'s `hypot` by one ulp at 2 of the 109 nodes of its
  stored mesh, so no run from the spec could match the deck from t = 0.
  `hypot` is sympy's `codegen.cfunctions.hypot` (differentiable, printed as
  `numpy.hypot`); `hypot(a, 0)` is `|a|` exactly, so
  `hypot(max(x − 1.2, 0), max(y − 0.6, 0)) + min(max(x − 1.2, y − 0.6), 0)`
  is the deck's three branches to the last bit.
- **2026-11-05: a mesh records its fingerprint; a discrete domain loads from
  a spec file.** cekees, 2026-11-05 (C7.1 round 2): store the mesh's
  fingerprint in the archive so a restart or a gauge can check the mesh
  before reading. `provenance(..., fingerprint=)` records `{method:
  ymf-mesh-1, sha256}`; `ymf.mesh.fingerprint`, `grid_fingerprint` and
  `check_fingerprint` define and check it (bytes in `archive-format.md`).
  Two gaps proteus found posing a `discrete` domain from a spec file: the
  strict schema now takes `attributes` and `provenance` on it (`ymf.domain`
  already did), and its inline arrays, which strictyaml reads as text, are
  typed by each item's `data_type` on load (`ymf.domain.type_discrete_block`);
  the archive itself still refuses text where it expects a number. An
  inline mesh stored with three coordinates (XYZ) is posed in its
  `dimension`; it was posed in 3D, which proteus solved with a nan error.
- **2026-11-05: the wet/dry cutoff (C42 round 2).** The last
  regularization the model-family note lists (§ 3.1 item 5, `u = q/h` at
  `h = 0`): `regularize: {inverse: {by: wet_dry_cutoff, of: h, width: hε}}`
  reads each negative power of `h` through SW2DCV's `one_over_hReg`. The
  shallow-water numerics fixture binds `hε` (`meaning: dry_depth`, the
  solver's `1e-5 max(h0)`) and uses it; exact above `hε`, so Torino's drag
  and porosity still match the deck to 1e-12.
- **2026-11-05: the plain data keeps a coefficient of the state by name
  (C42 round 2).** § 7 of the model-family note: substitution is enough for
  a runner, but the generator (C19) and the dispatcher want `ρ` as one
  inline function of the state. `adr_problem` and `split_problem` now give
  each coefficient of the state its `inline` code and `uses`, and `named`
  (`order` and the slot values over the names) beside the substituted
  `adr`. Additive, and absent without coefficients of the state; an archive
  Proteus wrote for such a spec before this reports "the ADR form differs"
  under `--check`, because `ymf_run` records the whole `adr_problem`.
- **2026-11-05: closure writes out the split and names the coefficients of
  the state (C42 round 2).** The same reasoning as the alias expansion: a
  closed dam break said `φ: previous_step` and left the sub-problems'
  solvers, regularizations and carriers to `split_problem`'s defaults, and
  said nothing of which coefficients follow the state. `ymf.explicit`
  (closure.write, closure.input_slice) now writes each sub-problem's
  `for`, merged `solver` and `regularize`, and its lags as `{of, via, at,
  carried_by}`, and gives every coefficient whose formula names an unknown
  `depends_on`. The names are read without sympy (`ymf.names`, the
  notation's tokenizer moved out of `ymf.symbolic.notation`, with the
  parser's rule for a run of letters), so the core closes a spec as the
  front end does. `depends_on` is checked on load and left out of the key;
  split specs re-key (the dam break and shallow-water fixtures; no solver
  ran them), every other spec keeps its keys and, without coefficients of
  the state, closes to the same document.
- **2026-11-04: aliases expand into the abstract forms, and closure records
  the expansion.** cekees's review note: `slip`, `open`, `inflow`,
  `characteristic` and condition sets had their meaning only in code
  (`split.py`, `units.py`, a solver's dispatch), so a closed spec saying
  `type: slip` did not say what was solved. `ymf.conditions.ALIASES` now
  defines each alias as Dirichlet/Neumann/Robin components on a variable or
  its `normal`/`tangential` part, `only` where the flow or the
  characteristics enter where it applies; `expand` writes them out, with
  `expanded_from`, removing `condition_sets` and `boundary_sets`.
  `closure.write` writes the expansion and `closure.input_slice` keys by it
  (a spec without aliases keeps its keys); `adr_problem`, `split_problem`
  and `ymf.units` read only the expansion. New condition keys: `component`,
  `only`, `imposed` (strong or weak, per condition, C12), `expanded_from`.
- **2026-11-04: `discrete` domains are posed (D4).** A mesh as ymf stores
  one (`topology`, `geometry`, and the tagged `facets` and `provenance` of
  cekees/ymf#6) is a domain: `adr_problem` poses it whole, with bounds from
  its inline nodes (or `bounds`, or the solver's, for nodes in a file), its
  boundary regions by facet tag and `mesh: {levels}` only; periodic is
  refused. The design note, decided 2026-11-04, lands as
  `docs/design/domains-beyond-box.md`.
- **2026-11-04: `file` domains are posed (D2, D3).** `adr_problem` carries
  a file domain whole (`domain.region`) for the solver to read. Optional
  `bounds: {lower, upper}` set the box; without them `lower` and `upper`
  are None and the solver takes them from the mesh (posing follows meshing
  for this kind alone), and the dimension must be given. A mesh file
  (`2dm`, `3dm`, `hex`, `tetgen`, `ymf`) fixes the mesh: its discretization
  gives `mesh: {levels}` only, keyed `levels=L`, and a mesh size is
  reported as lacking; `gmsh_geo` is meshed by `h`. `ymf.discretizations`,
  `ymf.closure.realizations` and `ymf.state` take the domain for this
  (optional; without it a mesh needs a size, as before). Periodic
  conditions on a file domain are refused.
- **2026-11-04: periodic conditions on a `piecewise_linear` region (D3).**
  Refused before ("periodic faces are a box's"). Allowed now when, on each
  periodic axis, the region's boundary segments (2-D) or facets (3-D) on the
  lower face translate exactly onto those on the upper face (as point sets,
  to 1e-8 of the box); otherwise refused with the count of pieces without a
  partner. `ymf.symbolic.problem.periodic_faces_match`, used by both
  readers. The solver's part (no boundary points added by the mesher, a
  partner check after meshing) is Proteus's companion PR.
- **2026-11-04: boundary regions by tag (C27 Phase 5, decision D1).**
  `boundary_regions` entries take `tags: [ints or names]` instead of
  `where`, exactly one of the two; names resolve through the domain's
  `boundary_tags`. `adr_problem` and `split_problem` give a tag region as
  `flags` and no `where`. Checked on load: one of the two, every name
  resolves, no tags on a box, a periodic region uses `where`.
- **2026-11-04: the shallow-water family.** `tests/fixtures/shallow_water`:
  the model (depth and discharge; porosity, Manning friction and
  Darcy-Forchheimer drag as coefficients of the state; `wall` and
  `outflow` condition sets), Proteus's numerics (SW2DCV as one sub-problem,
  its algebraic scheme in the free-form `discretization` block), a lake at
  rest over a bump, and the Torino flume (dam break down a 3 % slope into a
  rod canopy, from `torino_flume/dswe/torino.py`). The second family
  needed no new schema: what two-phase flow added covers it.
- **2026-11-04: boundary conditions in `split_problem`.** Each sub-problem
  carries the conditions it imposes, in `adr_problem`'s plain-data shape
  (`where` code, per-component values, series, robin parts, periodic axes),
  for every kind: those on its own unknowns, and those on a coefficient its
  introduced unknown carries. In the dam break: flow gets the free-slip
  walls, `p = 0` and an open `v` on top; VOF gets air flowing in through
  `χh`; the level-set solves get none, as Proteus's `setAtmosphere` sets
  none for them.
- **2026-11-03: gauges.** `model.gauges` in the shape the force-history
  plan (C22, step 4) set out: `point`, `line` and `line_integral` gauges of
  named fields, and `boundary_integral` gauges of wetted area, forces and
  moments per boundary region, with `sample_rate` and `file`. What each kind
  needs is checked on load. Also: a reference error now says "an analytical
  solution", not "a analytical solution".
- **2026-11-03: condition sets.** `strong_form.condition_sets` names bundles
  of conditions without a region (a model's `free_slip`, `atmosphere`), and
  `strong_form.boundary_sets` applies them to regions. They are a separate
  key rather than a `set:` entry among `boundary_conditions` because
  strictyaml cannot accept either of two mapping shapes in one list, and
  making a condition's keys optional would lose the schema error that names
  the file holding an incomplete one. `ymf.boundary_conditions` expands
  them, and `adr_problem`, `ymf.units` and the load-time checks all read
  through it; a condition written out replaces a set's member for the same
  region and variable.
- **2026-11-03: `slip`, `open`, `inflow`, `characteristic`; conditions on
  a coefficient.** The boundary kinds two-phase flow and shallow water need:
  a free-slip wall, an open boundary (C12's declared open boundary), a value
  imposed where the flow enters, a stage imposed through the incoming
  characteristics. A condition may name a coefficient of the state (`χ`).
  Conditions are now checked on load: the region exists, the variable is an
  unknown or a coefficient, `slip` is on a vector, and a value is given
  exactly when the kind takes one. `ymf.units` checks `slip`, `inflow` and
  `characteristic` like `dirichlet`. `adr_problem` refuses the four kinds
  and conditions on coefficients, naming the solver they are for.
- **2026-11-03: each sub-problem classified on its own
  (`ymf.symbolic.split.split_problem`).** The plain data of a split
  discretization, one ADR form per sub-problem. Its own unknowns are
  unknowns; what it reads from the others is a known field (a function of
  the coordinates and time, written by name, its gradient
  `grad_<field>_<axis>`), and must be declared in `lags`; a coefficient
  lagged via the sub-problem that carries it is replaced by the carrier.
  `binds` are substituted (a symbol with only a meaning, `h`, stays a
  parameter the solver supplies), and `regularize` smooths `heaviside` and
  `sign` exactly as Proteus does (`gf.H`, `gf.D`, `2 H_ε − 1`). Schema:
  a sub-problem's `for` and `regularize`, a lag's `of`. The two-phase dam
  break classifies in all five sub-problems: flow as variable-density
  Navier-Stokes with ρ and μ from VOF's carrier, VOF and the level set as
  transport in the lagged velocity (`v·∇φ` is a Hamiltonian in `φ` alone
  there), redistancing as an eikonal Hamiltonian, mass correction as a
  regularized reaction-diffusion.
- **2026-11-03: coefficients of the state keep their names.**
  `adr_problem` lists each coefficient that follows the state under
  `coefficients`: its numpy code, `depends_on`, and its derivative in each
  unknown it depends on (`sharp: true` instead, for `heaviside` or `sign`
  of an unknown). The ADR form keeps them substituted, so a solver of one
  system is unaffected; the names are for a generator or a dispatcher. A
  problem without such coefficients has no `coefficients` key, so its
  record is unchanged.
- **2026-11-03: a discretization may be split into sub-problems.**
  `subproblems:` (solved in order each step: what each `solves`,
  `enforces`, `introduces`, `lags`, `writes_back`, with its own space,
  time integration, stabilization and a `solver` that refines the
  entry's), `binds:` (symbols such as `h` and `ε = 1.5 h` that the
  discretization supplies), `regularize:` (sharp functions made smooth) and
  `step_control:`. The structure and every name are checked on load
  (`ymf.references`); `ymf.discretizations.subproblem_solver` gives a
  sub-problem's effective solver. Classification per sub-problem is not
  done yet. Splitting is not a new `method`: a split discretization is
  still a mesh one, and its studies and output keys work as before.
- **2026-11-03: `heaviside`, `sign`, `min`, `max`, `norm`, `sym`.** The
  two-phase model writes `χ = heaviside(φ)`, its initial signed distance
  with `min`, `max` and `sqrt`, its viscous stress with `sym(∇v)`;
  shallow-water friction uses `norm(q)`. They parse, print back
  (`to_notation`), and become numpy code (`min`/`max` as nested
  `numpy.minimum`/`numpy.maximum`, not `functools.reduce`). The derivative
  of `heaviside` or `sign` is a Dirac delta, which has no value at a point:
  where the ADR form needs one (a sharp function of an unknown), it is
  refused with a message saying the discretization must regularize it.
- **2026-11-03: named equations.** `strong_form.equations` takes
  `{name, for, equation}` beside bare strings. Bare strings are still
  ordered like the unknowns; with `for` on every equation the order written
  stops mattering. Names merge across `extends` like every other named
  list, and are what a discretization's sub-problems will cite. Checked on
  load: a name used twice, `for` naming something that is not an unknown,
  two equations for one unknown, `for` on some but not all, and (outside an
  abstract file) an unknown no equation is for. `ymf.equations_in_order`
  is the one reader, shared by `ymf.symbolic` and `ymf.units`.
- **2026-11-03: a coefficient's formula may name the unknowns.** A
  coefficient could be a formula in the coordinates, time and the other
  coefficients; one that named an unknown was "could not be resolved". Now
  it may: a state-dependent density, conductivity or friction law is a
  coefficient whose formula names the unknowns, substituted into the
  equations so the ADR form carries the dependence and its derivatives.
  Decided by cekees for the model-family work (two-phase level-set flow:
  `χ = heaviside(φ)`, `ρ(χ)`, `μ(χ)`; shallow water: Manning friction,
  canopy drag), in place of a separate `relations:` block: one kind of
  thing, a coefficient, whether it is constant, varies in space or follows
  the state. What came with it: boundary data, initial conditions and exact
  solutions that lean on such a coefficient are refused (they are evaluated
  at points in x, y, z, t); `ymf.units` warns when a characteristic scale or
  a dimensionless number is built on one; a coefficient may not take an
  unknown's name; a formula may not take a derivative of an unknown (yet).
  `ymf.symbolic.state_coefficients` lists which coefficients follow the
  state, and on what.
- **2026-11-03: a mesh carries its tagged facets, its provenance, and its
  order in its cell type.** Proteus's mesh campaign (C7.1, step A) needs a
  mesh to say which faces carry which boundary condition, and where it came
  from, so converters from other codes' inputs can write ymf. A grid may
  now carry `facets` (node tuples and one integer tag per facet: 0
  untagged, >0 a condition, -1 a rank interface, allowed only in a
  `subdomain` view) and `provenance` (tool, version, files with SHA-256;
  no list of tools anywhere). Facets, not node tags, because a corner node
  belongs to two faces. Geometry order stays the topology type's
  (`geometry_order`), and the node order of each quadratic type is now
  written down (`QUADRATIC_EDGES`, VTK's, what viewers draw); the
  10-node tetrahedra of one widely used generator and of proteus number
  their edge nodes differently, and `ymf.mesh.edge_node_permutation`
  maps any stated convention onto ymf's. Older documents are unchanged.

- **2026-11-01: one name per thing: `model` and `approximation`.** The spec's
  top-level key has been `model` since a66ea1c, and the archive of a spec
  stores the realized spec under the key the spec uses, so it has written
  `model` since then too. The README, the archive guide and several
  docstrings still showed `Problem:`; they now say `model:`. `Problem:` and
  `problem:` still read as `model:`.
  The functions that build and check the tree a solver writes were named
  for a *domain*, which is also the region a problem is posed on
  (`model.strong_form.domain`, `ymf.domain`). They are now named for an
  *approximation*, which is what the archive of a spec already called that
  tree (`outputs[key].approximation`): `new_approximation`,
  `validate_approximation`, `canonicalize_approximation`,
  `select_approximation`, `rebase_approximation`, `inline_approximation`,
  `approximation_arrays`. The old names are the same functions, kept for one
  release; a release should warn before they go. The solver file's
  `domain:` key and the functions' parameter names are unchanged: the key
  is part of `ymf_archive_version: 2`.
- **2026-11-01: eight keys that nothing read are refused.** The schema
  accepted them from the v0.1 and v0.2 drafts, and no code in ymf or
  Proteus read or wrote them, so a document carrying one said something
  nobody heard. A document that still carries one is now told which key:
  - `strong_form.strong_form_expression`: superseded by `equations`, which
    ymf.symbolic reads.
  - `strong_form.known_analytical_solution`: superseded by
    `solution_paths.analytical` and `vvuq.verification.reference`.
  - `strong_form.dimensional_check`: the unit check is `ymf.units.check`,
    run by whoever wants it; a switch in the document turned nothing on.
  - `model.unit_systems`: nothing defined what a named system selects; units
    are given on each unknown, coefficient and condition.
  - `discretizations[].bmi_interface`: no BMI adapter exists.
  - top-level `archive` and `xdmf` (and the v0.1 spelling `Xdmf`, which is
    no longer folded): the archive is its own format, written by a solver
    and by `ymf.closure`, not a block of the spec.

  `mesh_generation` and `roughness_source` stay for now: `ymf.data_sources`
  reads them, and whether that module stays is a separate decision.

## 2026-12

- **2026-12-16: an archive holds one instant per time; a hot start that reaches a
  time replaces it** (C27 round 6, cekees's decision 7). `read_ymf`,
  `canonicalize_approximation`, `add_instant` and `parse_xdmf_domain` keep the later
  of two instants at one time, in the earlier one's place and whole, and the
  domain records it as `replaced_instants: [{time, count}]`.
  `validate_approximation` refuses a domain with two instants at one time.
  Times compare exactly. `collapse_repeated_times` is the function.

## 2026-10

- **2026-10-27: a hot start repeating a time replaces.** The two open
  questions of [design/time-outside-space.md](design/time-outside-space.md)
  § 8 were answered on the Proteus side (cekees/proteus#121): a hot start
  replaces the steps after the one it resumes from, and a space first
  archived mid-run is covered by a writer-level test.
- **2026-10-26: time outside, space inside (archive format 2).** The domain
  used to hold one temporal collection per function space, because XDMF
  does; it now holds one list of instants with the spaces inside each.
  Format 1 is still read and upgraded in memory. See
  [design/time-outside-space.md](design/time-outside-space.md)
  (proteustoolkit/ymf#22, #23; `a3eac96`).
- **2026-10-17: a boundary condition's units follow its type** (`54765f8`,
  proteustoolkit/ymf#9). They used to be compared with the unknown's units
  whatever the type, which is right only for `dirichlet`: a `neumann` flux in
  W/m² failed and one in K passed. Each type now has its own rule (see
  [Units](problem-specification.md#units-scales-and-dimensionless-numbers)).
  What is left is in Known gaps.
- **2026-10-16: `piecewise_linear` domains are solved** (`54a9f8f`). Any
  region that is not a box is meshed by `h`, the element size of an
  unstructured mesh. Periodic conditions still need a box.
- **2026-10-15: a table is a value form, not a kind of condition**
  (`6de07fe`). `hydrograph` used to be a `type`, which tangled the value
  with the condition and made a Dirichlet stage hydrograph impossible to
  write. `series:` is now orthogonal to `type`, as `value` and `formula` are.
- **2026-10-14: Neumann and Robin conditions run** (`600e38e`, `ad10e70`).
  Robin needed a numerical flux written for Proteus
  (`NumericalFlux.RobinFactory`), not wiring: the flux depends on the
  solution's trace, and a Proteus flux boundary condition is a function of
  `(x, t)` alone. That the *dependency set* of a boundary expression is the
  thing to get right, rather than the list of condition types, is the point
  taken up in the tag-propagation design notes.
- **2026-10-08: the reference graph is checked** (`e467ff1`). A
  `from_weak_form` or `branch_ref` that named nothing used to validate. All
  four edges are now checked, `branch_ref` became
  `reference.analytical`, integer indices into `weak_forms` are gone, and a
  single-valued reference may be omitted where the graph does not branch.
- **2026-10-08: numbers are numbers, and expressions are evaluated once**
  (`487182b`, `c86adf1`). `coefficients` was untyped, so every scalar arrived
  as a string, and a coefficient written as an expression was dropped from
  formula scope. Numbers are now typed in the schema, and expressions are
  evaluated by the one resolver `adr_problem` uses, so `ymf.units` and the
  solver give the same answer for the same coefficient. `sympy` moved into
  the `frontend` extra for this. The decision behind it (cekees): **numbers
  and expressions are treated uniformly**, because a front-end that
  evaluates expressions differently from the solver would report one thing
  and run another, and a `markdown | tex -> ymf` path is an intended
  direction.
- **2026-10-08: `1e-10` is a number to every reader** (`487182b`). It used
  to be a string to PyYAML and a number to strictyaml, so a spec meant
  different things read as a file and read inside an archive. The archive
  reader resolves YAML 1.2 scientific notation, on a loader subclass so
  pyyaml's own loaders are unchanged.
- **2026-10-08: `characteristic_scales` takes any name** (`487182b`). It
  was a fixed set of six. The original six keep their aliases (`L`, `U`,
  `rho`, `mu`, `T`) in formula scope.
- **2026-10-08: composition may remove** (`8452cd6`). Decided by cekees:
  removal is a real modelling move (incompressible solved as compressible,
  inviscid as viscous, dropping an unknown or replacing it with an
  analytical expression), and it must be logged. `remove:` names paths and
  is recorded in `composition.removals`.
- **2026-10-08: an error names the files behind it** (`d187db1`). An error
  that no single file holds, such as a required key none of them sets, was
  reported against a line of the merged document, which exists nowhere on
  disk. The message now names the path and the files that write it.
- **2026-10-08: duplicates are found by value and dimension** (`08773b8`).
  They were caught by name only. A scale whose value *and dimension* match a
  coefficient's is now reported whatever either is called. Dimension is what
  separates a duplicate from a coincidence: in a non-dimensionalized problem
  half the quantities are 1.0. What is left is in Known gaps.
- **2026-10-08: SUPG/PSPG with equal-order P1 on Kovasznay flow is
  pre-asymptotic, not wrong.** Investigated and closed: measured rates sit
  below the a priori values on coarse meshes and climb towards them as the
  mesh refines (1.88 for velocity at 512 cells). It is a resolution limit,
  not a defect in `NavierStokesASGS_velocity_pressure`. Taylor-Hood on the
  same problem reaches its rates sooner, so a side-by-side comparison at one
  mesh size misleads. Reaching the asymptotic range needs an iterative
  solver (512 cells is already 24 GB with MUMPS) or a lower-Reynolds
  companion case.
