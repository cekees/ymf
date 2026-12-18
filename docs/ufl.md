# UFL from a spec (`ymf.symbolic.ufl`)

A spec's strong form is already sorted into advection-diffusion-reaction slots (`m`, `f`, `a`/`phi`, `r`, `H`,
`ymf.symbolic.adr`) for Proteus. `ymf.symbolic.ufl.forms` writes the same classification as
[UFL](https://github.com/FEniCS/ufl), the form language of FEniCS (dolfinx) and Firedrake: a second solver of the same
spec, to check Proteus's numbers against, and a route to generated kernels (TSFC, FFCx).

```
pip install 'ymf[ufl]'        # fenics-ufl (pure Python) + sympy + strictyaml
```

```python
from ymf.compose import load_composed
from ymf.symbolic.ufl import forms

f = forms(load_composed("examples/kovasznay_flow.ymf"), "equal_order_p1")
f.F          # the residual F(u; w): Galerkin + the stabilization the spec states
f.J          # ufl.derivative(F, u)
f.dirichlet  # data: component, V.sub path, region tags (None: the whole boundary), UFL value, numpy code
f.initial, f.exact   # per component: a UFL expression of x, t and its numpy code
f.tau        # the UFL taus that were added ({"tau_v": ..., "tau_p": ...})
```

Without `domain=` and `space=` the forms live on a minimal pure-UFL simplex mesh and Lagrange element (basix's if basix
is installed), which is enough to build, differentiate and lower them. To solve, give the solver's own objects:
`forms(doc, name, domain=msh.ufl_domain())` returns the element (`f.element`) to build the space from, and
`forms(doc, name, space=V.ufl_function_space(), u=u, u_n=u_n, w=ufl.TestFunction(V), t=t, t_n=t_n, dt=dt)` the forms on
dolfinx's `Function` s and `Constant` s. Dirichlet values go in as data: a driver interpolates `d["code"]` (numpy in
`x`, `y`, `t`) into the sub-space `V.sub(*d["path"])` on the facets of `d["tags"]` (or the whole boundary).

## The Galerkin residual

One line per scalar component `i`, test function `w_i`; backward Euler in time, and a spec with no time interval is
steady (a mass term in a steady spec, as Kovasznay's `rho dv/dt`, is dropped):

```
F_i = (m_i(u) - m_i(u_n))/dt w_i dx - (f_i - a_i grad phi_i) . grad w_i dx + (r_i + H_i) w_i dx
      + (f_i . n) w_i ds + [neumann: g w_i ds] + [robin: (g - alpha u)/beta w_i ds]
```

`u` is one `Coefficient` on the mixed element of the discretization's `finite_element` (`fields`, or `velocity` for the
vector unknown and `pressure` for a scalar one: Taylor-Hood is `velocity: {CG, 2}, pressure: {CG, 1}`), `x y z` are the
`SpatialCoordinate`, `t` and `dt` are `Constant` s, `D(u_k, j)` is `u_k.dx(j)`. A neumann value is the outward diffusive
flux `(-a grad phi) . n`, the sign `adr_problem` has. The boundary integral of `f . n` is the by-parts term of the
advective flux over every facet; on a Dirichlet facet the test function takes it away.

## Residual stabilization

Read from the discretization's `stabilization`, else the stabilization block of its weak form, else the word of the
weak form's `stabilization_method` (`SUPG`, `SUPG/PSPG`, `none`); `forms(..., stabilization=)` overrides. `SUPG` is for
one scalar equation, `ASGS` (= SUPG/PSPG) for a velocity-pressure system. The taus are the ones Proteus records
(`proteus.ADRProblem.stabilization_record`, what `pro weak` writes as `tau_formulas`); `G = K^T K`, `K = JacobianInverse`,
`h = CellDiameter`:

| | `tau: metric` | `tau: element_size` |
|---|---|---|
| scalar, `tau` | `1/sqrt(v.Gv + CI nu^2 G:G + 4 r'^2 + 4 m_t'^2 + 1e-8)`, `CI = 36^2` | `1/(2 abs(v)/h + 4 nu/h^2 + abs(r') + abs(m_t') + 1e-8)` |
| velocity, `tau_v` | `1/sqrt(Ct A0^2 + a.Ga + 1e-12 + Cd nu^2 G:G)`, `a = rho v`, `Ct = 4`, `Cd = 36` | `1/(4 nu/h^2 + 2 rho abs(v)/h + abs(A0))` |
| pressure, `tau_p` | `1/(eps tr(G) tau_v)`, `eps = 1` | `4 nu + 2 rho abs(v) h + abs(A0) h^2` |

`v = f' - a' grad phi` (scalar), `nu` the largest diagonal entry of `a` times `phi'` (scalar) or the smallest of the
momentum diffusion tensor (velocity), `A0 = m_t' = rho/dt` (0 steady). Added to `F`:

* scalar: `tau R (v.grad w + div(a grad w) - r' w) dx`, `R = m_t + div(f - a grad phi) + r`;
* velocity-pressure: `tau_v R_m . (rho (v.grad) w + nu lap w + grad q) dx + tau_p R_c div w dx`, plus, for
  `advecting_velocity: current` (the default), the transposed term of the conservative flux's adjoint,
  `tau_v rho v_i R_{m,j} d_j w_i dx` (summed over i, j). Proteus's kernel tests the subgrid error with the adjoint of the
  *conservative* flux `rho v v`, which has this term; without it dolfinx and Proteus differ in the pressure by 11-15 %
  (Kovasznay equal order, 16 to 128 cells) and with it by 0.02 % or less. `advecting_velocity: lagged` and
  `lagged_divergence_free` put `u_n` in the convective test function and drop that term (the lagged velocity is not
  differentiated). They emit the same UFL: ymf's strong residual is conservative, `div(rho a (x) v)`, and for a frozen `a` its adjoint
  has no `div(a)` term (the reaction half `-rho div(a) w` of the split `rho (a.grad)v + rho (div a) v` cancels the advective
  half `+rho div(a) w`), so the test function is `rho a.grad w + nu lap w + grad q`. They stay separate words because Proteus
  tells them apart (RANS2P implements `lagged_divergence_free` and refuses `lagged`); the word is read by ASGS only. It is separate from `lagged`, which is tau's velocity;
* `shock_capturing` (scalar): `nu_sc grad u . grad w dx`, `nu_sc = factor abs(R) (1/sqrt(gGg + 1e-12))^(2-beta)
  (1/(reference sqrt(G:G + 1e-12)))^(beta-1)` (`element_size`: `factor h abs(R) / (2 abs(grad u))`);
* `lagged: true` takes the advective velocity of tau from `u_n` (a steady problem's `u_n` is the previous iterate);
  `shock_capturing.lagged: true` takes the whole viscosity from `u_n`.

`G = K^T K` is the metric of the reference simplex, which is not equilateral, so `tau: metric` depends on the order a solver
numbers a cell's vertices (the same triangle listed in another order has another `G`): Pe 1000 SUPG P1 at 16 cells is
2.631e-3 in dolfinx and Proteus and 2.404e-3 in Firedrake. **`metric: equilateral`** (SUPG and ASGS; unstated is `reference`,
the UFL above, unchanged) takes the metric of the unit-edge equilateral simplex, `G = K^T R^T R K` with `K = J^-1` and `R` the
matrix whose columns are the edge vectors of that simplex (2D `R = [[1, 1/2], [0, sqrt(3)/2]]`; 3D vertices (0,0,0), (1,0,0),
(1/2, sqrt(3)/2, 0), (1/2, sqrt(3)/6, sqrt(6)/3)), as `proteus.SubgridError.metric_inverse_j` does. A vertex permutation is
then an orthogonal map of the reference element and `G` does not change (a one-cell triangle in all 6 orders: tau spread 3.5e-1
with `reference`, 5.7e-16 with `equilateral`; tetrahedron, 24 orders: 4.2e-1 and 3.5e-16), and an equilateral element of edge `h`
has `G h^2 = I`. It is wired for interval, triangle and tetrahedron cells (refused by name on others). `tau: element_size`,
which does not read `K`, is independent of the numbering too.

A key the spec leaves out takes Proteus's own value: `tau: metric`, `lagged: false`, `advecting_velocity: current`, `metric: reference`, no shock capturing. `J` differentiates
tau too (the exact Newton Jacobian); Proteus's Jacobian drops `dtau`, which changes the iterations and not the solution.

## Parallel and other cells

The forms are written in UFL over the domain a driver gives, so they run unchanged on a partitioned dolfinx mesh and on
quadrilateral and hexahedral cells (`CellDiameter`, `JacobianInverse` and `FacetArea` are point-wise there). Measured with
dolfinx 0.11 (`ymf-fenics`, `mpiexec -n 4`): Kovasznay `advecting_velocity: current` on triangles gives the same errors on 1 and 4 ranks
to every printed digit (16, 128 cells: L2 v_0 8.1168e-2, 1.4392e-3; v_1 1.5091489539e-2, 2.3624695623e-4; p 6.4189532458e-2,
1.4080342629e-3), with `metric: equilateral` too (v_1 1.8100801304e-2, 3.0308187496e-4); on Q2/Q1 quadrilaterals (v_0 3.2637e-3 at 16
cells, 3.9741e-4 at 32: rate 3.0) and Q1/Q1 ASGS (9.0691e-2, 2.5730e-2) the same on 1 and 4 ranks; 3D Poisson on tetrahedra
and hexahedra, P1/P2 and Q1/Q2 (hexahedra: L2 2.3191e-2, 5.7592e-3 for Q1 at 4, 8 cells, rate 2.01; 1.6659e-3, 2.1209e-4 for Q2,
rate 3.0), identical on 1 and 4 ranks. `metric: equilateral` is the metric of a simplex and is refused on other cells.
`tau: metric` with `metric: reference` on a non-simplex cell uses the point-wise `K^T K`, a size measure and not Proteus's.

## H(curl): N1curl order 0

A discretization with `finite_element.fields: {family: N1curl, order: 0}` (lowest-order Nedelec of the first kind; no RT, BDM or
higher order, refused by name) is read as Proteus's `HcurlProblem` reads it: the one equation `curl(curl(u)) + u = f` on a box,
one `dirichlet` condition with `component: tangential`, `imposed: strong | weak` (weak: `form: symmetric`, `penalty`), the exact
solution among `solution_paths.analytical`. `F = (curl u . curl w + u . w - f . w) dx`. A strong condition is data for the driver
(`dirichlet[0]`, `tangential: True`, `code` one numpy string per component: interpolate it into the N1curl space and fix the
boundary facets' dofs, the circulations of `g`). A weak one adds the symmetric Nitsche terms
`curl u . (w x n) + curl w . ((u - g_h) x n) + (penalty/h^(d-2)) (u - g_h) x n . (w x n)` on `ds` (in 2D `u x n = u_0 n_1 - u_1 n_0`
and `curl u = d_x u_1 - d_y u_0`); `g_h` is `known["g"]`, a Function of the space the driver fills by interpolating `weak[0]["code"]`
(Proteus's "data `g` in the trace space": with the analytic `g` the face L2 trace error does not vanish with `h` in 3D, curl rate 0.84).
The penalty is Proteus's `penalty/h` times the product of edge circulations: exactly `penalty * (u x n)(w x n) ds` in 2D, and the
face analogue in 3D. dolfinx 0.11 against `pro run` (Proteus `HcurlProblem`, `test/hcurl_specs/curl_curl_{2d,3d}_{strong,weak}.ymf`,
2D mesh `diagonal=left_right`): see `docs/changes.md` for the table; the 2D errors agree to 4-5 digits (curl u to every printed digit),
the 3D ones to 0.2-1 % (the two codes split the cube into tetrahedra differently), all at rate 1.0, on 1 and 4 ranks identically.

## A split discretization

`forms(doc, "split_th_galerkin", subproblem="tracer", known={"v": v_h})` emits one sub-problem of a discretization with
`subproblems` (`ymf.symbolic.split_problem`): its own residual, taus, Dirichlet data and element blocks, as for an unsplit
spec. A field the sub-problem reads from another (`reads`, a lag) is a *known field*: the UFL expression the driver passes
(a `Function` holding the flow's velocity), else a `Coefficient` on a P1 space. `UFLForms.reads` and `writes_back` carry
what the driver needs to run the sequence; the coupling itself (the order, the lags, the write-back, and a condition whose
value is another sub-problem's boundary trace) is the driver's and is refused by name: a whole split discretization given
to `forms` without `subproblem=` raises `UFLRefusal` naming the sub-problems, the lags and the write-backs.

## A weakly imposed Dirichlet condition

`imposed: weak` with `form` (`symmetric`, `nonsymmetric`, `incomplete`) and `penalty` is emitted as Nitsche terms, with the
constants Proteus's exterior flux of the same spec uses (`NumericalFlux.*IPG_exterior`; `describe()` records them):

```
F_i += ((-a grad phi(u)).n + pen (u_k - g_k)) w_i ds  -  sigma (u_k - g_k) (a grad w_i).n ds        sigma = +1 / -1 / 0
pen  = factor C / h_f [* max_a]     h_f = facet length (2D), longest facet edge (3D); no 1D
```

`C` is the stated penalty, or the flux's own: `2` for a diffusion-only problem (`Diffusion_*IPG_exterior`), and with
advection `100` (symmetric), `10` (nonsymmetric), `2` (incomplete) (`Advection_DiagonalUpwind_Diffusion_*IPG_exterior`).
`factor` is `p^2` for a continuous space of degree `p > 2`. `max_a` (the largest entry of the diffusion tensor, times
`max(1, dphi/du at g)` for a nonlinear potential) scales the penalty of a diffusion-only problem only: the advective
exterior fluxes leave `scale_penalty` at its default 0, so there the penalty is `C / h_f` whatever `a` is
(`UFLForms.weak[...]["scaled_by_diffusion"]`). An equation whose own component is set also takes an upwind advective
flux at the boundary in place of the interior one: the local Lax-Friedrichs flux
`(f(u) + f(g)).n/2 - max(|df.n(u)|, |df.n(g)|)(g - u)/2` (the upwind flux for linear advection), or Proteus's Godunov flux
(`weak_upwind="godunov"`), whose switch cycles Newton's iteration on Kovasznay Taylor-Hood. An unknown set weakly that
another equation's advective flux carries (the velocity in the continuity equation) takes the boundary value there too.
Dirichlet data that is weak is in `UFLForms.weak` (component, region, `form`, `sigma`, `penalty`, `penalty_factor`, UFL
value and numpy code), not in `dirichlet`: a driver sets nothing, and starts Newton from the data's values
(Kovasznay at Re = 40 does not converge from zero).

## What it refuses, and why

| asked for | refused because |
|---|---|
| `entropy_viscosity`, `graph_viscosity_smoothness`, `graph_viscosity_entropy_residual` | algebraic methods on the matrix, not forms |
| FCT (`scheme: graph_viscosity_convex_limiting`) | convex limiting is algebraic |
| `regularize: {...: {by: exact_cut_cells}}` (`useExact`) | exact cut-cell quadrature is the solver's; UFL integrates a smooth function |
| a whole discretization with `subproblems` (no `subproblem=`) | the coupling between split sub-problems (sequence, lags, write-back) is the driver's, not UFL; each sub-problem's own form is emitted |
| Dirichlet data that is another sub-problem's boundary trace | the trace is the driver's |
| a `proteus_modules` entry naming an `mprans` kernel | a hand-written kernel is not generated from the spec |
| `imposed: weak` on a discontinuous space, or with `only` | a DG numerical flux imposes Dirichlet data with its own penalty and form; a Nitsche term has no inflow/outflow restriction here |
| `time_integration` other than `backward_euler` | `bdf2` and Runge-Kutta stepping are the driver's |
| a boundary region chosen by a predicate under a neumann or robin condition | UFL integrates over tagged facets: give the region `tags` |

Each raises `UFLRefusal` (a `SymbolicError`) naming the thing.

## Checked

`tests/test_ufl.py` builds, differentiates and lowers the forms of `poisson`, `heat_equation`, `nonlinear_diffusion`,
a steady advection-diffusion at a Peclet number of 1000 with SUPG (`tests/fixtures/ufl/adr_supg_pe1000.ymf`) and
`kovasznay_flow` (Taylor-Hood; equal-order SUPG/PSPG), and a Poisson problem with Dirichlet, Neumann and Robin conditions by
tag (`tests/fixtures/ufl/poisson_mixed_bc.ymf`), evaluates the taus at a given geometry against the formulas
above, builds each sub-problem of a split flow + passive tracer spec (`tests/fixtures/ufl/split_flow_tracer.ymf`) and of the
`dambreak` fixture, builds the weak (Nitsche) forms of Poisson, SUPG advection-diffusion and Kovasznay with each `form`, and
refuses each case of the last table. It runs under `fenics-ufl` 2024.2.0 and 2026.2.1. Solving them is not in CI; the
dolfinx and Firedrake (TSFC) numbers against Proteus's `ADRProblem` on the same meshes, strong and weak, with their rates,
are in the pull requests that added them (`cekees/ymf` round 1 and round 2 of the C53 stream).
