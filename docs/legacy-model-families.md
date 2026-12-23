# Legacy model-family coefficient classes: equations, closures, target ymf families

Source: proteus commit f2cec7b6, the classes PR cekees/proteus#463 deletes
(`TransportCoefficients.py`, `TwophaseDarcyCoefficients.py`, `SubsurfaceTransportCoefficients.py`, and the C they call:
`transportCoefficients.c`, `twophaseDarcyCoefficients.h`, `pskRelations.h`). Rule served: legacy kernel inventory
§ 8 and § 5 (a class is captured as a ymf spec with an equivalence test and a manufactured-solution solve before it is deleted).

Conventions. Strong form in ymf notation, `∇·`, `∂/∂t`, `⊗`. The legacy slots are m (mass), f (advection), a (diffusion, sparse
CSR), phi (potential), r (reaction, "+r on the left-hand side"), H (Hamiltonian). A frozen field another model supplies (velocity,
volume fraction, gradients, level set) is a coefficient of position in a spec. "captured" below means: a spec in
`src/ymf/library/legacy/family_*.ymf`, a pointwise legacy-vs-spec test (values and derivatives to ~1e-11, the tolerances in the
test) in `test/capture/test_capture_fam_*.py`, and one manufactured-solution solve. Every spec has a 2D companion (`*_2d.ymf`)
because the shared solve harness (`capture_solve.mms_solve`) meshes the unit square; the companion is the nd=2 branch of the same
C routine and was not compared with the 2D legacy routine (the equivalence harness is 3D).

Status summary: captured: NavierStokes, StokesP, TwophaseNavierStokes_VOF_SO, TwophaseStokes_VOF_SO, MovingMesh, kEpsilon,
kEpsilon_k, kEpsilon_epsilon, MultiphaseGroundwaterTransportCoefficients, VariablySaturatedGroundwaterEnergyTransportCoefficients.
Pieces captured (equivalence only) inside family-pending classes: the eddy-stress increment and the Smagorinsky closures.
Everything two-phase Darcy, the volume-averaged class and the RANS system assemblies are family-pending: equations below.

## 1. Incompressible Navier-Stokes (NavierStokes)

C: `NavierStokes_2D_Evaluate`, `NavierStokes_3D_Evaluate` (transportCoefficients.c). Unknowns p, u, v, w. Spec `family_navier_stokes`.

    ∇·u = 0
    ∂u/∂t + ∇·(u ⊗ u) − ∇·(ν (∇u))  + ∇p/ρ − g = 0          (componentwise; ν∇u, not the symmetric stress)

Mass: m = 0, f_p = u (continuity is the p-equation, the flux is the velocity). Momentum: m_u = u, f_u = u (u,v,w), a_uu = ν I,
phi = u, H_u = ∂p/∂x/ρ (a Hamiltonian, not an advective flux of p), r_u = −g_x. The 3D routine's Jacobian `df(w; v)` lands in
the wrong slot (see Findings 1). ymf: `hamiltonian_gradients=("p",)` when building the ADR form (with a variable ρ(x) it is
automatic). Target ymf family: `two_phase_level_set` with one phase (fixtures `tests/fixtures/two_phase/`).

## 2. Stokes (StokesP)

C: `StokesP_2D_Evaluate`, `StokesP_3D_Evaluate`. Spec `family_stokes_p`.

    ∂u/∂t + ∇·((p/ρ, 0, 0)) − ∇·(ν∇u) − g_x = 0       (u-momentum; v: flux (0, p/ρ, 0); w: (0,0,p/ρ))
    ∇·u = 0

The pressure gradient is an advective flux of p/ρ here (not a Hamiltonian). No convective term. `StokesP(nd=3).evaluate` cannot run
(Findings 3); the test re-calls the Cython routine with the missing leading `nPoints`.

## 3. Two-phase Navier-Stokes with VOF coupling (TwophaseNavierStokes_VOF_SO) and two-phase Stokes (TwophaseStokes_VOF_SO)

C: `TwophaseNavierStokes_VOF_SO_{2D,3D}_Evaluate`, `TwophaseStokes_VOF_SO_{2D,3D}_Evaluate`. Specs `family_twophase_ns_vof`,
`family_twophase_stokes_vof` (the 2D companions drop the clamp; mms_solve writes sympy Max/Min back as notation, which fails).
The volume fraction vof is the other (VOF) model's field: a coefficient of position.

    χ = max(0, min(1, vof)),   ρ = ρ0 (1−χ) + ρ1 χ,   ν = ν0 (1−χ) + ν1 χ
    ∇·u = 0
    ∂u/∂t + ∇·(u ⊗ u) − ∇·(ν∇u) + ∇p/ρ − g = 0                       (Stokes: no ∇·(u⊗u), p/ρ as an advective flux)

Surface tension is not in these classes (it is in `..._ST_LS_SO`, which are not in this round). Target: `two_phase_level_set`
(ymf lacks surface tension in the two_phase fixture ("no_surface_tension"), and the VOF closure is a level-set Heaviside there,
not a clamped vof).

## 4. Moving mesh (MovingMesh)

C: `MovingMesh_{1D,2D,3D}_Evaluate`. Spec `family_moving_mesh`. Unknowns hx, hy, hz (mesh displacement). Linear elasticity with a
stiffness scaled by 1/J (J the element Jacobian determinant, the field `sqrt(det(g))`; the legacy also accepts `abs(det(J))`).

    Ee = E / J,  Λ = ν/(1−2ν),  C1 = Ee (1+Λ)/(1+ν),  C2 = Ee Λ/(1+ν),  C3 = Ee/(2(1+ν))
    −∇·σ(h) − g = 0,  σ_x = (C1 ∂hx/∂x + C2 ∂hy/∂y + C2 ∂hz/∂z, C3 (∂hx/∂y + ∂hy/∂x), C3 (∂hx/∂z + ∂hz/∂x))  (y, z likewise)

Legacy storage: the stress tensors a_ij of the symmetric stress, gravity as r = −g. No ymf family (mesh motion is an
ALE closure, not a PDE family yet).

## 5. k-epsilon (kEpsilon, kEpsilon_k, kEpsilon_epsilon)

C: `kEpsilon_{2D,3D}_Evaluate[_sd]`, `kEpsilon_k_{2D,3D}_Evaluate_sd`, `kEpsilon_epsilon_{2D,3D}_Evaluate_sd`. Specs `family_k_epsilon`,
`family_k_epsilon_k`, `family_k_epsilon_epsilon`. The mean velocity U and its gradients (dux..dwz) are the flow model's frozen
fields. Constants: δ = 1e-6 (`div_eps`), c_μ, c1, c2, σk, σe, ν. `c_epsilon`, `rho`, `g` are constructor arguments never used.

    ν_T = c_μ k² / (ε + δ)
    PiD4 = 2 (u_x² + v_y² + w_z²) + (u_y + v_x)² + (u_z + w_x)² + (v_z + w_y)²
    ∂k/∂t + ∇·(k U) − ∇·((ν + ν_T/σk) ∇k) − ν_T PiD4 + ε = 0
    ∂ε/∂t + ∇·(ε U) − ∇·((ν + ν_T/σe) ∇ε) − c1 k PiD4 + c2 ε²/(k + δ) = 0

The C code clamps ν_T and the dissipation terms to ≥ 0; the spec does not (valid for k, ε ≥ 0, which is what the tests use).
Not representable in a spec: the clamp. Missing in ymf: a turbulence closure family. Target: none yet (a RANS two-equation family).

## 6. Eddy-viscosity stress increments, Smagorinsky and algebraic closures

Classes ReynoldsAveragedNavierStokes_kEpsilon, ReynoldsAveragedNavierStokes_AlgebraicClosure,
TwophaseReynoldsAveragedNavierStokes_AlgebraicClosure all subclass the two-phase Navier-Stokes (`..._ST_LS_SO`, not this round's list) and
add an eddy-viscosity increment to its momentum equations. Captured as pieces (equivalence only; no solve, because the whole class is not captured):

- `family_rans_eddy_stress` (C: `ReynoldsAveragedNavierStokes_kEpsilon_3D_Update_sd`, `eddyViscosity_3D_Update_sd`): the increment
  `− ∇·(ν_T (∇u + (∇u)ᵀ)) + (2/3)∇k`, component u: flux `(2 ν_T ∂u/∂x, ν_T(∂u/∂y + ∂v/∂x), ν_T(∂u/∂z + ∂w/∂x))`, v, w likewise;
  ν_T = c_μ k²/(ε + δ) for k-ε. The algebraic closure takes ν_T from the Smagorinsky field.
- `family_smagorinsky_eddy_viscosity` (C `calculateEddyViscosity_Smagorinsky_3D`):
  `ν_T = (C_s h)² sqrt(2 S:S)`, S:S = u_x² + v_y² + w_z² + ((u_y+v_x)² + (u_z+w_x)² + (v_z+w_y)²)/2.
- `family_smagorinsky_2p_eddy_viscosity` (C `calculateEddyViscosity_Smagorinsky2P_3D`): as above with
  C_s = C_s0 (1 − H_φ) + C_s1 H_φ, H_φ the smoothed Heaviside of the level set φ with width ε_s.

Why not captured as classes: see Findings 5-8 (RANS_kEpsilon cannot run in 3D; the algebraic-closure classes' preStep and the
volume-averaged evaluate call names that are not class attributes). The missing piece is the base two-phase NS with surface tension
and the level-set coupling, which is a ymf `two_phase_level_set` extension, not a coefficient spec.

## 7. Volume-averaged two-phase Navier-Stokes (VolumeAveragedTwophaseNavierStokes)

C: `VolumeAveragedTwophaseNavierStokes_ST_LS_SO_{2D,3D}_Evaluate[_sd]` (transportCoefficients.c ~8832-9890). Family-pending. θ porosity,
d meanGrainSize (both fields; killNonlinearDrag turns the nonlinear drag off), φ level set, n = ∇φ, κ curvature (frozen fields).

    H = smoothedHeaviside(ε, φ), δ = smoothedDirac(ε, φ),  ρ = ρ0 (1−H_ρ) + ρ1 H_ρ,  ν = ν0 (1−H_μ) + ν1 H_μ
    ∇·(θ u) = 0
    θ ∂u/∂t + ∇·(θ u ⊗ u) − ∇·(θ ν (∇u + ∇uᵀ)) + θ ∇p/ρ + S = 0,
    S = −θ g − θ δ_μ σ κ n / (ρ (|n| + 1e-8)) + θ² ν K⁻¹ (1 + F̃ |u|) u
    K⁻¹ = 180 (1−θ)² / (d² θ³)  (0 where |θ| < 1e-7),   F̃ = θ d 1e-2 / ((1−θ) ν) × nonlinearDragFactor  (0 where |1−θ| < 1e-7)

The momentum equation is the incompressible form with the porosity multiplied in (the commented-out ρ-weighted form is dead). The
Ergun-like drag K⁻¹ and the surface tension are the pieces ymf `two_phase_level_set` lacks; the porous dam break fixture
(`dambreak_porous.ymf`, θ with role `porosity`) has the porosity and drag but not the Forchheimer factor F̃ nor surface tension. With frozen θ, φ, n, κ,
d the system is a pointwise ADR system (a candidate spec); not attempted in this round.
The 3D `evaluate` calls `self.eddyViscosity_*_Update*` for the closure, which are not class attributes (Findings 6).

## 8. Two-phase Darcy flow (TwophaseDarcyCoefficients.py and SubsurfaceTransportCoefficients.py)

Both modules have `TwophaseDarcyFlow_base`, `TwophaseDarcy_fc`; the Subsurface module adds the split, pressure-pressure and fractional-flow
families and the material-parameter wrappers. All call `twophaseDarcyCoefficients.h` (`cTwophaseDarcyCoefficients`) templates over a psk
relation (`pskRelations.h`) and a density relation. Family-pending: the pointwise form does not fit ymf's ADR blocks (below).

Notation: s = s_w (aqueous saturation), ψ_w aqueous pressure head, ψ_c = ψ_n − ψ_w capillary pressure head, ω porosity, K (K̄) intrinsic
conductivity per material, μ_w (normalised to 1), μ_n, ρ_w, ρ_n (normalised densities), b = ρ_n/ρ_w, g gravity (dimensionless),
λ_α = ρ_α kr_α/μ_α, λ_t = λ_w + λ_n, f_w = λ_w/λ_t, f_n = λ_n/λ_t (`FractionalFlowVariables`).

Closures (pskRelations.h, each gives kr_w, kr_n, ψ_c and the derivatives w.r.t. s):
- Se = (s − Sw_min)/(Sw_max − Sw_min), clamped to [0,1].
- SimplePSK (`simp`): kr_w = Se², kr_n = (1−Se)², ψ_c = (1−Se)/Sw_min (declared dψ_c = −dSe/ds is inconsistent unless Sw_min = 1, Findings 9).
- VGM (`VGM`, van Genuchten-Mualem): n = 1/(1−m), Se clamped to [ε_small, 1−ε_small] (ε_small 1e-16),
  ψ_c = (Se^(−1/m) − 1)^(1/n)/α, kr_w = √Se (1 − ū)², kr_n = √(1−Se) ū², ū = (α ψ_c)^(n−1) Se (the standard Mualem forms
  √Se (1 − (1 − Se^(1/m))^m)² and √(1−Se)(1 − Se^(1/m))^(2m)).
- VGB (van Genuchten-Burdine): kr_w = Se² (1 − (1 − Se^(1/m))^(1/m)), kr_n = (1−Se)² (1 − Se^(1/m))^m, same ψ_c.
- BCM (Brooks-Corey-Mualem): kr_w = Se^((4+5λ)/(2λ)), kr_n = √(1−Se)(1 − Se^(1+1/λ))², ψ_c = Se^(−1/λ) (the entry pressure p_d is read but not used: Findings 9).
- BCB (Brooks-Corey-Burdine): kr_w = Se^((2+3λ)/λ), kr_n = (1−Se)²(1 − Se^((2+λ)/λ)), ψ_c = p_d Se^(−1/λ) (Se floored at 1e-4 inside the power).
- PskSpline: cubic spline tables of kr_w, kr_n, ψ_c(s) and the inverse.
- Densities (`DensityRelation`): `ConstantDensity` ρ = ρ0, `ExponentialDensity` ρ = ρ0 exp(β(ψ − ψ0)), `IdealGasDensity`.

### 8.1 Fully coupled, potential form (TwophaseDarcy_fc; FullyCoupled{MualemVanGenuchten,SimplePSKs})

C: `twophaseDarcy_fc_sd_het_matType`. Unknowns (ψ_w, ψ_c). ψ_n = ψ_w + ψ_c; for ψ_c ≤ 0 the non-wetting phase equation degenerates
(m_n', phi_n = 0, a_n = 0).

    ∂(ω ρ_w s(ψ_c))/∂t − ∇·(ρ_w K kr_w/μ_w ∇φ_w) + r = 0,   φ_w = ψ_w − g·x
    ∂(ω ρ_n (1 − s(ψ_c)))/∂t − ∇·(ρ_n K kr_n/μ_n ∇φ_n) + r = 0,   φ_n = ψ_w + ψ_c − b g·x

ρ_w = ρ_w(ψ_w), ρ_n = ρ_n(ψ_n) from the density relation (a `spatialCompressibilityFlag` of 0 sets the normalised ρ = 1 in the
gravity and a coefficients, the "slight compressibility" form). The `nonPotentialForm` variant (Subsurface module) moves gravity to
an advective flux: φ_w = ψ_w, φ_n = ψ_w + ψ_c, f_w = ρ_w² K kr_w/μ_w g, f_n = ρ_n² K kr_n/μ_n b g.
Why family-pending: the potentials are nonlinear in two unknowns and contain −g·x with explicit x; ymf potentials are a function of
one unknown, and the legacy writes `phi`, `dphi`, `f = 0`, not `a`, `f`.

### 8.2 Pressure-pressure (TwophaseDarcy_fc_pp; FullyCoupledPressurePressure{MualemVanGenuchten,SimplePSKs})

C: `twophaseDarcy_fc_pp_sd_het_matType`. Unknowns (ψ_w, ψ_n) (read back as ψ_c = ψ_n − ψ_w), same masses and fluxes as 8.1 with
the saturation obtained from ψ_c = ψ_n − ψ_w and `calc_from_psic`; for ψ_c ≤ 0 the n-phase mass tangent is ω ρ_n and the n-flux vanishes.

### 8.3 Split (fractional-flow) pressure and saturation (TwophaseDarcy_split_*, TwophaseDarcy_*_split_*, FractionalFlow*)

C: `twophaseDarcy_incompressible_split_sd_pressure_het_matType`, `..._saturation_...`, `twophaseDarcy_slightCompressible_split_sd_pressure/saturation`,
`twophaseDarcy_compressibleN_split_sd_pressure/saturation`. The pressure (total-velocity) equation, unknown ψ_w, frozen s and ψ_c:

    ∂m_t/∂t − ∇·(K λ_t ∇ψ_w) − ∇·(−cdScale K λ_t f_n ∇ψ_c + K λ_t (ρ_w + f_n (b ρ_n − ρ_w)) g) + r = 0
    m_t = ω ρ_w s   (incompressible)   |   ω (ρ_w s + ρ_n (1−s))   (slightly compressible / compressibleN)
    dm_t/dψ_w = 0 (incompressible), ω(ρ_w' s + ρ_n'(1−s)) (slight), ω ρ_n'(1−s) (compressibleN)

The total velocity is q_t = −K λ_t ∇ψ_w + (the f term above), delivered to the saturation model as `velocity`. The saturation equation, unknown
s, frozen q_t (and ψ_w for the compressible and slightly compressible forms):

    ∂(ω ρ_w s)/∂t + ∇·(adv·(q_t f_w − K λ_w f_n (b ρ_n − ρ_w) g)) − ∇·(cdScale K λ_w f_n ∇ψ_c(s)) ... with phi = ψ_c(s), a = −cdScale K λ_w f_n
    (m' = ω ρ_w; slightly compressible: ρ_w(ψ_w); compressibleN: ρ_n(ψ_w + ψ_c) enters λ_n and f_n through `CompressibleN_FractionalFlowVariables`)

`cdScale` = capillaryDiffusionScaling, `adv` = advectionScaling (debugging factors, default 1). `ConstantDensity` normalised ρ = 1 in the
spatial (gravity, a) terms for the slightly compressible form. The `SplitAdvDiff` class (Subsurface) splits the saturation equation into
advective and diffusive parts for two sub-models (`satModelIndex_me`, `satModelIndex_other`). The `pp` variants (`..._split_pp_*`) take the
capillary pressure itself as the saturation-equation unknown: `u < 0` means saturated (s = Sw_max, ψ_c = 0, ds/du = −1), `u ≥ 0` gives
ψ_c = u and s from `calc_from_psic`; m = ω ρ_w s, dm = ω ρ_w ds/du, phi = ψ_c(u).
Why family-pending: s-dependent λ's with a frozen total velocity from another model, a potential ψ_c(s) of the unknown that the
legacy writes as `phi` with `a` the full coefficient (not `da` of a diffusion of one potential), and material-type arrays (`materialTypes`,
`rwork_psk`, `iwork_psk`); no ymf Darcy/psk closure family. The base classes (`TwophaseDarcyFlow_base`, `TwophaseDarcy_*_base`,
`TwophaseDarcy_split_*_base`) hold material-property setup, density parameters and the psk dispatch, and write no coefficients.

TwophaseDarcyCoefficients.py (old interface: constructor takes the material arrays directly, `diagonalHet`/`sd` flags, `nModel` for the
coupled model) is the same equations as 8.1 (`TwophaseDarcy_fc`) and the incompressible split forms of 8.3 (`TwophaseDarcy_split_pressure`,
`TwophaseDarcy_split_saturation`); `TwophaseDarcyFlow_base` there is likewise a base.

Target ymf family: a two-phase porous-flow family (Richards is the one-phase limit, `richards_*` specs in the legacy library) with psk
closures (VGM/VGB/BCM/BCB/simple/spline) and a density relation; none exists in `ymf.vocabulary`.

## 9. Groundwater and energy transport

`MultiphaseGroundwaterTransportCoefficients` (C `variablySaturatedGroundwaterTransportCoefficientsEvaluate_hetMat`). Spec `family_multiphase_groundwater`.
Captured. The phase volume fraction θ (`vol_frac`) and the Darcy velocity v are the flow model's fields.

    ∂(θ C)/∂t + ∇·(v C) − ∇·(D ∇C) = 0,  D = (θ d + α_T |v|) I + (α_L − α_T) v ⊗ v / |v|      (D = θ d I at v = 0)

`VariablySaturatedGroundwaterEnergyTransportCoefficients` (C `variablySaturatedGroundwaterEnergyTransportCoefficientsEvaluate_hetMat`).
Spec `family_variably_saturated_energy`. Captured (v ≠ 0 and Sw > 0.05, see below).

    Cm = θ ρ_w c_w + (ω − θ) ρ_n c_n + (1 − ω) ρ_s c_s
    ∂(Cm T)/∂t + ∇·(ρ_w c_w v T) − ∇·(D ∇T) = 0
    D = ρ_w c_w (α_T |v| I + (α_L − α_T) v ⊗ v / |v|) + λ diag(a_x, a_y, a_z),   λ = (λ_sat − λ_dry) Ke + λ_dry,
    Ke = 0.7 ln(Sw) + 1,  Sw = θ/ω

Defined behaviour of the legacy: for Sw ≤ 0.05 `Ke` is never assigned (an uninitialised read), and at v = 0 the dispersion part of `a` is
never written (zeroed storage); the spec is exact where the legacy is defined. ymf target: advection-dispersion, a groundwater/transport family; the
existing `groundwater_*` specs in the legacy library cover the constant-porosity solute case.

## 10. RE_NCP1_OneLevelTransport

A `Transport.OneLevelTransport` subclass (non-conforming P1 discretisation of Richards with nodal quadrature and upwinding), not a coefficient
class. The physics (Richards) is `ConservativeHeadRichardsMualemVanGenuchten` (owned by another capture agent); the class itself
is a discretisation. Proposed waiver; equations: none of its own.

## Findings (legacy defects found while capturing; each demonstrated by a finding test unless marked "source")

1. `NavierStokes_3D_Evaluate` and `TwophaseNavierStokes_VOF_SO_3D_Evaluate` store `dmom_w_adv_v` in the x slot (`[k*3+0]` where `[k*3+1]` is
   correct): the Jacobian entry df(w; v) is wrong in 3D (values are right).
   Tests: `test_navier_stokes_3d_w_advection_jacobian_is_in_the_wrong_slot`.
2. `TwophaseNavierStokes_VOF_SO` nd=3 `evaluate` passes `c[('H',0)]` for the u-momentum Hamiltonian instead of `('H',1)`: the u-momentum
   pressure gradient is written into the pressure equation's Hamiltonian slot. `test_twophase_navier_stokes_vof_3d_writes_h_into_the_pressure_slot`.
3. `StokesP(nd=3).evaluate` raises `TypeError: StokesP_3D_Evaluate() takes exactly 30 positional arguments (29 given)`: the Cython wrapper takes a
   leading `nPoints` the class does not pass. `test_stokes_p_3d_evaluate_raises_type_error`.
4. `kEpsilon*` hand-coded derivatives are approximate: `dnu_t_de` uses (ε² + δ) instead of (ε + δ)², `ddisp_dk` uses (k² + δ) instead of (k + δ)²
   (δ = 1e-6): relative error 2δ/ε and 2δ/k in `dr` and in `da` (derivatives w.r.t. ε and k); values agree to round-off.
   The tests use k, ε in (1e4, 2e4). `test_k_epsilon_hand_coded_derivatives_are_approximate`.
5. `ReynoldsAveragedNavierStokes_kEpsilon` (nd=3) is unusable: the 3D update wrappers are never imported into `TransportCoefficients` (NameError) and
   take (nu, c_mu, ...) while the class passes (rho, nu, c_mu, ...) (TypeError; so does the 2D non-sd wrapper). Only nd=2 sd works.
   `test_rans_k_epsilon_class_cannot_run_in_3d`.
6. `TwophaseReynoldsAveragedNavierStokes_AlgebraicClosure.preStep` calls `self.calculateEddyViscosity_Smagorinsky_*` and
   `VolumeAveragedTwophaseNavierStokes.evaluate` calls `self.eddyViscosity_*_Update*`: module-level C imports, not class attributes
   (AttributeError, dead paths); the 3D non-sd branch calls `eddyViscosity_2D_Update` with 9 arguments. `test_algebraic_closure_class_attributes_are_not_defined`
   (the volume-averaged part: source).
7. `calculateEddyViscosity_Smagorinsky2P_3D` indexes `phi_ls[k]` where `phi_ls[eN*nq + k]` is meant: every element uses element 0's level
   set. `test_smagorinsky_two_phase_indexes_phi_by_quadrature_point`.
8. `ReynoldsAveragedNavierStokes_AlgebraicClosure.__init__` never calls the base `__init__` (a dead stub): proposed waiver.
9. Source only (no test): (a) SimplePSK `dpsic = −dSe/dSw` vs `psic = (1 − Se)/Sw_min` (missing 1/Sw_min); (b) BCM `psic = Se^(−1/λ)` ignores `pd`
   though BCB multiplies by it; (c) `kEpsilon` constructor args `c_epsilon`, `rho`, `g` unused; (d) the volume-averaged routine's
   source derivatives use (|u| + 1e-12) (harmless).
10. Multiphase/energy groundwater: legacy dispersion at v = 0 is the isotropic limit (test `test_multiphase_groundwater_zero_velocity_is_the_isotropic_limit`);
    the energy class reads `Ke` uninitialised for Sw ≤ 0.05 (source). The classes' `sparseDiffusionTensors` carry a 2-D `colind` the routines never read
    (the tests flatten it for the harness).

## What ymf lacks for these families (consolidated)

- two-phase Navier-Stokes: surface tension (`no_surface_tension` in the two_phase fixture), Forchheimer drag factor, moving-mesh/ALE closure.
- turbulence: no k-ε or Smagorinsky closure family; nonnegativity clamps (not representable pointwise).
- two-phase Darcy and Richards pairs: psk closures (VGM/VGB/BCM/BCB/simple/spline), density relations, potentials depending on two unknowns and on x,
  the pressure/saturation splitting with a frozen total velocity, material-type arrays.
- groundwater/energy transport: material-type per-element parameters (the specs take one material).
