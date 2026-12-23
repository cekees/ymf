# Legacy numerical-flux and time-integration formulas (C50 capture round)

Recorded from proteus f2cec7b6 (`NumericalFlux.py`, `numericalFlux.c`, `TimeIntegration.py`, `timeIntegration.c`) before the code is retired or restored. No ymf word exists for these; the gaps G1-G10 are the work list.


## ymf gaps named in the rows 

- G1 interior numerical flux choice for a DG discretization: central, upwind/Godunov (Rankine-Hugoniot switch), Rusanov (local Lax-Friedrichs, with element-speed or supplied eigenvalue bound, safety factor), convex-one-sonic Godunov, exact Riemann (shallow water), HLL. Candidate word: `discretization.numerical_flux`.
- G2 DG diffusion: interior IP flux (average + penalty*max(a)*[u], symmetric/nonsymmetric/incomplete) and LDG (auxiliary gradient, TR_ALPHA 0.5 interior, 1.0 exterior). ymf's `form` words are Dirichlet-boundary only, and `ADRProblem` refuses weak Dirichlet on a DG space.
- G3 Hamilton-Jacobi DG penalty flux (Lesaint-Raviart, Cheng-Shu speed bounds `speedEvaluationType` 0/1/2).
- G4 advective boundary treatments: natural n.f(u), outflow-only (inflow flux zeroed, inflowFlag), inflow flux prescribed. ymf has Dirichlet/inflow/open types, which cover upwind with g (the ADR kernel) but not these.
- G5 two-phase Darcy weak Dirichlet that switches the imposed potential (psi_w vs psi_n vs psi_c) per face, with free outflow where the potential gradient is outward.
- G6 Richards seepage-face boundary type (Dirichlet where saturated and outflowing, flux 0 otherwise, smoothed Heaviside at eps).
- G7 no elasticity/solid family in ymf FAMILIES (Stress_SIPG_exterior).
- G8 time words absent: forward_euler, IMEX (explicit advection / explicit Hamiltonian), theta, FLCBDF, truncation-error dt control (PsiTC). Present: backward_euler, bdf2, ssp_rk3, none; step_control min_cfl/fixed; `pseudo_time: steady`.
- G9 DG limiters (minmod / MUSCL / Cockburn-Shu TVB / Durlofsky, with vacuum tolerance for shallow water).
- G10 second time derivative.

## Formulas (legacy C at f2cec7b6; n = left element's outward normal, [.] jump L-R)

F1 average. interior: flux = n.(f_L + f_R)/2, dflux_L = n.df_L/2, dflux_R = n.df_R/2. exterior: flux = n.(f + bc_f) (no 1/2), dflux = n.df.
F2 exterior upwind (Advection_DiagonalUpwind). s_L = n.df, s_R = n.bc_df (bc_f, bc_df, bc_u = values at the boundary data, which equal the interior state where no data is set): s_L,s_R >= 0: n.f; s_L,s_R <= 0: n.bc_f; s_L >= 0 >= s_R: n.f if shock speed (n.bc_f - n.f)/(bc_u - u) >= 0 else n.bc_f; transonic: average. ADR.h: flow = n.v; flow >= 0: u flow, else g flow (Dirichlet face); no data: outflow u flow, inflow 0.
F3 exterior IP (every `*_exterior` diffusive part): on a Dirichlet point flux = -n.a grad(phi) + c p (u - g), p = penalty_constant/h^penalty_power (times penaltyOrderFactor, and times max(1, dphi/du(g)) for nonlinear potentials, NF_base.exteriorPenalty), c = max(a_ij, penalty_floor) when scale_penalty = 1 (a_ij entries, fmax with 0), else 1. ADR.h `exteriorNumericalDiffusiveFlux` = the same with c = max(a_ij), no floor. SIPG/NIPG/IIPG differ only in the adjoint term (sigma +1/-1/0) which the weak form, not this routine, carries.
F4 interior IP: flux = -n.(a_L grad phi_L + a_R grad phi_R)/2 + c p (u_L - u_R), c = max(a_L, a_R, floor) if scale_penalty.
F5 Rusanov: h = (n.f_L + n.f_R)/2 - alpha (u_R - u_L)/2, alpha = safety max(|n.df_L|, |n.df_R|, max_k |n.df_element(L,k)|, max_k |n.df_element(R,k)|) (element speeds with the left normal at face point 0), derivative dh/du_L = s_L/2 + alpha/2, dh/du_R = s_R/2 - alpha/2.
F6 Rusanov with eigenvalue bound: as F5 with alpha = safety max_k max(|lambda_bar(L,k)|, |lambda_bar(R,k)|), lambda_bar = max |cfl| h supplied per element point.
F7 interior upwind: s_L = n.df_L, s_R = n.df_R, shock = (n.f_R - n.f_L)/(u_R - u_L) (0 if |u_R-u_L| <= 1e-16 |n.f_R-n.f_L|): s_L,s_R >= 0: n.f_L; s_L,s_R <= 0: n.f_R; s_L >= 0 >= s_R: n.f_L if shock >= 0 else n.f_R; transonic (s_L < 0 < s_R): average with a printed warning.
F8 convex one sonic point: u_L >= u_R: max(F_L, F_R); u_L < u_R: min(F_L, F_R, and F(u_s) if u_L <= u_s <= u_R), F = n.f.
F9 LDG interior: flux = 0.5 n.a_L V_L + 0.5 n.a_R V_R + p (phi_L - phi_R); exterior: 1.0 n.a V + p (phi - phi_bc). V = LDG auxiliary gradient variable, aSplit factors a.
F10 Lesaint-Raviart: s_min, s_max = min/max(n.dH_L, n.dH_R); left element: |s_min| (u_L - u_R) if s_min < 0 else 0; right element: |s_max| (u_R - u_L) if s_max > 0 else 0 (written into each element's own face entry; derivative +-|s|). exterior: s = min(n.dH, n.bc_dH), flux = |s| (u - bc_u) if s < 0.
F11 Cheng-Shu: F10 with s_min/s_max over all element quadrature points of both elements (dH_element, left normal at face point 0) and over the face points of both sides; speedEvalFlag 1: left speed (s_L,k + s_min)/2, right (s_R,k + s_max)/2; flag 2: element extrema only.
F12 shallow water Godunov: rotated 1D Riemann problem (h, hu n), Newton on h_m with phi_l - phi_r = 0 (shock: u - (h-h_k) sqrt(g(1/h+1/h_k)/2); rarefaction: u +- 2 (c_k - c)), wet/dry and transonic cases; flux_h = h_G u_G n, flux_hu = (h_G u_G^2 + g h_G^2/2) n with u_G the physical velocity.
F13 shallow water HLL: u = n hu/h (0 if h < h_eps), Roe average h_R = (h_l+h_r)/2, u_R = (sqrt(h_l) u_l + sqrt(h_r) u_r)/(sqrt(h_l)+sqrt(h_r)), lambda_min = min(u_l - sqrt(g h_l), u_R - sqrt(g h_R)), lambda_max = max(u_r + sqrt(g h_r), u_R + sqrt(g h_R)): lambda_min >= 0: left flux, lambda_max <= 0: right flux, else the HLL combination (n(lmax F_l - lmin F_r) + (U_r - U_l) lmax lmin)/(lmax - lmin) (the n factor on F is the sign bug above).
F14 two-phase Darcy exterior (global exterior indexing). (a) FCFF: u_w = S_w, u_m = psi_w; on S_w Dirichlet: flux_wm = -n.a_wm grad phi_m + p_w (S_w - S_w,bc); on psi_w Dirichlet: advective flux_m = n.f_m (interior), dflux_m/dS_w = n.df_m_dw; diffusive flux_mw = -n.a_mw grad phi_w, flux_mm = -n.a_mm grad phi_m + p_m (psi_w - psi_w,bc). (b) FC: component w (S_w): if S_w Dirichlet or (n.grad phi_w > 0 and outFlow flag): flux_ww = -n.a_ww grad phi_w (+ p_w (S_w - S_w,bc) if Dirichlet); component n: if isDOFBoundary_un >= 1 or (n.grad phi_n > 0 and outFlow flag): flux_nn = -n.a_nn grad phi_n + p_n (psi_n - psi_n,bc) when 2, p_n (psi_w - psi_w,bc) when 1; advective phase fluxes n.f_w, n.f_n kept only if Dirichlet or outflow (n.f >= 0). (c) FCPP: as FC with (psi_w, psi_c): p_w (psi_w - psi_w,bc) and p_n (psi_c - psi_c,bc) (1) or (psi_n - psi_n,bc) (2).
F15 split pressure: flux = -n.a grad phi + p (psi_w - psi_w,bc) if isDOFBoundary == 1, + p (psi_n - psi_n,bc) if 2, on any Dirichlet point.
F16 StokesP exterior advective (2D shown, 3D likewise): for the momentum equations flux_pu_i = n_i p (interior value) when p is not Dirichlet, n_i p_bc when p is; for the mass equation flux = sum_i n_i u_i (interior) for each velocity component that is not Dirichlet, n_i bc u_i otherwise; diffusive: F3 (IIPG, penalty_constant 100 for the class).
F17 stress exterior: for each displacement component i with a Dirichlet value: stressFlux_i = -(sigma_ij n_j - 1e5 (u_i - g_i)).
F18 Richards exterior (psi head): on a Dirichlet or seepage-face point flux = (K_rho_g - K grad psi).n + p (psi - psi_bc), psi_bc = 0 on a seepage face; seepage face: the point is Dirichlet iff the resulting flux > 0, else flux 0 and the Dirichlet flag cleared. SIPG adds the boundary adjoint (sigma 1, penalty 100).
F19 constant advection exterior: advective flux = n.f(u_interior) (f independent of u, so a plain central/natural boundary flux, bc ignored), diffusive F3, class penalty 10 (NIPG).
F20 mixed Darcy exterior: component 1: outflow-only advective flux (n.f if n.df >= 0 else 0, inflowFlag set on inflow points), diffusive F3 for all components, penalty NOT scaled by max(a).

T1 PsiTCtte: dt = 0.9 sqrt(tau / (max_k 0.5 abs(mt_n - mt_{n-1})_k / (1 + abs(m_k)) + 1e-8)), tau 1e-2, from the two previous steps (first steps use the CFL step). T2 ForwardEuler: mt = (m - m_last)/dt, dmt = dm/dt, r = r_last. T3/T4 ForwardEuler_A/_H: IMEX as noted in the rows. T5 OuterTheta: residual = mt + theta_a f' + (1-theta_a) f_last ... for a, r, H likewise. T6 SteadyStateIntegrator: PsiTC loop to atol/rtol. T7 SignedDistanceIntegrator: 3 PsiTC steps. T8/T9 as in the rows.
L1-L5 DG limiters: one-line formulas in the rows; C routines `timeIntegration.c` lines 214-1500. 1D P1 limiter: slope dU limited as minmod3(dU, dU_{i+1/2}, dU_{i-1/2}) (limiterFlag 0), MUSCL minmod(dU, 2 minmod(.,.)) (1), minmod2 of the neighbour slopes (2); vertices rebuilt from the cell average.

## Findings (legacy side)

1. ShallowWaterHLL_1D: flux sign wrong for outward normal -1 (double multiplication by n_lr); 6 strict-xfail tests. Latent on left-to-right numbered 1D meshes.
2. Advection_Diagonal_average: exterior flux is n.(f + bc_f), not halved (0.5 commented out): twice the interior average.
3. Lesaint-Raviart exterior flux ignores isDOFBoundary and inflowFlag (applies at every exterior point).
4. Stress_*_exterior: C overwrites the penalty array with 1e5 on each call; Stress_SIPG_exterior is the IIPG variant (adjoint off).
5. PsiTCtte_new.setFromOptions drops `PsiTCtte_tau`; OuterTheta ignores its runCFL argument and its hamiltonian loop uses a stale `cjDict`.
6. The legacy exterior IP and exterior upwind routines agree with the ADR kernel's weak-Dirichlet and upwind boundary fluxes to 1e-12 (test_exterior_ip_flux_equivalent, full and diagonal sparse diffusion): no mismatch on the exterior IP/upwind boundary words.
7. ADRProblem realizes a weak SIPG/NIPG/IIPG Dirichlet condition by the kept legacy classes (Advection_DiagonalUpwind_Diffusion_*IPG_exterior, LLF variants, Diffusion_*IPG_exterior), so the ymf `form` words depend on those staying.

## Not run / not done

No spec (.ymf) and no solve test were written (no clean manufactured solve exists for a face-flux routine; the spec would have no physics). The Darcy FC/FCFF/FCPP, split-pressure, StokesP advective, Stress and Richards routines are recorded (F14-F18) but not exercised. Limiters and time integrators are not exercised. Jacobian routines (`update*Jacobian`, `*_diffusiveFluxJacobian`) were not compared: only the flux values (and, for Rusanov/average/upwind exterior, the dflux entries).
