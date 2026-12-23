# Legacy subgrid-error and shock-capturing formulas (C50 capture round)

Recorded from proteus f2cec7b6 (`SubgridError.py`, `ShockCapturing.py`, `subgridError.c`, `shockCapturing.c`). Two taus match ymf SUPG words; the rest are ymf gaps.

# sgesc: stabilization formulas (legacy f2cec7b6), the equations pointer of table_sgesc.md

Notation: h = element diameter (elementDiametersArray), G = J^-T J^-1 (J^-1 = q['inverse(J)'], index [K][I]), R = strong
residual (pdeResidual), R' = d pdeResidual. `tauRes`: subgridError = -tau R, dsubgridError = -tau dR (all ASGS below).

## ymf words (src/ymf/symbolic/ufl.py `_stabilize`, `_shock_capturing`; proteus.ADRProblem.stabilization_record)
- SUPG tau: metric       1/sqrt(v.Gv + CI nu^2 G:G + 4 r'^2 + 4 m_t'^2 + 1e-8), CI = 36^2
- SUPG tau: element_size 1/(2|v|/h + 4 nu/h^2 + |r'| + |m_t'| + 1e-8)           (v = f' - a' grad phi, nu = max_i a_ii phi')
- ASGS tau: metric       tau_v = 1/sqrt(4 A0^2 + a.Ga + 1e-12 + 36 nu^2 G:G), tau_p = 1/(eps tr(G) tau_v)  (a = rho v, nu smallest a_ii)
- ASGS tau: element_size tau_v = 1/(4nu/h^2 + 2 rho|v|/h + |A0|), tau_p = 4nu + 2 rho|v| h + |A0| h^2
- shock_capturing metric       factor |R| (1/sqrt(gGg+1e-12))^(2-beta) (1/(ref sqrt(G:G+1e-12)))^(beta-1)
- shock_capturing element_size factor h |R| / (2 sqrt(|g|^2 + 1e-12))

## SubgridError (13)
- AdvectionLag_ASGS (csubgridError.calculateSubgridError_A_tau): flag '1' tau = 1/(2|df_sge|/h + |dmt| + 1e-8);
  flag '2' tau = 1/sqrt((2|df_sge|/h)^2 + dmt^2 + 1e-8). df_sge = df (lag off) or the copy refreshed by updateSubgridErrorHistory (lag on).
  Flag 1 = ymf SUPG element_size with nu = r' = 0. Flag 2: no ymf word.
- AdvectionDiffusionReactionTransientSubscales_ASGS: untracked: the ADR generic metric tau (calculateSubgridError_ADR_generic_tau[_sd]) =
  ymf SUPG metric. Tracked (trackSubScales): tau_s = same tau with m_t' := 0 (mttmp = 0); tau_t = dt tau_s/(m' tau_s + dt) = 1/(m'/dt + 1/tau_s)
  (m' = dm_sge); optional clip(tau_t, tmin dt, tmax dt) and Harari tau (useHarariDirectly, sd only):
  tau_H = dt + 6 A dt^2/h^2 (1-cosh(he))/(2+cosh(he)), he = min(h/(A dt), 20), A = max_i a_ii; residual R~ = R - m' du^n/dt,
  du^n = -(subgridError_last); history: du^{n+1} = -tau_t R~, mass term mt -= m' du^n/dt (accumulateSubgridMassHistory).
  ymf gap: no transient-subscale word.
- FFDarcyFC_ASGS (TwophaseDarcy_fc_ff): generic metric tau of equation 0 with df := 0 (dftemp), a := a_01, da := da_010, grad phi := grad phi_1,
  dphi := dphi_10, dr := dr_00, dmt := dmt_00; residual of equation 0 only. Same formula as ymf SUPG metric; the wiring (mixture potential,
  cross coupling) is the family's.
- DarcyFC_ASGS (TwophaseDarcy_fc): same kernel twice. eq 0: a_00, da_000, grad phi_0, dmt_00, df = 0, and BOTH dphi and dr are dr_00 (drtmp; a
  wiring defect: dphi_00 is intended); eq 1: a_11, da_110, grad phi_1, dphi_10, dmt_10, dr_10. Both subgrid errors multiply equation 0's
  residual and dpdeResidual_00 (equation 1's own is commented out: "for now").
- StokesStabilization_1 (calculateSubgridErrorStokes2D_1[_sd]): tau_u = h^2/(12 nu), tau_p = 6 nu, nu = a_{1,1}[0] (the xx entry);
  subgridError_u = tau_u R_u, _v = tau_u R_v (note +, not -), _p = tau_p R_p; dsubgridError_p/du,dv = tau_p dR_p/du,dv. Commented out: the
  1/(4nu/h^2 + 2|v|/h) velocity tau. ymf has no Stokes word (ASGS element_size gives h^2/(4 nu) at v = 0).
- NavierStokesASGS_velocity_pressure_opt: calculateSubgridError only points df_sge(1..3) at f(0) (steps < delayLagSteps) or velocity(0); no tau, no
  residual. NavierStokesASGS_velocity_pressure_optV2: calculateSubgridError is `pass`; initialize/history keep a velocity copy v_last unused.
- NavierStokesWithBodyForceASGS_velocity_pressure (oldTau = True): calculateSubgridErrorNavierStokes2D_GLS_tau: h' = hFactor h, rho = dm_11, nu = a_11[(1,1)],
  |v| = |f(0)| (or the lagged v_last after delayLagSteps), A0 = |dmt_11 + dr_11|:
  tau_v = 1/(4nu/h'^2 + 2 rho |v|/h' + A0), tau_p = 4nu + 2 rho |v| h' + A0 h'^2; then calculateSubgridErrorNavierStokes2D_GLS_tauRes with
  (tau_v on momentum + continuity-grad-div structure); noPressureStabilization zeroes the pressure subgrid error. ymf ASGS element_size is this with
  A0 = rho/dt (dr not in A0: ymf gap). The unused generic body force kernel (oldTau False): den = sqrt(4 dmt^2 + 4 dr^2 + v.Gv + 36 nu^2 G:G + 1e-8) with
  CI = 36 (not 36^2, nu = a_00/2) and `cfl = |v|/h` reading an uninitialized h.
- NavierStokesTransientSubScalesASGS_velocity_pressure: same GLS tau (oldTau) with dmt := 0 when tracking: tau_t = dt tau_v/(rho tau_v + dt);
  pressure: tau_p~ = 0.25 tau_p (1 + tau_v/dt) (current) and 0.25 tau_p tau_v/dt (history), delta p = -tau_p~ R_p^{n+1} + ... R_p^n (Codina);
  history stores the pressure strong residual; ymf gap: no transient-subscale word.
- TwophaseStokes_LS_FC_ASGS: component 0 (level set): A_tau (as AdvectionLag_ASGS) with the standard tauRes; components 2,3 (velocity):
  calculateSubgridErrorStokes2D_GLS_velocity: tau = h^2/(12 nu), nu = a_22[0]; subgridError_{2,3} = tau R_{2,3} (+ sign), d.. = tau dR; pressure not stabilized.
- SkewStabilization_1: calls vfemIntegrals.calculateSubgridErrorScalarADR_1; neither `vfemIntegrals` (not imported in SubgridError.py) nor that C
  routine exists in the tree: unreachable, no recoverable meaning.
- AdvectionDiffusionReactionHaukeSangalliInterpolant_ASGS (calculateSubgridError_ADR_Sangalli_tau_sd; the non-sd branch is `assert False`):
  v = df - da grad phi, nu = max a_ii dphi, Pe = sqrt(v.Gv)/sqrt(CI nu^2 G:G), cfl1 = 0.5 sqrt(v.Gv), he = sqrt(sum_I(sum_J Jinv_JI)^2),
  Da = (dmt + dr)/(cfl1 + 1e-12):
    |Da| < 1e-8:      tau_00 = 1/sqrt(v.Gv + CI nu^2 G:G + 1e-8), tau_11 = 0
    Da > 10 Pe:       tau_00 = 0.5/dmt, tau_11 = he^2/(12 dmt)
    cfl1 < 1e-8:      gam = cos(sqrt(-Pe(2Da+Pe))) if Pe(2Da+Pe)<0, cosh(100) if >1000, else cosh(sqrt(Pe(2Da+Pe)));
                      tau_00 = -1/dmt / (-2 - Pe Da/(gam - 1 - 2 Pe Da) + 1e-8),
                      tau_11 = -he^2/(6 dmt) (-1 - 6/(2 Pe Da) + 3 gam - Pe Da/(-2 + 2 gam - Pe Da))
    otherwise:        t_00 = min(Pe/6, 0.5/Da, 0.5), t_11 = -min(Pe/60, -1/(12 Da), 1/24), tau_00 = t_00/cfl1, tau_11 = t_11/(cfl1 he^2)
  (asserts tau_11 <= 0, tau_00 >= 0). subgridError = -tau_00 R; grad(subgridError) = -tau_11 grad(R) with grad(R) := (grad u - grad u_last)/dt
  (a "hack" line replaces the interpolated residual gradient); dgrad(subgridError) = -tau_11 (dmt + dr)(dmt_sge + dr); optional tau_00_force/tau_11_force.
  ymf gap: no Hauke-Sangalli tau word and no gradient-stabilization term (needs a gradient test-function term).
- ...WithTransientSubScales: the above at quadrature and at interpolation points, + tracked subscale history (R~ = R - m' du^n/dt on the interpolation
  points, history of subgridError and dm). Constructor defect: it calls the base as `__init__(coefficients, nd, lag, interpolationFemSpaceType=...)`, so the lag
  argument lands in stabFlag (and lag is ignored).

## ShockCapturing (11), numDiff
- ResGradQuad (kernel of ResGradQuadDelayLag_SC, NavierStokes_SC[_opt] on components 1..nc-1): c h/2 |R| / (|g| + 1e-8), pointwise.
  ymf element_size word: c h |R| / (2 sqrt(|g|^2 + 1e-12)). Measured max relative difference 2.3e-8 to 6.5e-8: the regularization only.
- ResGrad (ResGradFFDarcy_SC and its DelayLag; ResGradDelayLag_SC on every component): per element nu_e = max_k [ c h/2 max_j|R_j| / |g_k| ]
  over k with |g_k| > c h/2 max|R| 1e-8 (others 0), constant on the element. No ymf word (ymf's is pointwise).
- Eikonal_SC: c h/2 |R| (no gradient scaling: the eikonal solution has |g| = 1). No ymf word.
- ScalarAdvection_SC (A_1): c h |R| / (|m_t| + |f'|) (no 1/2; no guard). No ymf word.
- ResGradJuanes_SC: per element c h/2 max|R| / (|uSC|/h) = c h^2 max|R| / (2 |uSC|) (0 if |uSC|/h <= num 1e-8). ymf beta = 2 form
  factor |R|/(ref sqrt(G:G)) ~ factor h^2 |R|/(ref sqrt(d)) is the nearest; not equal (element max, h not G).
- HamiltonJacobiJaffre_SC = JaffreGradU_SC (same kernel; the array passed, dH or grad u, only gives the shape): per element c h^(2-b) max_k|R_k|,
  b = betaPower (0.1 default). ymf's beta is a different exponent (in [1, 2], of the gradient scaling).
- Delay / lag machines: ResGradDelayLag_SC, ResGradFFDarcyDelayLag_SC (nStepsToDelay: unlagged for nStepsToDelay history updates, then lagged),
  ResGradQuadDelayLag_SC (also isotropic: componentwise max at each history update), NavierStokes_SC (same on components 1..nc-1),
  NavierStokes_SC_opt (lag branches reversed: numDiff is the live q array, numDiff_last separate zeros). ymf has `lagged` only (no delay count).
