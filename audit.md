# Audit

The time-slice capacities and the new-weight moment integrals use the same physical angular tiles. Massless momentum homogeneity gives an exact discrete phase-volume identity for every unequal-width group. Independently deriving the geodesic energy drift tests whether the conservative energy-face flux is physically correct. The current test includes all angular rows and reports the two polar rows separately below. FLRW spectral convergence was verified independently against the redshifted initial spectrum.

The closure has distinct code paths for representable tile-constant data and exact continuum cap data. An oblique cap with area fraction 0.317 has no solution in a given 24-tile polytope, as checked by an independent linear program. The continuum branch preserves it at initialization, transports it through changed phase capacities and recovers the next four components to within 3×10⁻¹⁵. A mixed two-group interface test executes this case twice using only stored moments between steps. Directional cap integrations were also compared to the known whole-sphere cap tensor. In the separate 10,368-value run, all time steps satisfy the outgoing CFL condition, the particle budget closes and the field endpoints are preserved. Time-dependent source coefficients and implicit microphysics in a dynamical star were not tested.

The sphere uses exact finite-energy ray solutions and reports absolute errors normalized by the true zeroth moment. For Garching, the energy-intensity column is interpolated linearly in its native tangent-ray cosine, averaging repeated printed coordinates, then integrated against angular polynomials. The velocities come from the corresponding time-matched files. The archive sums energies. Those tests therefore probe angular shape in the dilute limit and cannot validate the absolute spectral Fermi occupation of the star. The quoted runs are validation on prescribed backgrounds, not hydrodynamically coupled stellar evolution. This task has expert review.

## Review follow-up · 12 December 2026

Reproduced the near-full-cap failure before the correction. With the complementary solve, the 0.999 oblique cap at t=0.19 and Δt=0.025 on the 2×2×2 spatial grid, 4×6 angular tiles and energy edges (0.5, 1.3, 2.4) passes moments.advance at outgoing CFL 0.0426. The maximum absolute input error over four moments is 1.39×10⁻¹⁷, and the relative particle balance error is 6.77×10⁻¹⁵. The original 0.317 cap and two-step cases also pass. [First revision output](https://github.com/misterjac/physics-commons-pc6703/blob/364c59b5b3318a00b71c77119706ccbfa6592ef8/moments_output.txt)

## Second review · 13 December 2026

The old test excluded |μ| ≥ 0.7. Repeating the original calculation including all cells gave full-sphere RMS 0.02905805 and 0.02451665, with 0.04913550 and 0.05983926 on the polar rows. The geometric conservation identity alone did not reveal this error. The new method integrates the azimuthal face in colatitude and its partner in azimuth, using analytic tangent vectors.

The independent reference differentiates the comoving energy W(‖p/scale‖−v·(p/scale)) at unit comoving energy along (1,∂pH,−∂xH) in canonical variables, with centered differences of step 2×10⁻⁵. It never uses the angular rate solve. The reconstructed quantity is b divided by Δt times the mean of the two endpoint capacities A. The check starts at t=0.12 with Δt=0.001. The reference samples cell centers at the midpoint time. RMS is the square root of the mean squared absolute difference over the indicated uniform x, μ, φ cells. At each resolution the polar set is exactly the first and last μ rows.

| Grid (x³, μ, φ) | Whole sphere | Both poles | South | North | Polar max |
|---|---:|---:|---:|---:|---:|
| 4³, 6, 8 | 0.00994415 | 0.01153675 | 0.01267167 | 0.01027725 | 0.03306489 |
| 8³, 12, 16 | 0.00312606 | 0.00567943 | 0.00638245 | 0.00487607 | 0.01704121 |
| 12³, 18, 24 | 0.00170442 | 0.00417920 | 0.00473190 | 0.00354127 | 0.01235249 |

All five columns decrease. On the first grid the largest difference between six- and sixteen-node azimuthal face averages is 6.47×10⁻¹¹. The test asserts zero pole flux, refinement improvement and absolute thresholds. The data describe this background only. At the new fluxes the 0.999 cap gives a maximum four-component defect of 1.39×10⁻¹⁷, outgoing CFL 0.0470 and particle balance error 6.65×10⁻¹⁵. [Independent code](independent.py) · [Drift and budget](independent_output.txt) · [Cap check](moments_output.txt)
