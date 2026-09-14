# Verification against Dutta & Kim, arXiv:2110.11944

Status of the three portals against the paper's Table I benchmarks, using the
**analytic engine** (`AnalyticRate.analytic_sp_mb` / `analytic_vec_mb`) driven by
the real dk2nu BNB flux. Numbers are MiniBooNE, muon channels only.

Everything here is reproducible: `python <config>.py --engine analytic`.

## Bottom line

| portal | channels | our result | paper Table I | verdict |
|---|---|---|---|---|
| scalar | muon only | 523 events | 2.2e-08 | **reproduced, ratio 0.96** |
| vector | ALL FOUR | 547.4 events | 1.3e-07 | **reproduced, ratio 1.000** (needs the full coupling set) |
| pseudoscalar | muon only | needs 7.98e-08 | 5.9e-07 | **paper 7.4x high** |

WHICH CHANNELS depends on the portal and getting it wrong is a factor 2.5:
  * (pseudo)scalar -- the paper's model is g_e = 0, so ONLY K_mu and pi_mu count.
  * vector -- a kinetically mixed dark photon couples eps*e to every charged
    lepton, so K_e and pi_e MUST be included. K_e is in fact the largest vector
    channel (338 of 547 events). Applying the scalar's muon-only cut to the
    vector under-counts by 2.49x, which is how an earlier version of this file
    claimed ratio 1.009 for a benchmark that was really 2.49x high.
`plot_analytic.py --channels auto` (the default) picks the right set per portal.

The measured MiniBooNE excess is 547.3 events (200-1250 MeV) / 533.9 (200-3000),
from HEPData ins1804293 -- see `miniboone_data.py`.

## chi2/dof: ours and the paper's cannot be compared

Table I quotes chi2/dof = 2.0-2.5 (2.1-2.9 stat-only). Our fits land at 0.88-1.21
(stat, 11 bins, 1 free parameter -> dof 10). **Do not read ours as the better
fit, and do not put the two numbers in the same table.** They are different
statistics computed on different data:

| | paper | ours |
|---|---|---|
| distributions fitted | E_vis and cos-theta, in BOTH nu and nu-bar mode (Fig. 2 is a 2x4 grid, four panels per model) | nu-mode E_vis only |
| E_vis range | ~150-1250 MeV (nu), ~150-2000 MeV (nu-bar) | 200-3000 MeV |
| binning | not stated; not the HEPData set | HEPData ins1804293, 11 variable bins |
| errors | stat + background systematics "added by quadrature" -- diagonal, no covariance | ERR_MODE=stat or quad |
| dof | never stated | 10 |

Two further gaps on their side. They report ONE chi2/dof per model against four
displayed panels but never write the chi2 formula, so how the four are combined
is inference, not text. And E_vis and cos-theta are two projections of the SAME
event sample -- summing chi2 over both without a covariance double-counts every
event, and "added by quadrature" provides no mechanism that would handle it.

What IS comparable is the coupling: P-hat is fixed by NORMALISATION against the
nu-mode excess and does not depend on how they combined their panels. See the
fixed-mass check below.

## Compare muon channels only

The paper's model is **muon-only, g_e = 0**. These configs run g_e = g_mu, which
adds `K_e` and `pi_e`. Because pi -> e nu phi is helicity-UNsuppressed, `pi_e`
becomes the largest single channel and inflates the total 2.47x. Comparing the
all-channel total against the paper is the single easiest mistake to make here;
`plot_analytic.py` therefore defaults to muon-only and draws the electron
channels dashed.

## Vector: Table I's product does not determine the rate

Measured scaling (doubling each coupling in turn, exact to 0.01):

    rate  ~  eps1^2 * eps2^2 * g_D^2

Table I quotes only `P = eps1 * eps2 * g'^2/(4pi)`. Eliminating eps1*eps2 at
fixed P gives `rate ~ (4 pi P)^2 / g_D^2` -- **inversely** proportional to the
dark coupling. So the same quoted product spans orders of magnitude in rate:

| eps1 | eps2 | alpha_D | P | events |
|---|---|---|---|---|
| 7.0e-05 | 3.71e-03 | 0.500 | 1.3e-07 | 1.0 |
| 1.206e-02 | 1.206e-02 | 8.94e-04 | 1.3e-07 | **552.2** |

Both are the paper's Table I product; they differ by 550x in prediction. Taking
alpha_D = 0.5 by convention lands at the wrong end. Selectable via
`VECTOR_BENCHMARK` (`tableI_fit` is the default, and is the row that reproduces
the excess).

TRAP: `G_MU = EPSILON_1` is a module-level snapshot. Changing `EPSILON_1` without
also setting `G_MU` leaves production untouched -- the measured eps1 exponent
comes out 0.00 instead of 2.00.

## Pseudoscalar: no equivalent freedom, and the deficit is not ours

All three couplings scale with exponent exactly 2.00, so the rate depends on the
single product `(g_mu g_n lambda)^2`. There is no split to choose. Everything
upstream was checked against the paper itself:

- **Production BR vs the paper's own Table II** -- scalar K_mu 1.07, pi_mu 1.01;
  pseudo K_mu 1.06, pi_mu 1.00. All within 7%.
- **Dark Primakoff cross-section at matched parameters** -- pseudo/scalar =
  1.000000 at every energy tested, confirming numerically that the two matrix
  elements are identical on a real photon.
- The sigma ratio at the two benchmarks is 106 against a coupling-ratio^2 of 218;
  the factor 2 is the heavier mediator (85 vs 49 MeV). Self-consistent.

Two independent methods agree on the coupling that *does* fit:

| method | product |
|---|---|
| direct event count | 7.98e-08 |
| brute-grid chi2 fit, 450 points | 7.66e-08 |
| agreement | 1.042 |

against Table I's 5.9e-07. This is not a tuning artefact: the paper's Fig. 3
pseudo blob was pixel-digitised at 5.68e-07, so the paper's own table and figure
agree with each other and disagree with the physics.

## Fixed-mass coupling check (2026-08-27)

> **STALE as of 2026-08-30 for the VECTOR.** The numbers below were produced
> before `eff_elike` was made energy-dependent and before the paper's <10 deg
> e+e- pair-separation cut was applied. Those two corrections drop the vector
> rate 2.56x, so the fitted coupling product rises by sqrt(2.56) = 1.6x and the
> "1.5% agreement" quoted here no longer holds. Re-run before quoting.
> Scalar/pseudo are unaffected. See the 2026-08-30 section at the end.

The cleanest non-circular test of the vector chain: freeze m_V2 and fit ONLY the
coupling product. Legitimate because P enters the predicted spectrum solely as
A = (P/P0)^2 -- a pure normalisation, no shape change -- so chi2 is an exact
quadratic in A and the MCMC has a closed form to check against. P0 is the
paper's own Table I product, so A-hat = 1 means exact agreement.

`fit_fixed_mass.py`, run on the bbehera box (`runs/fixedmass/`), 11 HEPData bins:

| Table I row | paper | ours | ratio |
|---|---|---|---|
| vector double (17, 200, 8, 50) MeV | 1.3e-07 | **1.32e-07** stat / 1.33e-07 quad | **1.02** |
| vector single (17, --, 8, 40) MeV | 3.6e-09 | **8.97e-09** | **2.5** |

Double-mediator: agreement to 1.5% in coupling (0.004 dex); Delta-chi2 at the
paper's exact point is 0.1 (stat) / 0.0 (quad), i.e. indistinguishable from our
own best fit. Nothing in the chain is tuned to the excess -- CALIB_VECTOR is
anchored to the paper's Table II production BRs, and P0 is only a scaling
anchor -- so this exercises flux, cascade, upscattering, decay and efficiency.

Single-mediator: 2.5x high in coupling (6.2x in rate). This cannot be absorbed
into the CALIB_VECTOR few-x uncertainty, because a common constant shifts both
vector rows equally and the double-mediator row lands at 1.02. The paper's two
vector benchmarks are mutually inconsistent by 2.5x under one self-consistent
chain. OPEN -- suspects are the emulation (single-mediator topology run inside
the double-mediator code path with m_V2 = m_V1 = 17 MeV, per the paper's own
"m_V2 is irrelevant, eps2 = eps1, g'2 -> g'1") and the tighter chi' -> chi V1
phase space at m_chi' = 40 MeV (15 MeV above threshold vs 25 in the double case).

The ridge P-hat(m_V2) rises monotonically -- 7.7e-09 at 10 MeV, 1.41e-08 at 31,
4.9e-08 at 99, 1.34e-07 at 202, 1.0e-06 at 636, 9.5e-06 at 2000 MeV -- passing
through the paper's benchmark at the paper's mass.

## Vector MCMC (rewritten 2026-08-27 with the 2026-08-24 post-fix numbers)

`mcmc_fit_vector.py` / `mcmc_fit_vector_full.py` fit (m_V2, P) against the E_vis
data. Converged chain, physical coupling priors, log-flat mass prior,
stat/cos-off, 160k samples:

| | result | paper (200 MeV, 1.3e-7) |
|---|---|---|
| 1-D marginal m_V2 | 30.6 +18.5 -10.6 MeV; 68% [20.0, 49.1] | **OUTSIDE** |
| 1-D marginal log10 P | -6.98 +0.29 -0.37; 68% [-7.35, -6.68] | inside, at the 61st percentile |
| **2-D joint (m_V2, log10 P)** | -- | **OUTSIDE: ZERO of 160000 samples in the paper's bin** (only 216, 0.135%, exceed 150 MeV at all) |

Profile likelihood, same configuration: minimum at **m_V2 = 31.4 MeV**
(chi2 = 8.78, chi2/dof = 0.88, against chi2_null = 125.25); 68% CL
[22.5, 55.0] MeV; 95% CL [14.7, 218] MeV, the upper end closing only under
`PRIOR=physical` -- that bound is a COUPLING-LIMIT result, not a fit result.
Delta-chi2 at the paper's exact point: **2.51 stat** (min at 31.4 MeV) and
**0.24 quad** (min at 36.3 MeV), E_vis-only -- i.e. ~1.6 sigma and ~0.5 sigma
on 1 dof. The mass preference is real but WEAK; quote the quad number, since
stat-only bands are implausibly tight for a systematics-dominated measurement.

**This REPLACES the earlier claim that the 2-D containment "accepts the paper
point" (INSIDE 68%, entering at 66.2%).** That was flat priors, no coupling
limits, and the boundary-limited 60-2000 MeV grid whose best fit was pinned on
its own 60 MeV lower edge. Five bugs fixed on 2026-08-24 changed it: linear
interpolation on a log-spaced m^-4 response, a mass prior flat in LINEAR mass
(95% of prior volume above 100 MeV), an unconstrained P-hat printed beside a
constrained chi2, a response cache that validated shape but not benchmark
masses, and a hardcoded 60 MeV floor.

**Do not read the 1-D P marginal as agreement with the paper.** It integrates
ALONG the mass-coupling ridge, so landing at log10 P = -6.98 near the paper's
-6.886 is a marginalisation artefact, not evidence that our best fit wants their
coupling: at our own best-fit mass (~31 MeV) the required product is 1.41e-08,
about 9x BELOW the paper's. The meaningful coupling comparison is the fixed-mass
check above, which at THEIR mass returns THEIR coupling to 1.5%.

Correct one-line summary: **at their mass we reproduce their coupling; our shape
fit mildly prefers a lower mass.**

Note also the cos-theta term evaluates to exactly 93.750 at EVERY mass -- a
constant offset with zero leverage, so `COS_WEIGHT=off` changes nothing and this
is effectively an E_vis-only fit.

## Which engine to trust

`--engine analytic` is authoritative. `--engine siren` runs the directed
importance sampler, which over-estimates 60-400x through an uncancelled
production boost-Jacobian. Measured at MiniBooNE: analytic 534 events at the
paper's scalar coupling against a measured excess of 534; the sampler gives
5.2e4 for the same physics -- 109x high.

## Two environment traps that hid real edits

1. The configs loaded `AnalyticRate` / `MesonProduction` from the **installed**
   `site-packages/siren/resources`, not this source tree, so edits to those
   modules silently had no effect. All configs now honour `SIREN_DNT_DIR`.
2. `analytic_*`'s `meson_fn=None` falls back to the **synthetic** BNB flux, not
   dk2nu -- a 13x normalisation difference at MiniBooNE. `report_detector`
   passes `_mesons_dk2nu` explicitly, as the fitting scripts always did.

Consider `pip install -e` on the source tree so the two copies cannot diverge.

## cos(theta): the angular observable, built physically (2026-08-30)

Scripts: `fig2_costheta.py` (Fig.2-style stacked panels, all three portals),
`costheta_vs_paper.py` (binning-independent CDF comparison), `duttakim_fig2.py`
(the paper's own Fig.2 curves, digitized). Outputs in
`output/MiniBooNE_fig2_costheta.{png,npz}` and `output/MiniBooNE_costheta_vs_paper.png`.

### What Fig.2 actually is

Read off the PDF rather than assumed: **4 columns x 2 rows** -- nu-mode E_vis
(250-1250 MeV), nubar-mode E_vis (500-2000), nu-mode cos theta, nubar-mode cos
theta -- with the vector ("chi Upscattering") on top and the long-lived scalar
("phi/a Dark Primakoff") below. The legend carries "MiniBooNE Background", so the
panels are STACKED background + signal with data points over them. **There is no
pseudoscalar panel**; the pseudoscalar appears only in their Table I.

### The paper's stated method (p.3), all of it now implemented

* they fit the MiniBooNE EXCESS (residual events) in both observables;
* "a 140 MeV energy threshold" -> `eff_vec`/`eff_elike` are zero below 0.140 GeV;
* "a <10 deg angular separation for e+e- pairs" -> `AnalyticRate.pair_separation`;
* "energy-dependent detection efficiencies [76, 77]" -> the official MiniBooNE 2012
  release curve `_EE`/`_EF`, which is [77]'s own source;
* "statistical and systematic uncertainties added by quadrature ... systematics in
  backgrounds based on TABLE I in [3]" -> `ERR_MODE=quad`.

Data provenance: nu-mode from their ref [3] = MiniBooNE arXiv:2006.16883, nubar-mode
from ref [2] = arXiv:1805.12028. **There is no HEPData table for cos theta** -- record
ins1804293 has 15 tables, all E_vis / oscillation / covariance -- so the angular data
AND the angular background exist only in FIG. 8 of [3]. That is necessarily where the
paper got them, and it is what `miniboone_costheta.py` extracts. Not a shortcut on our
side; it is the only route.

### Two unphysical pieces found and fixed on our side

1. **`eff_elike` was a flat 0.20**, self-flagged in its own comment as a placeholder.
   It is now the measured energy-dependent gamma/electron curve (the flat value was
   also ~2x too high; the table runs 0.089-0.135 over 0.15-1 GeV).
2. **The <10 deg pair cut was never applied** -- the code asserted a "~3 deg" opening
   and took 100% acceptance. It is not a formality: the minimum lab opening angle is
   2*arctan(1/(gamma*beta)), so the cut is **unsatisfiable below
   E_V1 = m_V1/tan(5 deg) = 194 MeV** at m_V1 = 17 MeV. Acceptance is 0% at 150 MeV,
   22% at 200, 63% at 250, 92% at 500. `pair_separation` now simulates V1 -> e+e-,
   applies the cut, and reports the ENERGY-WEIGHTED pair direction (the merged
   Cherenkov ring) rather than the V1 direction.

**Consequence: the vector rate drops 2.56x** (712 -> 278 ev), A_evis goes 1.00 -> 1.94.
This is what invalidates the fixed-mass numbers above.

### The angular chi2 with the paper's own errors

`miniboone_costheta.errors("quad")` adds a carried-over fractional background
systematic SYS_FRAC = 0.1779 -- the background-weighted mean of sqrt(diag) of the
HEPData t14 E_vis background block. No angular covariance is published anywhere, so
carrying the E_vis one over is the same approximation the paper describes. Cross-check:
it returns a total excess error of 139.0 against MiniBooNE's published 132.8.

| chi2 over 20 angular bins | null | scalar | pseudo | vector |
|---|---|---|---|---|
| stat-only | 140.3 | 246.5 | 198.1 | 373 |
| **quad (the paper's)** | **43.6** | **53.5** | **49.0** | **61.7** |

Quote the quad row. The signal still worsens the angular fit, but by delta-chi2 ~ 5-18,
not 100-280.

### Digitizing the paper's Fig.2 -- and a method that does NOT work

`duttakim_fig2.py`. Page 4 rendered at 12x with PyMuPDF and read per pixel column.
BACKGROUND = topmost tan pixel. SIGNAL = the **fill thickness** of the coloured band
(steelblue 70,130,180 top row; indianred 205,92,92 bottom row).

Two earlier methods were tried and rejected, both inflating the signal: path-parsing
the polygons (vertices sit only at bin edges, so per-bin tops come out shifted one bin
and give negative signals), and differencing the coloured and tan TOP EDGES (the
polygons carry a thick grey 0.502 stroke, so a zero-height band still reads ~7-10
counts; this gave vector 340 ev / 35.6% forward, which is wrong).

**Correct: vector 174 ev, 62.4% above cos 0.9, last bin 109; scalar 388 ev, 34.3%,
last bin 133.** Validation: the background read out of Fig.2 agrees with
`miniboone_costheta.BKG` -- extracted independently from FIG. 8 of arXiv:2006.16883 --
to 1.3% (vector panel) and 1.5% (scalar panel), per-bin differences ~1 count.

### Why our signal is too forward

Ours: scalar 78-81% forward, pseudo 83%, vector 96%. Paper: scalar 34.3%, vector 62.4%.
Our background and the data are both right (the background matches theirs to 1.3%), so
the whole discrepancy is our signal: too many events AND too concentrated, which
compounds to a forward-most bin 3.4-4.7x theirs.

Ruled out, each with a measurement:

1. **Mediator direction contributes nothing** -- median cos = 0.99998, 100% forward,
   because detector acceptance forces the phi/a along the beam. ALL of our angular
   width is the scattering angle itself.
2. **Not the nuclear form factor.** Deleting the Helm F2 entirely changes the Primakoff
   angle by nothing (34.4 -> 34.3 deg at E = 0.20 GeV). q is set by the PROPAGATOR
   1/(t+m_Zp^2)^2, not by the nucleus.
3. **Not our E_vis spectrum vs the DATA.** Reweighting our events so the E_vis histogram
   matches MiniBooNE's measured excess bin-by-bin moves scalar 80.7% -> 79.4%.
4. **Not our E_vis spectrum vs the PAPER'S OWN.** Their E_vis signal panel digitizes to
   73% below 400 MeV and ~zero above 900; ours has 9% above 800 MeV. Reweighting to
   THEIR spectrum gives scalar 80.7% -> 75.9%, vector 96.0% -> 96.2%.
5. **Masses match Table I exactly** -- scalar (m_Zp, m_phi) = (49, 1) MeV, pseudo
   (85, 1) MeV. Our configs already use these.

Found, real, but insufficient:

6. Table I's caption: *"we fit the data in the limit of nucleon (nucleus) scattering for
   the double-mediator scenario (the others)."* So the **VECTOR is fit off a NUCLEON**,
   while ours runs `scattering_regime="coherent"` off the carbon nucleus (MA = 11.178
   GeV). Switching the target to a free nucleon broadens the deflection the right way --
   at E_chi = 0.44 GeV, 12.2 -> 14.4 deg and 93.9% -> 85.3% forward -- but does not close
   the gap to 62.4%. Scalar/pseudo are correctly on the nucleus, matching the paper.

**Residual.** At the same E_vis, the same masses and the same spectrum, our scattering
angle is about HALF theirs: ~19 deg median against ~35 deg at E ~ 250 MeV. Reproducing
35 deg there needs q ~ 150 MeV = 3x m_Zp, which a 1/(t+m_Zp^2)^2 propagator does not
give. The remaining suspect is therefore the t-dependence of the Dark-Primakoff
matrix element itself (`DarkPrimakoff._matel_sq`, `_t_range`) -- not the flux, the
spectrum, the form factor, the geometry or the masses.

### Open

* apply the nucleon limit to the vector upscattering (paper's Table I caption);
* chase the |M|^2 t-dependence above;
* re-run the fixed-mass coupling check on the corrected engine.

## Vector upscattering moved to the NUCLEON limit (2026-08-30)

Applied the Table I caption's own prescription. `VectorPortalUpsCase` gained
`M_scat` -- the mass that actually recoils, the nucleus when coherent and a free
nucleon (`M_NUCLEON = 0.9383`) when not -- and it now drives the recoil kinematics,
the Q2 limits, the matrix element and `sample_upscatter_cos` alike. In the incoherent
branch the Z protons add in RATE (`Q_eff_sq = Z`) rather than amplitude (`Z^2`) and
the nuclear Helm form factor is dropped, the nucleon being point-like at q ~ 0.2 GeV.
Both branches stay normalised PER CARBON NUCLEUS, so `AnalyticRate`'s `N_C * chord`
is untouched and no caller needed editing. `VectorPortalUpscatteringXS` forwards the
kwarg; `VectorPortal_MiniBooNE_fullchain.py` passes `scattering_regime="incoherent"`
(override with `UPS_REGIME`).

Measured, coherent -> incoherent, at the K_e channel:

| | coherent | incoherent |
|---|---|---|
| recoil mass [GeV] | 11.178 | 0.938 |
| sigma(0.44 GeV) [cm^2] | 1.19e-34 | 4.87e-35 |
| median deflection | 12.2 deg | 21.1 deg |
| forward, cos > 0.9 | 97.4% | 77.2% |

Full three-portal rerun (NDEC=200, ERR_MODE=quad):

| | forward cos>0.9 | chi2_cos (null 43.6) | A_evis |
|---|---|---|---|
| vector, before | 96.0% | 61.7 | 1.94 |
| **vector, nucleon limit** | **74.4%** | **46.1** | **4.39** |
| paper Fig.2 vector | 62.4% | -- | -- |

So the angular term went from delta-chi2 = 18 against no-signal to **2.5** -- the vector
angular distribution no longer fights the data. The cost is the rate: sigma drops ~2.3x,
so A_evis climbs to 4.39 and the coupling product needed is sqrt(4.39) = 2.1x the
benchmark. Scalar and pseudo are untouched by this change, as intended.

`costheta_vs_paper.py` now reads `duttakim_fig2.py` instead of the retired json
templates. **SBND/ICARUS remain coherent** -- switching them changes those rates too and
is a separate decision.

## SBND and ICARUS brought in line with MiniBooNE (2026-08-30)

Went through all three portals at both argon detectors and propagated only what
physically transfers. New driver `report_all_detectors.py` produces the table below
via `AnalyticRate.report_detector` (correct geometry, POT, target and efficiency per
detector; ICARUS summed over BOTH cryostats; real dk2nu flux).

**Applied to SBND/ICARUS:**

* **Nucleon limit for the vector upscattering.** The Table I caption's
  "limit of nucleon (nucleus) scattering for the double-mediator scenario" is a
  statement about the SCATTERING REGIME at m_V2 = 200 MeV, not about the target
  material, so it applies to argon exactly as to carbon. Both configs now pass
  `scattering_regime="incoherent"` (`UPS_REGIME` overrides).
* **chi' deflection in `analytic_vec`.** The box-geometry path had none -- the
  rotation existed only in `analytic_vec_mb`. Its old comment claimed the deflection
  was "sub-dominant to the decay smearing"; measured, it is the LARGER of the two
  (median 21 deg vs ~8 deg). Direction only: E_vis and weights are bit-identical
  with and without `return_cos` (verified at SBND, sum(w) = 1064.1829 both ways).

**Deliberately NOT applied to SBND/ICARUS:**

* **The <10 deg e+e- pair-separation cut.** It exists because MiniBooNE's Cherenkov
  imaging only accepts the pair when the two rings merge into one electron-like ring.
  A LArTPC resolves the two tracks and separates 1 vs 2 MIP by dE/dx, so a wide pair
  is signal there, not a veto. Imposing it would be a hard cut below
  E_V1 = m_V1/tan(5 deg) ~ 194 MeV and would throw away real events.
* **The `eff_elike` change.** That is MiniBooNE's Cherenkov selection curve;
  SBND/ICARUS use `eff_mode="lartpc"` and never touch it.
* Scalar/pseudo need no change anywhere -- their efficiency was already the measured
  energy-dependent curve and their Primakoff angle was already sampled from dsigma/dt.
  Confirmed: their rates are **bit-identical** across the two runs below.

### Corrected rates (NDEC=120, dk2nu BNB flux)

| portal | detector | L [m] | POT | coherent (old) | **nucleon limit (new)** | ratio |
|---|---|---|---|---|---|---|
| scalar | MiniBooNE | 541.3 | 1.875e21 | 1.742e3 | 1.742e3 | 1.000 |
| scalar | SBND | 110.0 | 6.60e20 | 6.525e4 | 6.525e4 | 1.000 |
| scalar | ICARUS | 600.0 | 6.60e20 | 5.818e3 | 5.818e3 | 1.000 |
| pseudo | MiniBooNE | 541.3 | 1.875e21 | 4.728e5 | 4.728e5 | 1.000 |
| pseudo | SBND | 110.0 | 6.60e20 | 8.568e6 | 8.568e6 | 1.000 |
| pseudo | ICARUS | 600.0 | 6.60e20 | 7.650e5 | 7.650e5 | 1.000 |
| **vector** | MiniBooNE | 541.3 | 1.875e21 | 2.709e2 | **1.184e2** | 0.437 |
| **vector** | SBND | 110.0 | 6.60e20 | 1.049e4 | **2.342e3** | 0.223 |
| **vector** | ICARUS | 600.0 | 6.60e20 | 1.060e3 | **2.365e2** | 0.223 |

Argon loses 4.5x where carbon loses 2.3x, and the ratio of those (1.96) tracks the
ratio of coherent enhancements Z_Ar/Z_C = 18/6 = 3 partly offset by the larger Q2
range the nucleon limit opens up. <E_vis> also hardens for the vector (SBND
289 -> 317 MeV, ICARUS 294 -> 322, MiniBooNE 446 -> 455) because the incoherent
regime admits larger energy transfer.

### On the baselines

L is the BNB-frame distance from the target to the detector centre (ICARUS: mean of
the two cryostats). The rates are **not** a 1/L^2 scaling: SBND at 110 m sits 30 deg
off the NuMI axis but on-axis for BNB, the dark flux is forward-boosted so the
solid-angle loss is partly offset by the detector's transverse size, and the targets
and POT differ (carbon sphere at 1.875e21 vs argon boxes at 6.6e20). ICARUS/MiniBooNE
are at comparable baselines (600 vs 541 m), which is the cleaner comparison: the
vector gives 237 events in argon against 118 in carbon at 2.8x less POT.

`analytic_NuMI_SBN.py` and `analytic_NuMI_ICARUS.py` load these same configs and call
the same engine functions, so they inherit both changes with no edit.
