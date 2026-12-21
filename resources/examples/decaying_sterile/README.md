# Decaying sterile neutrinos (Hostert, Kelly, Zhou, arXiv:2406.04401) in SIREN_interface

Physics engine: `resources/processes/Sterile3p1/decay.py`.
- Model I: ν4 → ν̂s φ, with Γ = |Us4|²(1−|Us4|²) g²/(16π) m4²/E4.
- Model II: ν4 → νe φ, with Γ = g_e²/(16π) m4²/E4.
- Eq. 10 oscillation with decay damping, averaged over (E, L) cells.
- Eq. 11 decay appearance and regeneration, using the daughter flavour share |Ub4|²|Us4|²/(1−|Us4|²).
- Eq. 13 (helicity-conserving, 2Eν/E4²) and Eq. A1 (helicity-flipping) energy migration.

The engine runs on the SIREN dk2nu flux tables, which give the true decay-vertex baseline. In the no-decay limit it reproduces the existing 3+1 code exactly.

New detector: `ICARUS_BNB` (the 600 m SBN far detector, 6.6e20 POT), flux table `../sterile3p1/tables/flux_BNB_icarus.npz`.

Everything was run on **suchi** (`~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile`, `source env.sh; bash run_full.sh`).

| file | role |
|---|---|
| hkz.py | experiment wrappers (listed below) |
| scan.py / run_scans.sh | χ² maps for the paper's Fig. 3, 4, 5 (9 g slices), 6, 8 planes, 51×51, with the paper's axis ranges |
| table1.py | Table I: grid + Nelder-Mead best fits, MicroBooNE Δχ², PGOF, SBN χ²; also evaluates the paper's own points |
| plot_planes.py | top row: paper reproduction; bottom row: SBND / ICARUS reach (3σ Asimov, excluded side shaded) |
| fig2_spectra.py | Fig. 2 (KERNEL=hc) and Fig. 7 (KERNEL=hf) spectra |
| sbn_spectra.py | SBND, ICARUS-BNB, ICARUS-NuMI ν_e / ν_μ spectra at Table I benchmarks |
| compare_paper.py | paper figure (from the PDF) next to ours → `out*/compare/` |
| diag_mb.py, diag_ub.py | diagnostics behind the discrepancies below |

The wrappers in `hkz.py`:
- MiniBooNE ν+ν̄ 2020 release, with the oscillation part per event from the fullosc ntuple.
- Decay appearance via MiniBooNE's own true-E → E_vis response.
- ν_e, ν_μ disappearance and regeneration via SIREN+GENIE; misID not oscillated by default, as in the paper (`MB_OSC_MISID=nc` applies the active-flavour fraction, in both this and the 3+1 code).
- MicroBooNE Wire-Cell, 7 channels (CCπ⁰ scaled by ν_μ survival, NCπ⁰ fixed), CNP χ².
- SBND / ICARUS Asimov fits with the systematics model of `../sterile3p1/sensitivity.py`.

Output directories:
- **`out_paper/` (closest to the paper):** `HKZ_LOWE=clip` + `UB_APP_FROM=MB`. The MicroBooNE appeared ν_e is the MiniBooNE-baseline excess (appearance and decay probability over MiniBooNE's L distribution) carried to MicroBooNE's ν_μ flux. This mimics the paper's "unfold the MiniBooNE excess" (Ref. [34]) method.
- `out_clip/`: `HKZ_LOWE=clip`. MiniBooNE decay daughters are binned in true energy on 0.1 GeV bins starting at 0.2 GeV, and daughters below 0.2 GeV fall into the first bin as underflow, which reproduces the paper's prescription. It reproduces the paper's Fig. 2 decay band bin by bin (0.83/0.77/0.89/0.87 ev/MeV against ≈0.9/0.8/0.9/0.8; `diag_lowe.py`).
- `out/`: strict physics (MiniBooNE's own fine true-E response; daughters below the ntuple's 0.165 GeV threshold are lost). Also holds the appendix 3+1 figures (Figs. 11, 12) and the SBN spectra.
- `out_lowe/`: superseded empirical ×1.76/×1.14 rescaling of the two lowest bins.
- `out_wc4/`: older run with 4-channel MicroBooNE.

Appendix B/C: `appendix.py` (3D cubes) and `plot_appendix.py` produce `fig9_slices`, `fig10_slices`, `fig11_3p1_validation`, `fig12_fixUe`, `fig12_fixUmu`.

Contours use Wilks' theorem with 2 dof. MiniBooNE and MicroBooNE are taken relative to the plane minimum; Asimov is taken relative to 0.

## Comparison with the paper (Table I, Δχ² vs null)

At the **paper's own best-fit points**:

| point | MB paper | MB ours: clip / strict | μB paper | μB ours |
|---|---|---|---|---|
| 3+1 0.18 eV², 0.031, 0.42 | −33 | −31.9 / −31.9 | 24 | 11.3 |
| I g=3, 19 eV², 0.020, 0.011 | −33 | −29.6 / −22.4 | 24 | 17.9 |
| I g=2.5, 29 eV², 0.021, 0.0098 | −33 | −30.1 / −22.5 | 22 | 16.4 |
| I g=1, 240 eV², 0.013, 0.012 | −33 | −30.1 / −22.4 | 23 | 16.8 |
| II g_e=1e-3, 2.7 keV², Ue=0, 0.012 | −35 | −33.4 / −23.5 | 20 | 14.3 |
| II g_e=1e-3, 8.9 keV², Ue=0.1, 0.0045 | −30 | −28.6 / −21.6 | 21 | 15.1 |

Our own best fits in clip mode: 3+1 −34.3; Model I g=1 **116 eV², 0.0165, 0.0126, −32.3** (paper 240 eV², 0.013, 0.012, −33); Model II Ue=0.1 **4.6 keV², 0.0050, −30.7** (paper 8.9 keV², 0.0045, −30); Model II Ue=0 −36.4 (paper −35; the valley along Δm² is flat); Model I g=2.5 −34.1 and g free −36.6 (both in the oscillation regime, |Uμ4|² at the 0.1 cap; the paper's decay-regime points are within 3–4 units).

Full numbers are in `out*/table1.json`.

**PGOF:** ours is 9–11 against the paper's 17.4–17.7. The paper's conclusion that decays do not improve MiniBooNE–MicroBooNE compatibility holds here too.

### MicroBooNE: three ways of predicting the signal (Δχ² at the paper's points; `diag_ubscale.py`)

| point | paper | own-baseline (out/, out_clip/) | MB-baseline (out_paper/) | MB event-level unfolding |
|---|---|---|---|---|
| 3+1 | 24 | 11.3 | 16.2 | 14.2 |
| I g=3 | 24 | 17.9 | 19.5 | 18.4 |
| I g=2.5 | 22 | 16.4 | 18.1 | 17.0 |
| I g=1 | 23 | 16.8 | 18.6 | 17.4 |
| II Ue=0 | 20 | 14.3 | 16.3 | 15.0 |
| II Ue=0.1 | 21 | 15.1 | 16.5 | 15.2 |

The best variant leaves a fairly uniform shortfall of ≈1.2–1.35× in appearance-signal size (a 1.3× signal reproduces the paper's numbers). The remaining difference is not in the likelihood (CNP/Poisson/constrained, 4 vs 7 channels give ±1) and cannot be pinned down without the paper's MicroBooNE code. PGOF in out_paper: 9–13 (paper 17.4–17.7).

## What matches and what does not

- **3+1 MiniBooNE fit matches** (−33.6 against −33).
- **Contours in Fig. 3, 4 and 6 sit close to the paper's.** Fig. 4 MicroBooNE 2σ line: ≈0.9e-3 → 2.3e-2 here against ≈1e-3 → 3e-2 in the paper. The Fig. 3 |Ue4|²=0.1 MicroBooNE island at 2–8 eV² is reproduced.
- **Figs. 5, 9 and 10 match in clip mode.** The 99% decay band appears for g² ≥ 0.5π, and the Fig. 10 MiniBooNE 1σ core sits at ~100 eV², |Uμ4|²≈1e-2 (paper star ~200 eV², 1.2e-2). With the strict response only islands survive.
- **Figs. 11 and 12 (3+1 validation) match the paper's shapes and positions.**
- **MiniBooNE decay fits are weaker in strict mode.** Fig. 2 comparison: bins from 0.3 GeV up agree to about 10%. The 0.2–0.3 GeV bin has 0.51 events/MeV here against 0.9 in the paper. The cause is identified (`diag_lowe.py`): the paper bins daughters in true energy starting at 0.2 GeV, so daughters below 0.2 GeV (comparable in number to the 0.2–0.3 GeV ones) pile into the first bin. Reproducing that (clip mode) restores Fig. 2 and brings Table I within 1.5–3 units. Physically those sub-threshold daughters should mostly not be reconstructed (strict mode), so the paper's decay fits are somewhat optimistic.
- **The paper's oscillation piece in Fig. 2 is 2–4× ours** at m4 = 1 keV. Ours follows Eq. 10 with Ldec ≈ 0.1 m, giving P = |Ue4|²|Uμ4|².
- **MicroBooNE Δχ² is about 0.7× the paper's for decays and 0.5× for 3+1.** It is insensitive to the likelihood (CNP, Poisson-nuisance, ν_μ-constrained ν_e) and to 4 vs 7 channels (`diag_ub.py`). The paper's unfolding-based MicroBooNE treatment is not public.
- **The flavour projection below Eq. 11 is printed inconsistently in the paper.** We use the unitarity-derived form.
- **Not reproduced:** the external-experiment overlays (IceCube, SK, MINOS, KATRIN, β-kink, reactors, Gallium). These are other collaborations' results drawn on the paper's plots, not outputs of this model, and need their own data releases. The MiniBooNE-collaboration contour lines in Fig. 11 are likewise not overlaid.

## SBND / ICARUS (null-truth Asimov χ² at the paper's points)

Updated 2026-12-21 (`run_v2.sh` / `rerun_sbn.py`, outputs `out*_v2/`; the older `out*/` SBN numbers are superseded, their MiniBooNE and MicroBooNE data fits are unchanged). Changes:
- an uncorrelated error per bin, sample and detector (`SYS_UNCORR`, default 2%);
- the SBN-proposal vertex-gap cut on photon backgrounds; proposal dirt + cosmic totals (assumed exponential shape; none for ICARUS-NuMI);
- MicroBooNE fiducial volume with the same cuts as SBND / ICARUS;
- exposures: SBND 7.0e20, MicroBooNE 6.369e20, ICARUS-BNB 6.6e20, ICARUS-NuMI 3.4e20. (The POT inside the dk2nu files, 1.2e7 and 1e6, is the simulated POT and normalises the flux.)

χ² with 2% uncorrelated error (5% in brackets):

| point | SBND | ICARUS-BNB | ICARUS-NuMI* | SBND+μB+ICARUS |
|---|---|---|---|---|
| 3+1 0.18 eV² | 0.1 (0.0) | 34 (24) | 31 (12) | 49 (31) |
| I g=3, 19 eV² | 29 (8.6) | 40 (27) | 0.9 (0.4) | 77 (41) |
| I g=2.5, 29 eV² | 13 (4.5) | 36 (24) | 0.6 (0.3) | 57 (34) |
| I g=1, 240 eV² | 18 (5.7) | 37 (24) | 1.9 (0.9) | 61 (35) |
| II 2.7 keV² | 7.8 (2.6) | 28 (19) | 6.1 (2.5) | 41 (26) |
| II Ue=0.1, 8.9 keV² | 59 (22) | 33 (23) | 50 (22) | 100 (51) |

\* ICARUS-NuMI uses 3.4e20 POT, the NuMI neutrino-mode exposure ICARUS actually collected in Run 1 (0.68e20) + Run 2 (2.7e20) (ICARUS NuFact/NuInt 2024 talks; the published CCQE-like analysis, arXiv:2604.24925, uses a 2.5e20 subset). Run 3 was antineutrino mode and is not included. Earlier versions used a 3e21 placeholder. There is no near detector on NuMI, so the shape systematics are approximate. Recomputed with `patch_icarus_numi.py` / `run_numi_pot.sh`.

With 2 dof, the 3-detector combination excludes the paper's Table I points at about 6σ or more with a 2% uncorrelated error, but only about 4.6σ for the weakest point with 5%: the reach depends strongly on this assumption.

## 3+1 vs decaying sterile comparison (2026-12-21)

Run on suchi: `run_compare_data.sh`, `run_compare_sbn.sh`, then `run_refine.sh` (data) and `run_refine_sbn.sh` (multi-start refit, needed: single
starts stick in local minima), then `plot_compare.py`. Results: `out_compare_clip/`, `out_compare_0/` (strict), `out_compare_sbn/`, figures in `out_compare_plots/`.

* Data (MiniBooNE + MicroBooNE, |Umu4|^2 <= 0.1), improvement over no sterile for 3+1 / Model I / Model II: clip 23.6 / 27.7 / 24.5,
  strict 23.6 / 23.6 / 14.3. Model I over 3+1: toy p ~ 0.01 (2 of 250 toys) with clip, 1.0 with strict.
* SBN Asimov, decay truth fitted by 3+1, sqrt(dchi2) for 2% (5%) per-bin error: <= 1.3 for a single detector, 2.7-3.8 (1.7-3.0) for
  SBND + MicroBooNE + ICARUS, 3.0-4.3 (1.8-3.2) with ICARUS-NuMI. Mixings are only limited by Ue2 + Um2 <= 1, so some of the best
  3+1 mimics have a mixing near 1; adding external limits can only increase the separation.

Figures to use: `out_figures/` (`plot_models.py`): MiniBooNE and MicroBooNE spectra, allowed regions, SBN spectra, decay truth vs best 3+1.
`out_compare_plots/` holds only the statistical diagnostics.

### |Ue4|^2 fitted at every point (`scan_profile.py`, `plot_profile.py`; cubes in `out_profile/`, figure `out_figures/6_regions_Ue4_fitted.png`)
A plane point counts as excluded / testable only if every |Ue4|^2 (0-0.5) that explains MiniBooNE there within 2 sigma has chi2 > 11.83.
Share of the MiniBooNE 2 sigma region (3+1 / Model I g=2.5 / Model II): excluded by MicroBooNE 4 / 27 / 70 %; testable by SBND 0 / 30 / 63 %,
ICARUS 68 / 53 / 84 %, SBND+MicroBooNE+ICARUS 100 / 90 / 100 % (58 / 54 / 88 % with 5% per-bin error). g is still fixed.

### Limits from other experiments (`plot_external.py`, `external_limits/`, figure `out_figures/7_external_limits.png`)
Solar limit on |Ue4|^2 (< 0.0446) plus MINOS+, IceCube and Super-K limits on |Umu4|^2 (99% CL; MINOS+ 90% for Model II), applied as hard cuts.
MiniBooNE 2 sigma region left for 3+1 / Model I / Model II: 0 / 40 / 33 %; without MINOS+ 0 / 49 / 76 %; with MicroBooNE data as well 0 / 24 / 22 %.
MiniBooNE improvement left (delta chi2): 33.8 -> 23.2, 35.5 -> 32.1, 36.4 -> 34.9. The MINOS+ recast of arXiv:2406.04401 is 20-50 % stronger at g = 0
than the official contour.

### Swap test (`swap_test.py`, `plot_swap.py`; figures 8, 9, 10 in `out_figures/`)
Fake SBN data from the best MiniBooNE point of each model inside the outside limits; the other models fitted with everything free (Model I: g too, with
g-dependent MINOS+/IceCube limits). SBND + MicroBooNE + ICARUS (BNB), sqrt(delta chi2) at 2% (5%) per bin:
Model I true, fit 3+1 2.2 (1.7); II true, fit 3+1 3.1 (2.1); I true, fit II 1.6 (0.9); II true, fit I 0.7 (0.5); 3+1 true, fit I 0 (nested).
3+1 true, fit II 6.4 (4.3) is NOT a spectral separation: at dm2 = 1e4 eV^2 Model II equals 3+1 (0.1 sigma without limits), but its MINOS+ recast (90% CL,
0.014) is much tighter than the 3+1 limit (99% CL, 0.049). Checked with differential evolution (36 fits, largest gain 0.06 in delta chi2).
Truths from MiniBooNE + MicroBooNE data together ("joint" in out_swap/swap.json) give 2.0, 2.7, 1.0, 0.6 for the first four at 2%.
Same test as allowed regions and event excesses: `swap_regions.py` (suchi, 2 min), `plot_swap_regions.py` -> figures 11 and 12. Regions are absolute chi2 < 6.18 / 11.83
against the fake data, |Ue4|^2 fitted below the solar limit, Model I fixed at g = 2.5 (so it does not contain 3+1 there), 2% per bin.

### Best-fit values swapped between models, real data (`cross_values.py`, `plot_cross.py`; figures 13, 14)
No fake data: (dm2, |Ue4|^2, |Umu4|^2) of one model's best allowed MiniBooNE point are put into the other models (Model I g = 2.5, II g_e = 1e-3).
Delta chi2 vs no sterile, MiniBooNE / MicroBooNE; rows = model, columns = values of 3+1, I, II:
3+1: -23.2/+27.1, -13.8/+5.5, -3.9/+3.4;  I: +100.2/+141.2, -32.1/+13.0, -1.9/+2.3;  II: -23.3/+27.1, -13.8/+5.5, -34.9/+11.2.
Model II with the other models' values has no visible decay (dm2 too small), so it equals 3+1; the Model II values have |Ue4|^2 = 0, so 3+1 and I give no nu_e.
Sensitivity with the same swapped values (`cross_sens.py`, suchi 4 min; `plot_cross_sens.py`; figure 15): SBND + MicroBooNE + ICARUS (BNB), expected data = no sterile,
2% per bin, contour chi2 = 11.83, |Ue4|^2 fixed to each model's best-fit value. sqrt(chi2) at the points, columns = values of 3+1, I, II (5% in brackets):
3+1: 16.6 (10.3), 7.1 (4.0), 2.4 (1.5);  I: 50.1 (33.6), 9.0 (5.8), 2.0 (1.2);  II: 16.6 (10.3), 7.1 (4.0), 5.3 (4.1).

### Bin-by-bin check of Fig. 2 and the helicity-flipping figure (`check_fig2.py`, `plot_check_fig2.py`; figure 16; numbers in `out_paper/fig2_check.npz`)
Bars read from the v1 vector figures. Data and no-sterile lines agree in every bin. Total, ours/paper - 1: MiniBooNE hc strict -6.7% in 0.2-0.3 GeV, else within 2.5%
(clip: within 2.5% everywhere); hf strict -9.2%, clip +4.8% in the first bin; MicroBooNE hc -2 to -8% above 0.3 GeV, -20% below; hf within 3% above 0.4 GeV, -26% below 0.3.
Components differ: (1) our salmon contains nu_e regenerated by nu_4 decay, the paper's does not; (2) the paper's salmon is exactly 1 - 2U + 2U^2 of the unoscillated nu_e
(0.905, 0.820 in all bins), i.e. averaged oscillation WITHOUT the decay damping of its own Eq. for P_osc, which gives (1 - U)^2 = 0.9025, 0.81 for L >> L_dec = 0.1 m;
its green is then consistent with 2 x our oscillation term + regeneration (MiniBooNE within 0.03 events/MeV; MicroBooNE paper still higher by ~10-20%).
Test (`fig2_nodecay.py`, figures 17 hc/hf): decay factors removed from the oscillation formula only, nu_e regeneration drawn in green. MicroBooNE salmon then equals the paper's
in every bin (254.9 / 254.9 events), MiniBooNE green 133.0 / 135.2, MicroBooNE green 50.0 / 60.4. Total hc: MiniBooNE within 4%, MicroBooNE within 5% above 0.3 GeV
(before: 8%). hf total gets worse (up to +7%), because our decay part is larger than the paper's there (399 / 294, 29 / 14). decay.py is unchanged and keeps the decay factors.
Side by side in the paper's layer order: `plot_green_check.py`, figures 19 hc/hf. In the paper's hf MicroBooNE panel the total lies up to 0.003 events/MeV BELOW the top of green above
1 GeV, so its layers are not strictly additive there (decay = total - green goes negative; visible decay about 17 events, net 14).
Why the hf decay layer looked too large (`diag_hf_split.py`, `diag_hf_decay.py`; figures 18 redrawn in the paper's order, 20 = paper's split): the paper's hf TOTAL agrees with the
formula WITH decay factors (rms above 0.4 GeV: MiniBooNE 1.0%, MicroBooNE 1.5%; without them 3.2%, 4.2%). Only its green/salmon look undamped, and blue = total - rest, so blue is
short by one oscillation term and goes negative in MicroBooNE above 1 GeV; our decay minus that term gives 13.5 events (paper 14.4) with the same sign change. So the paper's hf total does
not double count. hc: blue improves too (MicroBooNE rms 19% -> 8%), but its MicroBooNE total prefers the undamped version (3.1% vs 5.5%): not settled. The discretised matrices commented
out in the arXiv source do NOT explain it (fit worse). Open: first MiniBooNE hf bin (1.29 vs 0.95; sensitive to how daughters below 0.2 GeV are binned), MicroBooNE below 0.3 GeV.
