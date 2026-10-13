# Higgs portal scalar

Decay models for a light scalar S that mixes with the Higgs boson, following
Batell, Berger and Ismail, *Probing the Higgs Portal at the Fermilab
Short-Baseline Neutrino Experiments*, Phys. Rev. D 100, 115039 (2019)
[arXiv:1909.11670]. The model has two parameters, the mass `m_S` (GeV) and
the mixing angle `theta`.

```python
import siren

HP = siren.resources.processes.HiggsPortal
model = HP.HiggsPortalModel(m_S=0.150, theta=3e-4)

model.kaon_interactions(321)   # [K+ -> pi+ S, K+ Standard Model width]
model.scalar_decays            # every open S decay channel
model.scalar_decay("ee")       # one channel
model.ctau()                   # proper decay length, m
model.branching_ratios()       # {"ee": ..., "mumu": ..., "pipi": ..., "pi0pi0": ...}
```

| Class | Process | Reference |
| --- | --- | --- |
| `KaonToPiScalarDecay(pdg, m_S, theta)` | K+- -> pi+- S, K0_L -> pi0 S | Eq. (5) |
| `KaonStandardModelDecay(pdg)` | the kaon's Standard Model width, `hbar/tau` | |
| `ScalarDecay(m_S, theta, channel)` | S -> e+e-, mu+mu-, pi+pi-, pi0pi0 | Eqs. (3), (4) |

The same quantities are available as plain functions: `kaon_partial_width`,
`kaon_branching_ratio`, `scalar_partial_width`, `scalar_widths`,
`scalar_branching_ratios`, `scalar_total_width`, `scalar_ctau`.

## Using the models in a chain

Each model's `total_width()` is the partial width of its own final state.

* On the kaon vertex, list `model.kaon_interactions(pdg)` and select the
  scalar channel with `decay_channels=model.kaon_decay(pdg)`. With
  `weighting=siren.Fixed()` the vertex then contributes exactly
  BR(K -> pi S). `KaonStandardModelDecay` exists only to supply the rest of
  the kaon width for that ratio; its signature is a label and it is never
  generated.
* On the scalar vertex, list `model.scalar_decays` and select the final
  state with `decay_channels=model.scalar_decay(channel)`. The flight length
  uses the full width and the selection contributes the branching fraction.
  Use `weighting=siren.PropagatedFromCreation()` with a bounded position
  distribution so the weight includes the survival from the kaon decay point
  to the detector.

The scalar's `ParticleType` is `model.scalar` (code 5925). It is not
registered with `siren.particles`, so one process can scan `m_S`; call
`define_scalar(m_S)` if a name is wanted.

`model.with_theta(theta)` returns the same mass at another mixing angle. The
kinematics depend on `m_S` only, so a generated sample can be reweighted
across `theta` by handing the new models to a `Weighter` as the physical
interactions.

## Kaons from dk2nu

A dk2nu file has one row per neutrino, not per parent.
`kaon_rows(data, pdg)` keeps the rows of a reference decay mode with exactly
one neutrino and divides the importance weight by that mode's branching
fraction, giving one correctly weighted row per kaon decay:

| Kaon | Reference modes (`ndecay`) | Branching fraction |
| --- | --- | --- |
| K+ | 5 (mu nu) | 0.6356 |
| K- | 8 (mu nu) | 0.6356 |
| K0_L | 1 to 4 (pi l nu) | 0.6759 |

Pass the result to `siren.dk2nu.dk2nu_to_primary_distribution`.

## Approximations

* Production keeps the W-top penguin only, with
  Gamma(K0_L -> pi0 S) equal to the charged expression evaluated at the
  neutral masses. K0_S, B mesons, proton bremsstrahlung and rare pion and eta
  decays are neglected, as in the reference.
* `VTD_VTS = 3.57e-4` and `M_TOP = 172.7` reproduce the reference's
  BR(K+- -> pi+- S) = 1.9e-3 theta^2 at small mass.
* S -> gamma gamma is neglected.
* The pion form factor defaults to leading-order chiral perturbation theory,
  G_pi(s) = (2/9) s + (11/9) m_pi^2. The reference uses a numerical
  dispersive form factor, which is larger above the two-pion threshold.
  Supply one with `form_factor=` (a callable of s in GeV^2 returning |G_pi|
  in GeV^2, or `tabulated_form_factor(s_nodes, g_nodes)`). This affects only
  2 m_pi < m_S < m_K - m_pi, where it changes the pion branching fractions
  and the lifetime.

## Examples and tests

`resources/examples/example4/HiggsPortal_SBN_dk2nu.py` runs the chain at
SBND, MicroBooNE or ICARUS from G4BNB or G4NuMI dk2nu files, and
`HiggsPortal_SBN_scan.py` scans the (m_S, theta) plane.
`tests/python/test_higgs_portal.py` checks the widths against the
reference, each model against the closure reference, and the chain against
an independent calculation of the rate.
