"""GENIE (G18_10a_02_11b) kinematics libraries -> detector response matrices.

Input: gst trees from gevgen run with a 1/E spectrum, 0.05-20 GeV, one library per
(flavour, nucleus) (see ~/hep/sterile3p1/genie/run_lib.sh on cukphysics-gpu). Every event
is a draw from the TOTAL (CC+NC+...) cross section at its energy, so in a true-energy bin

    sigma_sel(E_true -> E_reco) = sigma_tot(E_true) * (sum of selection weights in the
                                   (E_true, E_reco) cell) / N_events(E_true)

with sigma_tot = tot_cc + tot_nc from the same GENIE spline release. The response tensor
R[sel][i_true, i_reco] is in 1e-38 cm^2 per NUCLEUS and is used as

    N_sel(E_reco) = POT * V * n_nucleus * sum_{E_true, L} phi(E_true, L) P(L/E) R[sel][E_true, E_reco]

Selections (LArTPC, SBN-proposal style, arXiv:1503.01520 sec. 4; all assumptions explicit):
  "nue_cc"    nu_e / nu_e-bar CC with E_e > 200 MeV, efficiency 0.80.
  "nc_gamma"  NC events with one photon (from pi0/eta decays or direct) above 200 MeV while
              every other photon is below 100 MeV (lost), times the 6% dE/dx e/gamma misID; if the vertex has
              > 50 MeV visible activity, times the 15% chance to convert within 3 cm (no visible gap).
  "numu_gamma" nu_mu CC with a muon too short to tag (< 1 m, KE < 0.22 GeV) plus a single
              visible photon as above, times 6% and the same gap cut (the muon counts as activity).
  "numu_cc"   nu_mu / nu_mu-bar CC inclusive, muon KE > 50 MeV, efficiency 0.80 (the nu_mu
              disappearance / flux-constraint sample).
Reconstructed energy: lepton (or the lone photon) energy + visible hadronic energy
(protons KE > 40 MeV, charged pions KE + 0.14 GeV, photons/pi0 total E; neutrons invisible),
smeared with sigma/E = 15%/sqrt(E) (EM) and 30%/sqrt(E) (hadronic), in quadrature.
MiniBooNE and MicroBooNE use their official public responses where the data fit needs them;
these LArTPC selections drive the SBND / ICARUS sensitivities and the uB true->reco migration.
"""
import glob
import os
import sys
import numpy as np
import uproot

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from flux_tables import E_EDGES  # noqa: E402

XSEC_NPZ = os.path.join(_HERE, "genie_xsec_G18_10a_02_11b.npz")
FLAV_NAME = {12: "nu_e", -12: "nu_e_bar", 14: "nu_mu", -14: "nu_mu_bar"}
LIB_NAME = {12: "nue", -12: "nuebar", 14: "numu", -14: "numubar"}
M_PI0, M_ETA = 0.1349768, 0.547862
MISID = 0.06
# SBN-proposal vertex cut: with > 50 MeV of visible activity at the vertex, a photon converting > 3 cm away is
# rejected, so only the fraction converting inside 3 cm survives (pair-production length 9/7 X0, X0 = 14 cm in LAr).
VTX_E, GAP_CM, L_CONV_CM = 0.05, 3.0, 9.0 / 7.0 * 14.0
P_NOGAP = 1.0 - np.exp(-GAP_CM / L_CONV_CM)
EFF_E, EFF_MU = 0.80, 0.80
SELECTIONS = ("nue_cc", "nc_gamma", "numu_gamma", "numu_cc", "mb_nue_ccqe", "mb_numu_ccqe", "mb_misid")
M_N, M_P, E_B = 0.939565, 0.938272, 0.034


def e_qe(El, pl, cosl, ml):
    """MiniBooNE CCQE energy (neutron target, E_B = 34 MeV), arXiv:0812.2243 eq. (1)."""
    num = 2 * (M_N - E_B) * El - (E_B ** 2 - 2 * M_N * E_B + ml ** 2 + M_N ** 2 - M_P ** 2)
    den = 2 * (M_N - E_B - El + pl * cosl)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def sigma_tot(flav, nucleus, E, kind="tot"):
    """GENIE spline [1e-38 cm^2 / nucleus]. kind: 'cc', 'nc' or 'tot' (= cc + nc)."""
    z = np.load(XSEC_NPZ)
    base = f"{FLAV_NAME[flav]}|{nucleus}|"
    if kind == "tot":
        y = z[base + "tot_cc"] + z[base + "tot_nc"]
    else:
        y = z[base + "tot_" + kind]
    return np.interp(E, z["E"], y, left=0.0)


def _decay_to_two_photons(E, p, m, rng):
    """Isotropic 2-body decay of pi0/eta (lab 4-momenta in, photon energies out)."""
    n = len(E)
    ct = rng.uniform(-1, 1, n); ph = rng.uniform(0, 2 * np.pi, n); st = np.sqrt(1 - ct * ct)
    k = np.stack([st * np.cos(ph), st * np.sin(ph), ct], 1) * (m / 2)
    beta = p / E[:, None]
    gam = E / m
    bk = (beta * k).sum(1)
    E1 = gam * (m / 2 + bk); E2 = gam * (m / 2 - bk)
    return E1, E2


def _process(fn, flav, rng):
    t = uproot.open(fn)["gst"]
    a = t.arrays(["Ev", "cc", "nc", "El", "pxl", "pyl", "pzl", "fspl",
                  "pdgf", "Ef", "pxf", "pyf", "pzf"], library="ak")
    import awkward as ak
    Ev = ak.to_numpy(a["Ev"]); cc = ak.to_numpy(a["cc"]).astype(bool); nc = ak.to_numpy(a["nc"]).astype(bool)
    El = ak.to_numpy(a["El"]); fspl = ak.to_numpy(a["fspl"])
    pdg = a["pdgf"]; Ef = a["Ef"]
    pf = ak.zip({"x": a["pxf"], "y": a["pyf"], "z": a["pzf"]})
    # visible hadronic energy (no photons; those are handled with the gamma logic)
    is_p = abs(pdg) == 2212; is_pic = abs(pdg) == 211
    KEp = Ef - 0.938272
    had = ak.to_numpy(ak.sum(ak.where(is_p & (KEp > 0.04), KEp, 0.0), axis=1)) \
        + ak.to_numpy(ak.sum(ak.where(is_pic, Ef, 0.0), axis=1)) \
        + ak.to_numpy(ak.sum(ak.where((abs(pdg) == 321) | (abs(pdg) == 3122), Ef, 0.0), axis=1))
    # photons: direct gammas + pi0/eta -> gamma gamma (decayed here if GENIE left them)
    gam_list = [[] for _ in range(len(Ev))]
    flat_pdg = ak.to_numpy(ak.flatten(pdg)); flat_E = ak.to_numpy(ak.flatten(Ef))
    flat_p = np.stack([ak.to_numpy(ak.flatten(pf[c])) for c in "xyz"], 1)
    evt = np.repeat(np.arange(len(Ev)), ak.to_numpy(ak.num(pdg)))
    for code, m in ((111, M_PI0), (221, M_ETA)):
        s = flat_pdg == code
        if s.any():
            E1, E2 = _decay_to_two_photons(flat_E[s], flat_p[s], m, rng)
            for e, a1, a2 in zip(evt[s], E1, E2):
                gam_list[e] += [a1, a2]
    s = flat_pdg == 22
    for e, a1 in zip(evt[s], flat_E[s]):
        gam_list[e].append(a1)
    ng_hi = np.array([sum(1 for g in gl if g > 0.2) for gl in gam_list])
    ng_mid = np.array([sum(1 for g in gl if 0.1 <= g <= 0.2) for gl in gam_list])
    Eg_tot = np.array([sum(gl) for gl in gam_list])
    Eg_max = np.array([max(gl) if gl else 0.0 for gl in gam_list])
    single_gamma = (ng_hi == 1) & (ng_mid == 0)

    lep_e = cc & (np.abs(fspl) == 11)
    lep_mu = cc & (np.abs(fspl) == 13)
    KEmu = El - 0.1056584
    out = {}
    # E_reco ingredients (EM part, hadronic part)
    out["nue_cc"] = (np.where(lep_e & (El > 0.2), EFF_E, 0.0), El + Eg_tot, had)
    gap = lambda act: np.where(act > VTX_E, P_NOGAP, 1.0)
    out["nc_gamma"] = (np.where(nc & single_gamma, MISID, 0.0) * gap(had), Eg_max, had)
    out["numu_gamma"] = (np.where(lep_mu & (KEmu < 0.22) & single_gamma, MISID, 0.0) * gap(had + KEmu), Eg_max, had + El)
    out["numu_cc"] = (np.where(lep_mu & (KEmu > 0.05), EFF_MU, 0.0), El + Eg_tot, had)
    # MiniBooNE CCQE-like (one lepton ring, no pions after FSI); E_reco = E_QE. Efficiency is
    # left at 1: the MiniBooNE fit calibrates the normalisation per E_QE bin to the release.
    npi = ak.to_numpy(ak.sum((abs(pdg) == 211) | (pdg == 111), axis=1))
    pxl = ak.to_numpy(a["pxl"]); pyl = ak.to_numpy(a["pyl"]); pzl = ak.to_numpy(a["pzl"])
    pl = np.sqrt(pxl ** 2 + pyl ** 2 + pzl ** 2); cosl = np.where(pl > 0, pzl / np.where(pl > 0, pl, 1), 1.0)
    eqe_e = e_qe(El, pl, cosl, 0.000511); eqe_m = e_qe(El, pl, cosl, 0.1056584)
    zero = np.zeros_like(El)
    out["mb_nue_ccqe"] = (np.where(lep_e & (npi == 0) & (El > 0.14), 1.0, 0.0), eqe_e, zero)
    out["mb_numu_ccqe"] = (np.where(lep_mu & (npi == 0), 1.0, 0.0), eqe_m, zero)
    # MiniBooNE single-shower misID from nu_mu-flavour NC events (pi0 with the second photon
    # lost, Delta -> N gamma, eta): one photon above the 140 MeV E_vis threshold, every other
    # photon below 100 MeV. E_reco = that photon's energy (forward single ring, E_QE ~ E_gamma).
    # Weight 1: only the TRUE-energy spread behind each E_vis bin is used (to average P_osc).
    n_mb_hi = np.array([sum(1 for g in gl if g > 0.1) for gl in gam_list])
    mb_one = (n_mb_hi == 1) & (Eg_max > 0.14)
    out["mb_misid"] = (np.where(nc & mb_one, 1.0, 0.0), Eg_max, zero)
    return Ev, out


def build(lib_dir, out, seed=3):
    rng = np.random.default_rng(seed)
    res = {"E_edges": E_EDGES, "selections": np.array(SELECTIONS)}
    nb = len(E_EDGES) - 1
    for flav, ln in LIB_NAME.items():
        for nuc in ("H1", "C12", "Ar40"):
            files = sorted(glob.glob(os.path.join(lib_dir, f"{ln}_{nuc}", "gntp.*.gst.root")))
            if not files:
                print("missing", ln, nuc); continue
            Ev_all = []; parts = {s: ([], [], []) for s in SELECTIONS}
            for fn in files:
                Ev, o = _process(fn, flav, rng)
                Ev_all.append(Ev)
                for s in SELECTIONS:
                    for k in range(3):
                        parts[s][k].append(o[s][k])
            Ev = np.concatenate(Ev_all)
            Ntrue = np.histogram(Ev, E_EDGES)[0].astype(float)
            Ec = 0.5 * (E_EDGES[1:] + E_EDGES[:-1])
            stot = sigma_tot(flav, nuc, Ec)
            scale = np.where(Ntrue > 0, stot / np.maximum(Ntrue, 1), 0.0)
            for s in SELECTIONS:
                w = np.concatenate(parts[s][0]); em = np.concatenate(parts[s][1]); hd = np.concatenate(parts[s][2])
                sig = np.sqrt((0.15 ** 2) * np.maximum(em, 1e-3) + (0.30 ** 2) * np.maximum(hd, 0))
                Er = np.maximum(em + hd + rng.normal(size=len(em)) * sig, 0.0)
                H = np.histogram2d(Ev, Er, bins=(E_EDGES, E_EDGES), weights=w)[0]
                H2 = np.histogram2d(Ev, Er, bins=(E_EDGES, E_EDGES), weights=w * w)[0]
                res[f"{flav}|{nuc}|{s}"] = H * scale[:, None]
                res[f"{flav}|{nuc}|{s}|err2"] = H2 * (scale ** 2)[:, None]
            print(f"{ln:8s} {nuc:5s} {len(Ev):7d} events; sel. fraction "
                  + " ".join(f"{s}={np.concatenate(parts[s][0]).sum() / len(Ev):.4f}" for s in SELECTIONS), flush=True)
    np.savez_compressed(out, **res)


def export_kinlib(lib_dir, out, cap=150_000):
    """CC-only (E_nu, E_lepton, cos theta_lepton) per (flavour, nucleus) for GenieCC.SampleFinalState."""
    res = {}
    for flav, ln in LIB_NAME.items():
        for nuc in ("H1", "C12", "Ar40"):
            files = sorted(glob.glob(os.path.join(lib_dir, f"{ln}_{nuc}", "gntp.*.gst.root")))
            if not files:
                continue
            cols = [uproot.open(fn)["gst"].arrays(["Ev", "El", "pxl", "pyl", "pzl", "cc"], library="np") for fn in files]
            a = {k: np.concatenate([c[k] for c in cols]) for k in cols[0]}
            s = a["cc"].astype(bool)
            p = np.sqrt(a["pxl"] ** 2 + a["pyl"] ** 2 + a["pzl"] ** 2)
            cosl = np.where(p > 0, a["pzl"] / np.where(p > 0, p, 1), 1.0)
            idx = np.flatnonzero(s)[:cap]
            res[f"{flav}|{nuc}|Ev"] = a["Ev"][idx].astype(np.float32)
            res[f"{flav}|{nuc}|El"] = a["El"][idx].astype(np.float32)
            res[f"{flav}|{nuc}|cosl"] = cosl[idx].astype(np.float32)
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    if sys.argv[1] == "kinlib":
        export_kinlib(sys.argv[2], sys.argv[3])
    else:
        build(sys.argv[1], sys.argv[2])
