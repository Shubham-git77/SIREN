"""Physics figures for the 3+1 study. Everything is computed from the fit outputs, SIREN flux
tables, GENIE responses and the public data; PRL 129,201801 values appear only as labelled
comparison markers.

  fig1_flux_baseline.png   per-detector nu flux by flavour + true-baseline (decay vertex -> interaction)
  fig2_probabilities.png   P(mu->e), P(e->e), P(mu->mu), P(mu->s) vs L/E at the MB best fit, with each
                           detector's flux-weighted L/E distribution underneath
  fig3_miniboone.png       MiniBooNE nu_e(+nubar_e) and nu_mu spectra: data, SM, 3+1 split into
                           appeared / intrinsic / misID (cf. PRL Fig. 1a,b), nu_mu ratio
  fig4_microboone.png      MicroBooNE DL 1e1p and WC nu_e CC FC/PC at the MB+uB best fits
  fig5_dchi2_profiles.png  Delta chi2 vs dm2 (profiled over mixings) for MB, MB+DL, MB+WC
  fig6_allowed.png         allowed regions in (sin^2 2theta_mue, dm2) per fit (cf. PRL Fig. 2)
  fig7_validation.png      our MiniBooNE -2lnL vs the official 2-nu grid; BNB flux vs official
Usage: OUT=<fit dir> FIGDIR=<dir> python physics_plots.py
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "processes", "Sterile3p1"))
import oscillation as O   # noqa: E402
import mb_fit             # noqa: E402
import ub_fit             # noqa: E402
from ub_data import _blocks  # noqa: E402

OUT = os.environ.get("OUT", "out")
FIG = os.environ.get("FIGDIR", os.path.join(OUT, "figs")); os.makedirs(FIG, exist_ok=True)
TAB = os.path.join(HERE, "tables")
PRL = {"MB": (0.191, 0.021, 0.500, 27.8), "MB+DL": (0.209, 0.016, 0.500, 24.7), "MB+WC": (0.033, 0.500, 0.500, 17.3)}
LEV2 = {"1σ": 2.30, "2σ": 6.18, "3σ": 11.83, "4σ": 19.33}     # 2 dof, as PRL Fig. 2
FL = {14: r"$\nu_\mu$", -14: r"$\bar\nu_\mu$", 12: r"$\nu_e$", -12: r"$\bar\nu_e$"}


def best(name):
    z = np.load(os.path.join(OUT, f"fit_{name}.npz"))
    return json.loads(str(z["best"])), z


def save(fig, name):
    p = os.path.join(FIG, name); fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); print("wrote", p)


# ---------------------------------------------------------------- fig 1
def fig_flux():
    fig, axs = plt.subplots(2, 4, figsize=(19, 8))
    for col, (det, beam) in enumerate((("SBND", "BNB"), ("MicroBooNE", "BNB"), ("MiniBooNE", "BNB"), ("ICARUS", "NuMI"))):
        z = np.load(os.path.join(TAB, f"flux_{beam}.npz")); E = z["E_edges"]; Ec = .5 * (E[1:] + E[:-1]); dE = np.diff(E)
        phi = z[det + "/phi"]; L = z[det + "/L_edges"]; Lc = .5 * (L[1:] + L[:-1])
        for i, f in enumerate(z["flavours"]):
            axs[0, col].step(Ec, phi[i].sum(1) / dE * 1e-4, where="mid", label=FL[int(f)])
            axs[1, col].step(Lc, phi[i].sum(0) / phi[i].sum(), where="mid", label=FL[int(f)])
        axs[0, col].set(yscale="log", xlim=(0, 3 if beam == "BNB" else 8), title=f"{det} ({beam}) flux",
                        xlabel=r"$E_\nu$ [GeV]", ylabel=r"$\nu$ / cm$^2$ / GeV / POT")
        axs[1, col].set(title=f"{det}: true baseline (parent decay vertex → interaction)", xlabel="L [m]",
                        ylabel="fraction / m")
        axs[0, col].legend(fontsize=8); axs[1, col].legend(fontsize=8)
        for a in axs[:, col]:
            a.grid(alpha=.3)
    fig.suptitle("SIREN dk2nu flux tables (fiducial-volume averaged). The baseline spread is the decay-pipe length "
                 "(BNB 50 m, NuMI 675 m) — it smears the oscillation phase at short L.", fontsize=10)
    save(fig, "fig1_flux_baseline.png")


# ---------------------------------------------------------------- fig 2
def fig_prob(b):
    dm2, Ue2, Um2 = b["dm2"], b["Ue2"], b["Um2"]
    LE = np.logspace(-1.5, 1.5, 600)                       # m/MeV = km/GeV
    S = np.sin(O.K_OSC * dm2 * LE) ** 2
    fig, (a, b2) = plt.subplots(2, 1, figsize=(10, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.2]))
    a.plot(LE, O.prob("mu", "e", S, Ue2, Um2), label=r"$P(\nu_\mu\to\nu_e)$")
    a.plot(LE, O.prob("e", "e", S, Ue2, Um2), label=r"$P(\nu_e\to\nu_e)$")
    a.plot(LE, O.prob("mu", "mu", S, Ue2, Um2), label=r"$P(\nu_\mu\to\nu_\mu)$")
    a.plot(LE, O.prob("mu", "s", S, Ue2, Um2), label=r"$P(\nu_\mu\to\nu_s)$ (NC deficit)")
    a.set(xscale="log", ylabel="probability",
          title=f"3+1 at our MiniBooNE best fit: Δm²={dm2:.3g} eV², |Ue4|²={Ue2:.3g}, |Uμ4|²={Um2:.3g}")
    a.legend(); a.grid(alpha=.3, which="both")
    for det, beam in (("SBND", "BNB"), ("MicroBooNE", "BNB"), ("MiniBooNE", "BNB"), ("ICARUS", "NuMI")):
        z = np.load(os.path.join(TAB, f"flux_{beam}.npz")); E = z["E_edges"]; Ec = .5 * (E[1:] + E[:-1]) * 1e3
        L = z[det + "/L_edges"]; Lc = .5 * (L[1:] + L[:-1]); phi = z[det + "/phi"][0]          # nu_mu
        x = (Lc[None, :] / np.maximum(Ec[:, None], 1e-9)).ravel(); w = phi.ravel()
        h, e = np.histogram(x, bins=np.logspace(-1.5, 1.5, 120), weights=w)
        b2.step(.5 * (e[1:] + e[:-1]), h / h.max(), where="mid", label=det)
    b2.set(xscale="log", xlabel="L/E [m/MeV = km/GeV]", ylabel=r"$\nu_\mu$ flux (norm.)")
    b2.legend(); b2.grid(alpha=.3, which="both")
    save(fig, "fig2_probabilities.png")


# ---------------------------------------------------------------- fig 3
def fig_mb(b):
    mb = mb_fit.MB(True)
    dm2, Ue2, Um2 = b["dm2"], b["Ue2"], b["Um2"]
    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    E = mb_fit.E_EDGES; Ew = np.diff(E) * 1e3; EM = mb_fit.MU_EDGES; Mw = np.diff(EM) * 1e3
    con = mb.constrained(dm2, Ue2, Um2); con0 = mb.constrained(1.0, 0.0, 0.0)
    for k, (m, tag) in enumerate(zip(mb.modes, (r"$\nu$ mode", r"$\bar\nu$ mode"))):
        c = m.components(dm2, Ue2, Um2); a = axs[0, k]
        bottom = np.zeros(len(Ew))
        for key, lab, col in (("misid", r"$\nu_\mu$-induced misID (osc.)", "#bbbbbb"),
                              ("intrinsic", r"intrinsic $\nu_e$ (after disapp.)", "#8fbcd4"),
                              ("app", r"$\nu_\mu\to\nu_e$ appearance", "#e8a33d")):
            a.bar(E[:-1], c[key] / Ew, Ew / 1e3, bottom=bottom, align="edge", color=col, label=lab)
            bottom = bottom + c[key] / Ew
        a.step(E, np.r_[m.bkg, m.bkg[-1]] / np.r_[Ew, Ew[-1]], where="post", color="purple", ls="--", label="SM (unconstr.)")
        a.step(E, np.r_[con0[k], con0[k][-1]] / np.r_[Ew, Ew[-1]], where="post", color="purple", ls=":", label=r"SM ($\nu_\mu$-constr.)")
        a.step(E, np.r_[con[k], con[k][-1]] / np.r_[Ew, Ew[-1]], where="post", color="k", label=r"3+1 ($\nu_\mu$-constr.)")
        ec = .5 * (E[1:] + E[:-1])
        a.errorbar(ec, m.data_e / Ew, np.sqrt(m.data_e) / Ew, fmt="ko", ms=4, label="data")
        a.set(title=f"MiniBooNE {tag} ν_e-like", xlabel=r"$E_\nu^{QE}$ [GeV]", ylabel="events / MeV", xlim=(0.2, 1.5))
        a.legend(fontsize=7.5); a.grid(alpha=.3)
        r = axs[1, k]; mc = .5 * (EM[1:] + EM[:-1])
        r.step(EM, np.r_[c["numu"] / m.numu, (c["numu"] / m.numu)[-1]], where="post", color="k", label=r"3+1 / SM ($\langle P_{\mu\mu}\rangle$)")
        r.errorbar(mc, m.data_m / m.numu, np.sqrt(m.data_m) / m.numu, fmt="ko", ms=4, label="data / SM (stat)")
        r.fill_between(EM, 1 - np.r_[np.sqrt(np.diag(mb.F))[2 * mb_fit.NE + k * 30: 2 * mb_fit.NE + k * 30 + mb_fit.NM]] .mean() * np.ones(len(EM)),
                       1 + np.sqrt(np.diag(mb.F))[2 * mb_fit.NE + k * 30: 2 * mb_fit.NE + k * 30 + mb_fit.NM].mean(),
                       color="purple", alpha=.12, label="mean fractional syst. (unconstr.)")
        r.set(title=f"MiniBooNE {tag} ν_μ CCQE", xlabel=r"$E_\nu^{QE}$ [GeV]", ylabel="ratio to SM", ylim=(0.7, 1.3))
        r.legend(fontsize=8); r.grid(alpha=.3)
    fig.suptitle(f"MiniBooNE at our 3+1 best fit (Δm²={dm2:.3g} eV², |Ue4|²={Ue2:.3g}, |Uμ4|²={Um2:.3g}); "
                 "appearance from MiniBooNE's own fullosc ntuple, intrinsic/misID split and survival from SIREN×GENIE", fontsize=9)
    save(fig, "fig3_miniboone.png")


# ---------------------------------------------------------------- fig 4
def fig_ub(bdl, bwc):
    fr = ub_fit.FluxRatios(); dl = ub_fit.DL(fr); wc = ub_fit.WC(fr)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    p = (bdl["dm2"], bdl["Ue2"], bdl["Um2"]); c = dl.components(*p); e = dl.d["edges"]; w = np.diff(e)
    bottom = np.zeros(len(w)); a = axs[0]
    for key, lab, col in (("numu_misid", r"$\nu_\mu$ bkg (empirical fit)", "#bbbbbb"), ("intrinsic", r"intrinsic $\nu_e$", "#8fbcd4"),
                          ("app", r"$\nu_\mu\to\nu_e$", "#e8a33d")):
        a.bar(e[:-1], c[key], w, bottom=bottom, align="edge", color=col, label=lab); bottom += c[key]
    a.step(e, np.r_[dl.null, dl.null[-1]], where="post", color="purple", ls="--", label="SM (constr.)")
    a.errorbar(.5 * (e[1:] + e[:-1]), dl.d["data"], np.sqrt(np.maximum(dl.d["data"], 1)), fmt="ko", label="data")
    a.set(title=f"MicroBooNE DL 1e1p at MB+DL best fit (Δm²={p[0]:.3g})", xlabel=r"$E_\nu$ [GeV]", ylabel="events / bin")
    a.legend(fontsize=8); a.grid(alpha=.3)
    p = (bwc["dm2"], bwc["Ue2"], bwc["Um2"]); cc = wc.components(*p)
    for ax, ch in zip(axs[1:], ("nu_eCCFC", "nu_eCCPC")):
        e = wc.w["channels"][ch]["edges"]; x = cc[ch]; bottom = np.zeros(len(e) - 1)
        for key, lab, col in (("bkg", "background (NC, νμCC, dirt, cosmic)", "#bbbbbb"), ("intrinsic", r"intrinsic $\nu_e$", "#8fbcd4"),
                              ("app", r"$\nu_\mu\to\nu_e$", "#e8a33d")):
            ax.bar(e[:-1], x[key], np.diff(e), bottom=bottom, align="edge", color=col, label=lab); bottom += x[key]
        i = wc.chans.index(ch); s = slice(26 * i, 26 * i + 26)
        ax.step(e, np.r_[wc.P0[s], wc.P0[s][-1]], where="post", color="purple", ls="--", label="SM (unconstr.)")
        ax.errorbar(.5 * (e[1:] + e[:-1]), wc.D[s], np.sqrt(np.maximum(wc.D[s], 1)), fmt="ko", ms=4, label="data")
        ax.set(title=f"MicroBooNE WC {ch} at MB+WC best fit (Δm²={p[0]:.3g})", xlabel=r"$E_\nu^{reco}$ [GeV]", ylabel="events / bin", xlim=(0, 2.6))
        ax.legend(fontsize=7.5); ax.grid(alpha=.3)
    save(fig, "fig4_microboone.png")


# ---------------------------------------------------------------- fig 5, 6
def fig_profiles_regions(names):
    fig5, a5 = plt.subplots(figsize=(9, 5.5))
    fig6, a6 = plt.subplots(1, len(names), figsize=(6.2 * len(names), 5.6), squeeze=False)
    for k, n in enumerate(names):
        b, z = best(n); chi = z["chi2"]; dm2 = z["dm2_grid"]; u = z["u_grid"]; mn = np.nanmin(chi)
        prof = np.nanmin(chi.reshape(len(dm2), -1), axis=1) - mn
        a5.plot(dm2, prof, color=f"C{k}", label=f"{n}: best Δm²={b['dm2']:.3g}, Δχ²(null)={b['dchi2']:.1f}")
        if n in PRL:
            a5.axvline(PRL[n][0], color=f"C{k}", ls=":", lw=1)
        # allowed region in (sin^2 2theta_mue, dm2), profiled
        UE, UM = np.meshgrid(u, u, indexing="ij"); S2 = (4 * UE * UM).ravel()
        edges = np.logspace(-4, 0, 61); kk = np.digitize(S2, edges) - 1; s2c = np.sqrt(edges[1:] * edges[:-1])
        Z = np.full((len(dm2), len(s2c)), np.nan)
        flat = chi.reshape(len(dm2), -1)
        for j in range(len(s2c)):
            m = kk == j
            if m.any():
                Z[:, j] = np.nanmin(flat[:, m], axis=1)
        ax = a6[0, k]
        ax.contourf(s2c, dm2, Z - mn, levels=[0] + list(LEV2.values()), colors=["#1f4e79", "#4a86c5", "#8fb8e0", "#d0e2f3"])
        ax.contour(s2c, dm2, Z - mn, levels=list(LEV2.values()), colors="k", linewidths=.6)
        ax.plot(b["sin2_2th"], b["dm2"], "*", color="gold", mec="k", ms=15, label=f"our best fit ({b['sin2_2th']:.3g}, {b['dm2']:.3g})")
        if n in PRL:
            p = PRL[n]; ax.plot(4 * p[1] * p[2], p[0], "X", color="red", mec="k", ms=11, label=f"PRL 129,201801 ({4*p[1]*p[2]:.3g}, {p[0]:.3g})")
        ax.set(xscale="log", yscale="log", xlabel=r"$\sin^2 2\theta_{\mu e}$", ylabel=r"$\Delta m^2_{41}$ [eV$^2$]",
               title=f"{n}: 1σ–4σ (2 dof, profiled)", xlim=(1e-4, 1), ylim=(1e-2, 1e2))
        ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=.3, which="both")
    a5.set(xscale="log", xlabel=r"$\Delta m^2_{41}$ [eV$^2$]", ylabel=r"$\Delta\chi^2$ (profiled over $|U_{e4}|^2,|U_{\mu4}|^2$)", ylim=(0, 30))
    for lab, v in (("1σ (1 dof)", 1), ("2σ", 4), ("3σ", 9)):
        a5.axhline(v, color="gray", ls="--", lw=.8); a5.text(1.1e-2, v + .3, lab, fontsize=8)
    a5.legend(fontsize=8); a5.grid(alpha=.3, which="both"); a5.set_title("Δχ² profile vs Δm² (dotted: PRL best-fit Δm²)")
    save(fig5, "fig5_dchi2_profiles.png"); save(fig6, "fig6_allowed.png")


# ---------------------------------------------------------------- fig 7
def fig_validation():
    g = _blocks(mb_fit._f("-2lnmathcal{L}.csv"))[0][1]; dm, s2, ll = g[:, 0], g[:, 1], g[:, 2]
    mb = mb_fit.MB(True, logdet=True)
    rng = np.random.default_rng(1); idx = rng.choice(len(ll), 1500, replace=False)
    ours = np.array([mb.nll2(dm[i], s2=s2[i]) for i in idx])
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    axs[0].scatter(ll[idx], ours, s=4); lo, hi = ll[idx].min(), ll[idx].max()
    axs[0].plot([lo, hi], [lo, hi], "r--", lw=1)
    axs[0].set(xlabel="official MiniBooNE −2lnL (HEPData, 2ν combined fit)", ylabel="this implementation",
               title=f"2ν closure: mean diff {np.mean(ours - ll[idx]):+.3f}, rms {np.std(ours - ll[idx]):.3f}")
    axs[0].grid(alpha=.3)
    # official contour vs ours (Delta = 2.30, 11.83 around the official min)
    D = np.unique(dm); S = np.unique(s2)
    Lg = np.full((len(D), len(S)), np.nan); Lg[np.searchsorted(D, dm), np.searchsorted(S, s2)] = ll
    sub_d = D[::4]; sub_s = S[::4]
    Og = np.array([[mb.nll2(d, s2=s) for s in sub_s] for d in sub_d])
    for Z, x, y, col, lab in ((Lg - np.nanmin(Lg), S, D, "k", "official"), (Og - np.nanmin(Og), sub_s, sub_d, "r", "ours")):
        axs[1].contour(x, y, Z, levels=[2.30, 11.83], colors=col, linestyles=["-", "--"])
        axs[1].plot([], [], color=col, label=lab)
    axs[1].set(xscale="log", yscale="log", xlabel=r"$\sin^2 2\theta$", ylabel=r"$\Delta m^2$ [eV$^2$]",
               title="MiniBooNE 2ν allowed regions (1σ solid, 3σ dashed)")
    axs[1].legend(); axs[1].grid(alpha=.3, which="both")
    z = np.load(os.path.join(TAB, "flux_BNB.npz")); E = z["E_edges"]; phi = z["MiniBooNE/phi"].sum(2)
    off = mb_fit.SirenMB._official("BNB_FHC.dat")
    for i, (f, col) in enumerate(zip((14, -14, 12, -12), ("numu", "numubar", "nue", "nuebar"))):
        ours_b = np.array([phi[i][(E[:-1] >= a - 1e-9) & (E[1:] <= b + 1e-9)].sum() * 1e-4 for a, b in zip(off["Elo"], off["Ehi"])])
        ok = (off["Ehi"] <= 3.0) & (off[col] > 0)
        axs[2].plot(off["Ec"][ok], ours_b[ok] / off[col][ok], "-", label=FL[f])
    axs[2].axhline(1, color="k", lw=.8)
    axs[2].set(xlabel=r"$E_\nu$ [GeV]", ylabel="SIREN dk2nu / official BNB flux", ylim=(0.5, 1.5), title="BNB flux at MiniBooNE: SIREN vs official")
    axs[2].legend(); axs[2].grid(alpha=.3)
    save(fig, "fig7_validation.png")


if __name__ == "__main__":
    names = [n for n in ("MB", "MB+DL", "MB+WC") if os.path.exists(os.path.join(OUT, f"fit_{n}.npz"))]
    bmb, _ = best("MB")
    fig_flux(); fig_prob(bmb); fig_mb(bmb)
    if "MB+DL" in names and "MB+WC" in names:
        fig_ub(best("MB+DL")[0], best("MB+WC")[0])
    fig_profiles_regions(names)
    fig_validation()
