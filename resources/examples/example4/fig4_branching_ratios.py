"""Reproduce FIG. 4 of Dutta-Kim (arXiv:2110.11944 v3): three-body production
branching ratios for scalars, pseudoscalars and vectors, relative to the
corresponding two-body meson decay.

WHAT THE FIGURE SHOWS, and why it is the paper's central claim. The two-body
decay M -> l nu is HELICITY SUPPRESSED: the meson is spin-0 and the weak current
is V-A, so the amplitude carries a factor m_l, and Gamma ~ m_l^2. Radiating an
extra boson, M -> l nu phi, lifts that suppression because the boson can carry
away the angular momentum instead. The ratio Gamma_3body/Gamma_2body can
therefore be LARGE -- enormously so for the electron channels, where the
two-body mode is suppressed by (m_e/m_mu)^2 ~ 2.3e-5 relative to the muon one.
That is the whole mechanism behind a detectable dark-sector flux from a
charged-meson beam.

Plotted: g_phi^-2 * Gamma(M -> l nu phi) / Gamma(M -> l nu) against the mediator
mass, for M = pi, K and phi = scalar, pseudoscalar, vector. Because our
_C2 scales exactly as the coupling squared, evaluating the width at g = 1 gives
the g^-2-normalised quantity directly.

The two-body reference is computed from the same formalism rather than taken
from the PDG, so the ratio is internally consistent:
    Gamma(M -> l nu) = (G_F f_M V_Mq)^2 m_l^2 (m_M^2 - m_l^2)^2 / (8 pi m_M^3)

VECTOR CONVENTION, worth stating: for the vector our coupling slot is the
kinetic mixing eps and the vertex carries an extra factor e = sqrt(4 pi alpha),
so our "g^-2" for the vector means eps^-2 INCLUDING that e. If the paper
normalises by (e*eps) instead, its vector curves sit a factor e^2 = 0.0917
lower. VECTOR_DIVIDE_E2=1 switches convention.

Env: VECTOR_DIVIDE_E2 (default 0)
Out: output/fig4_branching_ratios.{png,npz} + a table on stdout
"""
import os, sys, math, importlib.util
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
PKG = os.environ.setdefault(
    "SIREN_DNT_DIR",
    os.path.abspath(os.path.join(HERE, "..", "..", "processes", "DarkNewsTables")))
spec = importlib.util.spec_from_file_location("MP", os.path.join(PKG, "MesonProduction.py"))
MP = importlib.util.module_from_spec(spec); sys.modules["MP"] = MP; spec.loader.exec_module(MP)

M_PION, M_KAON = 0.13957, 0.493677
M_ELEC, M_MUON = 0.000511, 0.105658
DIV_E2 = os.environ.get("VECTOR_DIVIDE_E2", "0") == "1"
E2 = 4.0 * math.pi * MP._ALPHA_EM


def gamma_two_body(m_M, m_l):
    """Gamma(M -> l nu) = (G_F f_M V)^2 m_l^2 (m_M^2 - m_l^2)^2 / (8 pi m_M^3)."""
    f_M, V = MP._meson_params(m_M)
    return (MP._GF * f_M * V) ** 2 * m_l ** 2 * (m_M ** 2 - m_l ** 2) ** 2 \
        / (8.0 * math.pi * m_M ** 3)


def ratio_curve(m_M, m_l, kind, n=160):
    """g^-2 Gamma_3(m)/Gamma_2 over the kinematically allowed mediator masses."""
    m_max = m_M - m_l
    ms = np.geomspace(1e-3, m_max * 0.9995, n)          # GeV
    g2 = gamma_two_body(m_M, m_l)
    out = []
    for m in ms:
        try:
            d = MP.MesonThreeBodyDecay(m_M, m_l, float(m), 1.0, mediator_type=kind)
            w = d.total_width()
        except Exception:
            w = 0.0
        if kind == "vector" and DIV_E2:
            w /= E2
        out.append(max(w, 0.0) / g2)
    return ms * 1e3, np.array(out)                       # MeV, ratio


PANELS = [("muon", M_MUON, r"$g_\varphi^{-2}\,\Gamma(\mu\nu\varphi)/\Gamma(\mu\nu)$"),
          ("elec", M_ELEC, r"$g_\varphi^{-2}\,\Gamma(e\nu\varphi)/\Gamma(e\nu)$")]
MESONS = [("K", M_KAON, "tab:red"), (r"$\pi$", M_PION, "tab:blue")]
KINDS  = [("Scalar", "scalar", "-"), ("Pseudoscalar", "pseudoscalar", "--"),
          ("Vector", "vector", ":")]

fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
store = {}
for ax, (ptag, m_l, ylab) in zip(axes, PANELS):
    for mname, m_M, col in MESONS:
        for kname, kind, ls in KINDS:
            x, y = ratio_curve(m_M, m_l, kind)
            store["%s_%s_%s" % (ptag, mname.strip("$\\pi"), kind)] = np.vstack([x, y])
            ax.loglog(x, np.maximum(y, 1e-30), ls, color=col, lw=1.5,
                      label="%s, %s" % (mname, kname))
    ax.set_xlim(1, 1e3); ax.set_ylim(1e-8, 1e4)
    ax.set_xlabel("Boson Mass $m$ [MeV]"); ax.set_ylabel(ylab)
    ax.legend(fontsize=8, loc="upper right", frameon=True)
    ax.grid(alpha=0.25, which="both", lw=0.4)
axes[0].set_title("charged meson decays to a muon", fontsize=10)
axes[1].set_title("charged meson decays to an electron", fontsize=10)
fig.suptitle("Three-body production branching ratios "
             "(our reproduction of Dutta-Kim FIG. 4)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
os.makedirs("output", exist_ok=True)
fig.savefig("output/fig4_branching_ratios.png", dpi=140); plt.close(fig)
np.savez("output/fig4_branching_ratios.npz", **store)

print("Values at m = 1 MeV  (compare against the paper's left/right panels)")
print("%-8s %-14s %12s %12s" % ("lepton", "meson/kind", "ours", ""))
for ptag, m_l, _ in PANELS:
    for mname, m_M, _c in MESONS:
        for kname, kind, _ls in KINDS:
            x, y = ratio_curve(m_M, m_l, kind, n=40)
            print("%-8s %-14s %12.3e" % (ptag, "%s %s" % (mname.strip("$\\pi") or "pi", kname), y[0]))
print("\nkinematic endpoints (m_M - m_l) [MeV]:")
for mname, m_M, _ in MESONS:
    for ptag, m_l, _ in PANELS:
        print("   %-4s %-5s %8.1f" % (mname.strip("$\\pi") or "pi", ptag, (m_M - m_l) * 1e3))
print("\nwrote output/fig4_branching_ratios.{png,npz}")
