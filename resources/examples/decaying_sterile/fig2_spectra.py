"""HKZ Fig. 2 (and Fig. 7 with KERNEL=hf): MiniBooNE FHC and MicroBooNE FC nu_e-like spectra at
g_phi = 1, m4 = 1 keV, |Umu4|^2 = 3e-3, |Ue4|^2 = 0.05 (MB panel) / 0.10 (uB panel), Model I."""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hkz, mb_fit
from hkz import Params
KER = os.environ.get("KERNEL", "hc")
OUT = os.environ.get("OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
mb = hkz.MiniBooNE(); ub = hkz.MicroBooNE()
pmb = Params("I", 1e6, 0.05, 0.003, 1.0, KER); pub = Params("I", 1e6, 0.10, 0.003, 1.0, KER)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
e = mb_fit.E_EDGES; w = np.diff(e) * 1e3
x = mb.modes[0].pieces(pmb, split=True)
st = [("misID bkg", x["misid"], "#c9c9c9"), (r"$\nu_e$ disappearance", x["intrinsic"], "salmon"),
      (r"$\nu_\mu\to\nu_e$ appearance (decay)", x["app_dec"], "tab:blue"), (r"$\nu_\mu\to\nu_e$ appearance (osc)", x["app_osc"], "tab:green")]
b = np.zeros(len(w))
for lab, v, c in st:
    ax[0].bar(e[:-1], v / w, width=np.diff(e), bottom=b, align="edge", color=c, label=lab, alpha=.85); b = b + v / w
ax[0].step(e, np.r_[x["bkg0"] / w, x["bkg0"][-1] / w[-1]], where="post", color="k", ls="--", label="unoscillated total bkg")
c = 0.5 * (e[1:] + e[:-1]); ax[0].errorbar(c, x["data_e"] / w, np.sqrt(x["data_e"]) / w, fmt="ko", ms=4, label="data")
ax[0].set_xlim(0.2, 1.5); ax[0].set_ylim(0, 8.5); ax[0].set_xlabel(r"Reconstructed $E_\nu^{QE}$ (GeV)"); ax[0].set_ylabel("Events/MeV")
ax[0].set_title(f"MiniBooNE FHC 2020 | $g_\\phi$=1, $m_4$=1 keV, $|U_{{e4}}|^2$=0.05, $|U_{{\\mu4}}|^2$=0.003 [{KER}]", fontsize=9)
ax[0].legend(fontsize=8)
pr = ub.predict(pub, split=True)["nu_eCCFC"]
eu = np.arange(0, 2.6001, 0.1); wu = np.diff(eu) * 1e3
st = [(r"Non-$\nu_e$ bkg", pr["bkg"], "#c9c9c9"), (r"$\nu_e$ disappearance", pr["intrinsic"], "salmon"),
      (r"$\nu_e$ appearance (decay)", pr["app_dec"], "tab:blue"), (r"$\nu_e$ appearance (osc)", pr["app_osc"], "tab:green")]
b = np.zeros(len(wu))
for lab, v, c in st:
    ax[1].bar(eu[:-1], v / wu, width=np.diff(eu), bottom=b, align="edge", color=c, label=lab, alpha=.85); b = b + v / wu
tot0 = pr["bkg"] + pr["intrinsic0"]
ax[1].step(eu, np.r_[tot0 / wu, tot0[-1] / wu[-1]], where="post", color="k", ls="--", label="unoscillated total bkg")
D = ub.D[:26]; cu = 0.5 * (eu[1:] + eu[:-1])
ax[1].errorbar(cu, D / wu, np.sqrt(D) / wu, fmt="ko", ms=4, label="data")
ax[1].set_xlim(0, 2.5); ax[1].set_ylim(0, 0.5); ax[1].set_xlabel(r"Reconstructed $E_\nu$ (GeV)"); ax[1].set_ylabel("Events/MeV")
ax[1].set_title(f"MicroBooNE WC FC | $g_\\phi$=1, $m_4$=1 keV, $|U_{{e4}}|^2$=0.10, $|U_{{\\mu4}}|^2$=0.003 [{KER}]", fontsize=9); ax[1].legend(fontsize=8)
fig.tight_layout(); fn = os.path.join(OUT, f"fig2_spectra_{KER}.png"); fig.savefig(fn, dpi=130)
print(fn)
for k in ("app_osc", "app_dec", "intrinsic", "intrinsic0", "misid"):
    print(f"MB  {k:10s} total {x[k].sum():8.1f}   per MeV (bins) {np.round(x[k] / w, 2)}")
print("MB data - bkg0:", round(float((x['data_e'] - x['bkg0']).sum()), 1))
for k in ("app_osc", "app_dec", "intrinsic", "intrinsic0"):
    print(f"uB  {k:10s} total {pr[k].sum():7.1f}")
