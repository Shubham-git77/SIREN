"""
Is OUR simulated cos(theta) the same shape as the one Dutta-Kim draw in their
Fig.2 -- and does either match what MiniBooNE measured?

Three sources, three different binnings, so everything is compared as a CDF in
cos(theta), which is binning-independent (within a bin the CDF is interpolated
linearly, i.e. uniform density -- the only approximation here):

  ours   : output/MiniBooNE_fig2_costheta.npz, 20 bins, from fig2_costheta.py
  paper  : duttakim_fig2.py -- the Fig.2 panels digitized by band THICKNESS
           (see that module; it replaced cos_template_{nu,vector_nu}.json, whose
           numbers were wrong). The notes below are kept for the record.

  OLD    : cos_template_{nu,vector_nu}.json, 15 bins, pixel-extracted from the
           Fig.2 signal bands of arXiv:2110.11944 (scalar/pseudo band and the
           blue chi-upscattering band). Shape only -- their normalisation is not
           in the template.

           !! cos_template_nu.json (scalar/pseudo) IS NOT USABLE AS A REFERENCE.
           Measured 2026-08-29: its shape is indistinguishable from MiniBooNE's
           own background AND data AND excess (max |CDF difference| 0.106, 0.097
           and 0.145 respectively, against 0.10-0.15 spread among those three
           themselves). A signal prediction that cannot be told apart from the
           background stack in the same figure is far more likely a
           mis-extraction of that stack than a real prediction. Do not quote a
           scalar/pseudo agreement or disagreement against it.

           cos_template_vector_nu.json IS usable: 54.7% above cos 0.9 and median
           0.909, against background 19.2%/0.645 and excess 24.2%/0.672 -- far
           outside the measured shapes, i.e. a genuinely distinct curve that can
           only be a signal band.
  data   : miniboone_costheta.py, 20 bins, the measured Fig.8 excess
           (arXiv:2006.16883), i.e. data minus MiniBooNE's own background.

Out: output/MiniBooNE_costheta_vs_paper.png
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import miniboone_costheta as MC

d = np.load(os.path.join(HERE, "output", "MiniBooNE_fig2_costheta.npz"), allow_pickle=True)
OUR_EDGES = d["EDGES"]


def cdf(edges, h):
    """CDF evaluated at the bin edges, normalised to 1."""
    h = np.asarray(h, float)
    c = np.concatenate([[0.0], np.cumsum(h)])
    return c / c[-1] if c[-1] > 0 else c


def frac_above(edges, h, x0):
    """Fraction of the distribution above cos = x0, interpolated within the bin."""
    return 1.0 - np.interp(x0, edges, cdf(edges, h))


SRC = {}
for p in ("scalar", "pseudo", "vector"):
    k = "%s_hC" % p
    if k in d.files:
        SRC["ours: %s" % p] = (OUR_EDGES, d[k])
import duttakim_fig2 as DK
for name, key in (("paper Fig.2: scalar band", "scalar"),
                  ("paper Fig.2: vector band", "vector")):
    SRC[name] = (DK.EDGES, DK.SIG[key])
SRC["MiniBooNE measured excess"] = (MC.EDGES, MC.EXCESS.clip(min=0))

STYLE = {"ours: scalar": ("#c0504d", "-"), "ours: pseudo": ("#e08214", "-"),
         "ours: vector": ("#7b3294", "-"),
         "paper Fig.2: scalar band": ("#c0504d", "--"),
         "paper Fig.2: vector band": ("#7b3294", "--"),
         "MiniBooNE measured excess": ("k", "-")}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
print("%-34s %8s %8s %8s" % ("", "cos>0.9", "cos>0.8", "median"))
rows = {}
for name, (e, h) in SRC.items():
    col, ls = STYLE[name]
    lw = 2.4 if name.startswith("MiniBooNE") else 1.8
    a1.step(0.5 * (e[:-1] + e[1:]), np.asarray(h, float) / np.sum(h) / np.diff(e),
            where="mid", color=col, ls=ls, lw=lw, label=name)
    a2.plot(e, cdf(e, h), color=col, ls=ls, lw=lw, label=name)
    f9, f8 = frac_above(e, h, 0.9), frac_above(e, h, 0.8)
    med = np.interp(0.5, cdf(e, h), e)
    rows[name] = (f9, f8, med)
    print("%-34s %7.1f%% %7.1f%% %8.3f" % (name, 100 * f9, 100 * f8, med))

a1.set_xlabel(r"$\cos\theta$"); a1.set_ylabel("normalised density")
a1.set_title("Shape (area-normalised density, binning-corrected)", fontsize=10)
a1.set_xlim(-1, 1); a1.legend(frameon=False, fontsize=8, loc="upper left")
a2.set_xlabel(r"$\cos\theta$"); a2.set_ylabel(r"cumulative fraction below $\cos\theta$")
a2.set_title("CDF -- the binning-independent comparison", fontsize=10)
a2.set_xlim(-1, 1); a2.set_ylim(0, 1); a2.grid(alpha=0.3)
a2.axvline(0.9, color="0.6", lw=0.8, ls=":")
a2.legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle(r"MiniBooNE $\nu$-mode $\cos\theta$: our simulation vs Dutta-Kim Fig.2 vs the measured excess",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = os.path.join(HERE, "output", "MiniBooNE_costheta_vs_paper.png")
fig.savefig(out, dpi=140); plt.close(fig)
print("\nSaved ->", out)
