"""Dutta-Kim arXiv:2110.11944 FIG. 2, nu-mode cos(theta) panels -- digitized.

METHOD: page 4 rendered at 12x with PyMuPDF and read back per pixel column.
  * BACKGROUND  = topmost tan pixel (the "MiniBooNE Background" stack top).
  * SIGNAL      = the FILL THICKNESS of the coloured band in that column
                  (steelblue 70,130,180 top row "chi Upscattering";
                   indianred 205,92,92 bottom row "phi/a Dark Primakoff").

Two earlier methods were tried and REJECTED, both of which inflated the signal:
  1. path-parsing the polygons -- their vertices sit only at bin edges, so per-bin
     tops came out shifted one bin and gave negative signals;
  2. taking the DIFFERENCE of the coloured and tan top edges -- the polygons carry
     a thick grey (0.502) stroke, so even a zero-height band reads as ~7-10 counts.
     That method gave vector 340 ev / 35.6 pct forward, which is wrong.
Band thickness is immune to the stroke because it counts only pure fill pixels. It
does under-read bands thinner than a pixel or two, so bins reading 0.0 may hold a
few events; totals and forward fractions are dominated by the large bins and are safe.

Axis calibration is linear from the 0 / 225 / 550 y-tick labels (8.6333 counts per
PDF pixel, residual 0.34 counts), zero anchored on the plot frame's bottom rule.

VALIDATION: the BACKGROUND read out of this figure agrees with miniboone_costheta.BKG
-- extracted independently from FIG. 8 of MiniBooNE arXiv:2006.16883 -- to 1.3 pct
(vector panel) and 1.5 pct (scalar panel), per-bin differences about 1 count.

BINNING: 20 uniform bins in [-1, 1], the same as MiniBooNE FIG. 8.

NOTE the paper's Fig.2 has no pseudoscalar panel -- it appears only in their Table I.
"""
import numpy as np

EDGES = np.linspace(-1.0, 1.0, 21)
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])

# "MiniBooNE Background", as the paper draws it (the cross-check on the extraction)
BKG_VECTOR = np.array([23.7, 20.9, 24.5, 32.4, 38.1, 33.1, 36.0, 42.4, 56.1, 55.4, 74.8, 84.2, 77.0, 131.7, 129.5, 172.7, 208.6, 256.1, 336.7, 441.0])
BKG_SCALAR = np.array([23.0, 20.9, 24.5, 32.4, 37.4, 33.1, 36.0, 41.7, 56.1, 55.4, 74.8, 83.5, 77.0, 131.7, 128.8, 171.9, 207.9, 256.1, 336.0, 441.0])

# the paper's own signal, background-subtracted, nu-mode
SIG_VECTOR = np.array([0.4, 2.9, 0.0, 0.0, 0.7, 3.6, 0.7, 1.1, 0.7, 3.6, 5.0, 1.4, 0.0, 0.7, 2.2, 6.5, 0.0, 9.4, 26.6, 108.6])
SIG_SCALAR = np.array([0.4, 5.0, 0.0, 0.4, 0.7, 9.4, 1.1, 2.2, 2.2, 11.5, 10.8, 8.6, 6.8, 16.5, 24.5, 15.5, 27.0, 50.4, 61.5, 133.1])

SIG = {"vector": SIG_VECTOR, "scalar": SIG_SCALAR}


def summary():
    for nm in ("vector", "scalar"):
        s = SIG[nm]
        f = s[CENTRES > 0.9].sum() / s.sum()
        print("{:<8s} total {:6.0f} ev   forward (cos>0.9) {:5.1f}%   last bin {:6.0f}"
              .format(nm, s.sum(), 100 * f, s[-1]))


if __name__ == "__main__":
    summary()

# --- nu-mode E_vis panels (column 1 of FIG. 2), digitized 2026-09-14 ----------
# Same fill-thickness method and the same page-3 raster as the cos(theta) arrays
# above. The paper's E_vis binning is 20 UNIFORM 50 MeV bins over 250-1250 MeV,
# read off the band's own step structure rather than assumed.
#
# CROSS-CHECK: the background extracted from the VECTOR panel and from the SCALAR
# panel agree to about 1 count per bin (totals 1778 vs 1775). They are separate
# figures drawing the same MiniBooNE background, so that agreement validates the
# extraction the same way the cos(theta) background validated against FIG. 8 of
# arXiv:2006.16883.
#
# CAVEAT: the paper's E_vis and cos(theta) panels are two projections of the SAME
# events, so their signal totals should agree. They do for the vector (154 from
# E_vis against 174 from cos theta, a 12 percent difference) but NOT for the
# scalar (210 against 388). That inconsistency lives in their figure or in the
# extraction and is unexplained -- do not treat either number as exact. The last
# E_vis bin reads zero background because the panel frame clips it.
EVIS_EDGES = np.arange(250.0, 1251.0, 50.0)          # MeV, 20 uniform bins
EVIS_CENTRES = 0.5 * (EVIS_EDGES[1:] + EVIS_EDGES[:-1])

EVIS_BKG_VECTOR = np.array([280.4, 263.4, 189.7, 172.7, 142.8, 110.6, 97.2, 87.2, 74.9, 64.4, 62.6, 49.8, 45.7, 38.1, 33.4, 25.8, 18.7, 12.3, 8.2, 0.0])
EVIS_BKG_SCALAR = np.array([279.8, 262.8, 189.7, 172.7, 142.8, 110.6, 97.2, 87.2, 74.9, 64.4, 62.6, 49.2, 45.1, 38.1, 33.4, 25.2, 18.7, 12.3, 8.2, 0.0])
EVIS_SIG_VECTOR = np.array([46.2, 36.9, 28.1, 19.9, 7.0, 5.9, 2.3, 3.5, 3.5, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
EVIS_SIG_SCALAR = np.array([52.7, 42.1, 40.4, 19.9, 17.0, 10.5, 7.0, 5.9, 4.7, 2.9, 2.9, 3.5, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0])

EVIS_SIG = {"vector": EVIS_SIG_VECTOR, "scalar": EVIS_SIG_SCALAR}
EVIS_BKG = {"vector": EVIS_BKG_VECTOR, "scalar": EVIS_BKG_SCALAR}


def evis_density(portal):
    """Paper signal as counts per MeV, so it can be rebinned onto any binning."""
    return EVIS_SIG[portal] / np.diff(EVIS_EDGES)


def evis_rebin(portal, edges_gev):
    """Integrate the paper's E_vis signal onto `edges_gev` (GeV bin edges).

    Their 50 MeV bins do not line up with the 11 variable-width HEPData bins, so
    the transfer goes through a density rather than a bin-to-bin map. Outside
    250-1250 MeV the paper shows nothing, so those bins come out zero.
    """
    dens = evis_density(portal)
    out = np.zeros(len(edges_gev) - 1)
    for i, (a, b) in enumerate(zip(edges_gev[:-1] * 1e3, edges_gev[1:] * 1e3)):
        ov = np.clip(np.minimum(EVIS_EDGES[1:], b) - np.maximum(EVIS_EDGES[:-1], a), 0, None)
        out[i] = float((dens * ov).sum())
    return out
