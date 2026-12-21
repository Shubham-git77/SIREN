"""MicroBooNE public eLEE inputs (HEPData), parsed into numpy.

DL  = 1e1p CCQE, arXiv:2110.14080, HEPData ins1953568 (doi 10.17182/hepdata.114859)
WC  = Wire-Cell inclusive, arXiv:2110.13978, HEPData ins1953539 v3 (doi 10.17182/hepdata.114862)
Files are the "Download All -> CSV" archives unpacked under data/uB_DL and data/uB_WC.
"""
import csv
import glob
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DL_DIR = glob.glob(os.path.join(HERE, "data", "uB_DL", "HEPData-*"))[0]
WC_DIR = glob.glob(os.path.join(HERE, "data", "uB_WC", "HEPData-*"))[0]


def _blocks(path):
    """HEPData CSV -> list of (header list, float array rows). Blocks are separated by header lines."""
    out = []; hdr = None; rows = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#") or not line.strip():
                if hdr is not None and rows:
                    out.append((hdr, np.array(rows, float))); hdr = None; rows = []
                continue
            if line.startswith("$") or not line[0].isdigit() and line[0] not in "-.":
                if hdr is not None and rows:
                    out.append((hdr, np.array(rows, float))); rows = []
                hdr = next(csv.reader([line]))
                continue
            rows.append([float(x) if x not in ("", "-") else np.nan for x in next(csv.reader([line]))])
    if hdr is not None and rows:
        out.append((hdr, np.array(rows, float)))
    return out


def _mat(path, n=None):
    b = _blocks(path)[0][1]
    i = b[:, 0].astype(int); j = b[:, 1].astype(int)
    n = n or max(i.max(), j.max()) + 1
    M = np.zeros((n, n)); M[i, j] = b[:, 2]
    return M


# ---------------------------------------------------------------- DL (1e1p) ----
def load_dl():
    t1 = _blocks(os.path.join(DL_DIR, "NuEdataandbackground(+LEE)constrainedprediction.csv"))
    get = {h[3].split(" [")[0]: a for h, a in t1}
    edges = np.r_[t1[0][1][:, 1], t1[0][1][-1, 2]] / 1e3
    data = t1[0][1][:, 3]
    bkg_tot = get["1e1p Sample Total Background Prediction (Constrained)"][:, 3]
    numu = get[r"1e1p Sample $\nu_\mu$ Background Prediction (from Empirical Fit)"][:, 3]
    cov = _blocks(os.path.join(DL_DIR, "NuEbackgroundconstrainedfractionalcovariancematrix.csv"))[0][1]
    nb = len(data); F = cov[:, 6].reshape(nb, nb)
    sim = _blocks(os.path.join(DL_DIR, "NuEsimulation.csv"))
    Et = sim[0][1][:, 0] / 1e3; Er = sim[0][1][:, 1] / 1e3
    Et2 = sim[1][1][:, 0] / 1e3; w = sim[1][1][:, 1]
    assert np.allclose(Et, Et2), "simulation blocks not aligned"
    return dict(edges=edges, data=data, bkg_tot=bkg_tot, numu_bkg=numu, nue_intr=bkg_tot - numu,
                fraccov=F, sim_Etrue=Et, sim_Ereco=Er, sim_w=w, pot=6.67e20)


# ---------------------------------------------------------------- WC (inclusive) --
WC_CHANNELS = ["nu_eCCFC", "nu_eCCPC", "nu_muCCFC", "nu_muCCPC"]   # first 4 of the 7-channel cov
WC_NBINS = 26


def load_wc_channel(name):
    b = _blocks(os.path.join(WC_DIR, name + ".csv"))
    edges = np.r_[b[0][1][:, 1], b[0][1][-1, 2]]
    cols = {h[3].split(" [")[0]: a[:, 3] for h, a in b}
    return edges, cols


def load_wc():
    ch = {}
    for c in WC_CHANNELS:
        edges, cols = load_wc_channel(c)
        ch[c] = dict(edges=edges, **cols)
    cov7 = _mat(os.path.join(WC_DIR, "7channelCovarianceMatrix,LEE(x=0.0).csv"))
    res = {}
    for c in ("nu_eCCFC", "nu_eCCPC", "nu_muCCFC", "nu_muCCPC"):
        p = os.path.join(WC_DIR, c + "EnergyResolution.csv")
        if os.path.exists(p):
            res[c] = _mat(p, 60)            # [i_true, i_reco], 0-3 GeV, 0.05 GeV bins
    eff = {}
    for c in ("nu_eCCFC", "nu_eCCPC"):
        b = _blocks(os.path.join(WC_DIR, c + "Efficiency.csv"))[0][1]
        eff[c] = (np.r_[b[:, 1], b[-1, 2]], b[:, 3])
    return dict(channels=ch, cov7=cov7, resolution=res, efficiency=eff, pot=6.369e20)


if __name__ == "__main__":
    d = load_dl()
    print("DL edges", d["edges"], "\n data", d["data"], "\n bkg", d["bkg_tot"].round(2),
          "\n numu bkg", d["numu_bkg"].round(2))
    h = np.histogram(d["sim_Ereco"], d["edges"], weights=d["sim_w"])[0]
    print(" nue intrinsic (bkg - numu)", d["nue_intr"].round(2), "\n sim weights histogrammed  ", h.round(2),
          f"\n sim events {len(d['sim_w'])}, sum w {d['sim_w'].sum():.2f}")
    w = load_wc()
    for c, v in w["channels"].items():
        print("WC", c, {k: (np.round(np.sum(x), 1)) for k, x in v.items() if k != "edges"})
    C = w["cov7"]; print("cov7 shape", C.shape, "diag[0:3]", np.diag(C)[:3], "diag[52:55]", np.diag(C)[52:55])
    print("resolution matrices", {k: v.shape for k, v in w["resolution"].items()})
