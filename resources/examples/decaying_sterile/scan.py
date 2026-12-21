"""chi2 maps on the parameter planes of HKZ (arXiv:2406.04401) Figs. 3, 4, 5, 6, 8.

For every plane point: MiniBooNE (data), MicroBooNE WC (data and Asimov), and Asimov
sensitivities of SBND, ICARUS (BNB, 600 m), ICARUS (NuMI) and the SBN trio SBND+uB+ICARUS(BNB).
Usage: python scan.py <plane> [<plane> ...]    (NPROC env for the row pool; NX/NY grid sizes)
Output: out/scan_<plane>.npz
"""
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0")          # HKZ: NC misID not oscillated
import hkz  # noqa: E402
from hkz import Params  # noqa: E402

OUT = os.environ.get("OUT", os.path.join(HERE, "out")); os.makedirs(OUT, exist_ok=True)
NX, NY = int(os.environ.get("NX", 41)), int(os.environ.get("NY", 41))


def _um_dm(model, g, Ue2, ylo, yhi, kernel="hc", xlo=1e-4, xhi=1e-1):
    return dict(x=np.logspace(np.log10(xlo), np.log10(xhi), NX), y=np.logspace(np.log10(ylo), np.log10(yhi), NY),
                xlab=r"$|U_{\mu4}|^2$", ylab=r"$\Delta m^2_{41}$ [eV$^2$]",
                make=lambda x, y: Params(model, y, Ue2, x, g, kernel))


def _m4_ue(Um2, g=1.0):
    # x = m4 [keV], y = |Ue4|^2 ; dm2 = m4^2   (HKZ Fig. 6 axes)
    return dict(x=np.logspace(np.log10(5e-4), np.log10(60), NX), y=np.logspace(-4, np.log10(0.2), NY), xlab=r"$m_4$ [keV]",
                ylab=r"$|U_{e4}|^2$", make=lambda x, y: Params("I", (x * 1e3) ** 2, y, Um2, g))


# axis ranges follow the paper's figures
PLANES = {
    "fig3a": _um_dm("I", 2.5, 0.05, 0.05, 2e4, xhi=0.6),
    "fig3b": _um_dm("I", 2.5, 0.10, 0.05, 2e4, xhi=0.6),
    "fig4": _um_dm("II", 1e-3, 0.0, 1e4, 1e9, xhi=0.25),          # dm2 in eV^2 (plot in keV^2)
    "fig8": _um_dm("I", 2.5, 0.05, 0.05, 2e4, kernel="hf", xhi=0.6),
    "fig6a": _m4_ue(2.5e-3),
    "fig6b": _m4_ue(1e-2),
}
for k in range(9):                                            # Fig. 5: g_phi^2 = k pi / 2, |Ue4|^2 = 0.05
    PLANES[f"fig5_{k}"] = _um_dm("I", np.sqrt(k * np.pi / 2), 0.05, 0.03, 2e4, xlo=2e-4, xhi=0.25)

SBN_SETS = {"SBND": ["SBND"], "ICARUS_BNB": ["ICARUS_BNB"], "ICARUS_NuMI": ["ICARUS"],
            "SBN3": ["SBND", "MicroBooNE", "ICARUS_BNB"]}
_W = {}


def _init():
    _W["mb"] = hkz.MiniBooNE(); _W["ub"] = hkz.MicroBooNE()
    _W["sbn"] = {k: hkz.SBN(v) for k, v in SBN_SETS.items()}


def _row(args):
    plane, j = args
    P = PLANES[plane]; y = P["y"][j]
    r = {k: np.zeros(len(P["x"])) for k in ["MB", "uB", "uB_asimov"] + list(SBN_SETS)}
    for i, x in enumerate(P["x"]):
        p = P["make"](x, y)
        if p.Ue2 + p.Um2 > 1:
            for v in r.values():
                v[i] = np.nan
            continue
        r["MB"][i] = _W["mb"].chi2(p)
        r["uB"][i] = _W["ub"].chi2(p)
        r["uB_asimov"][i] = _W["ub"].chi2(p, asimov=True)
        for k, s in _W["sbn"].items():
            r[k][i] = s.chi2(p)
    return j, r


def run(plane):
    t0 = time.time()
    P = PLANES[plane]
    nproc = int(os.environ.get("NPROC", 1))
    if nproc > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(nproc, _init) as pool:
            rows = pool.map(_row, [(plane, j) for j in range(len(P["y"]))])
    else:
        _init(); rows = [_row((plane, j)) for j in range(len(P["y"]))]
    if "mb" not in _W:
        _init()
    keys = rows[0][1].keys()
    res = {k: np.array([r[k] for _, r in sorted(rows, key=lambda t: t[0])]) for k in keys}   # (ny, nx)
    p0 = Params("osc", 1.0, 0.0, 0.0)
    nulls = dict(MB=_W["mb"].chi2(p0), uB=_W["ub"].chi2(p0), uB_asimov=0.0, **{k: 0.0 for k in SBN_SETS})
    np.savez_compressed(os.path.join(OUT, f"scan_{plane}.npz"), x=P["x"], y=P["y"], nulls=json.dumps(nulls),
                        xlab=P["xlab"], ylab=P["ylab"], **res)
    print(f"{plane}: done in {time.time() - t0:.0f} s; MB min dchi2 {np.nanmin(res['MB']) - nulls['MB']:.2f}", flush=True)


if __name__ == "__main__":
    for pl in sys.argv[1:]:
        run(pl)
