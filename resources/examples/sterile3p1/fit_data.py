"""3+1 fits to real data on a (dm2, |Ue4|^2, |Umu4|^2) grid.

Samples: 'DL' (uB 1e1p), 'WC' (uB inclusive) [ub_fit.py]; 'MB' once mb_fit.py exists.
Writes out/fit_<combo>.npz with the chi2 cube, the best fit and Delta chi2 to no-oscillation.
Usage: python fit_data.py DL WC [MB ...]   (each argument is one fit; '+' joins samples, e.g. MB+DL)
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ub_fit  # noqa: E402

OUT = os.environ.get("OUT", os.path.join(HERE, "out")); os.makedirs(OUT, exist_ok=True)
DM2 = np.logspace(-2, 2, int(os.environ.get("NDM", 49)))
U = np.concatenate([[0.0], np.logspace(-4, np.log10(float(os.environ.get("UMAX", 1.0))), int(os.environ.get("NU", 30)))])


def samples():
    fr = ub_fit.FluxRatios()
    s = {"DL": ub_fit.DL(fr), "WC": ub_fit.WC(fr)}
    try:
        import mb_fit
        s["MB"] = mb_fit.MB()
    except ImportError:
        pass
    return s


_W = {}


def _init(names):
    S = samples(); _W["parts"] = [S[x] for x in names]


def _slice(i):
    m = DM2[i]; out = np.full((len(U), len(U)), np.nan)
    for j, ue in enumerate(U):
        for k, um in enumerate(U):
            if ue + um <= 1:
                out[j, k] = sum(p.chi2(m, ue, um) for p in _W["parts"])
    return out


def fit(parts, names=None):
    nproc = int(os.environ.get("NPROC", 1))
    if nproc > 1 and names:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(nproc, _init, (names,)) as pool:
            chi = np.array(pool.map(_slice, range(len(DM2))))
    else:
        _W["parts"] = parts
        chi = np.array([_slice(i) for i in range(len(DM2))])
    null = sum(p.chi2_null() for p in parts)
    i, j, k = np.unravel_index(np.nanargmin(chi), chi.shape)
    best = dict(dm2=float(DM2[i]), Ue2=float(U[j]), Um2=float(U[k]), sin2_2th=float(4 * U[j] * U[k]),
                chi2_best=float(chi[i, j, k]), chi2_null=float(null), dchi2=float(null - chi[i, j, k]))
    return chi, best


if __name__ == "__main__":
    S = samples()
    summary = {}
    for arg in sys.argv[1:] or ["DL", "WC"]:
        parts = [S[x] for x in arg.split("+")]
        chi, best = fit(parts, arg.split("+"))
        summary[arg] = best
        np.savez_compressed(os.path.join(OUT, f"fit_{arg}.npz"), chi2=chi, dm2_grid=DM2, u_grid=U, best=json.dumps(best))
        print(arg, json.dumps(best))
    json.dump(summary, open(os.path.join(OUT, "fit_summary.json"), "w"), indent=1)
