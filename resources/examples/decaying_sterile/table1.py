"""HKZ Table I: MiniBooNE best fits per scenario, MicroBooNE dchi2 there, PGOF; SBND / ICARUS Asimov chi2.

Scenarios (as HKZ; |Umu4|^2 < 0.1 for the decay rows):
  osc_full      3+1, (dm2, Ue2, Um2)
  I_gfree       Model I, (g, dm2, Ue2, Um2)          paper best g=3.0, 19 eV^2, 2.0e-2, 1.1e-2
  I_g2.5        Model I, g=2.5                       29 eV^2, 2.1e-2, 9.8e-3
  I_g1          Model I, g=1                         2.4e2 eV^2, 1.3e-2, 1.2e-2
  II_Ue0        Model II, g_e=1e-3, Ue2=0            2.7 keV^2, Um2 1.2e-2
  II_Ue0.1      Model II, g_e=1e-3, Ue2=0.1          8.9 keV^2, Um2 4.5e-3
Grid in log parameters, then Nelder-Mead refinement. Output out/table1.json.
"""
import os
import sys
import json
import itertools
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0")
import hkz  # noqa: E402
from hkz import Params  # noqa: E402

OUT = os.environ.get("OUT", os.path.join(HERE, "out")); os.makedirs(OUT, exist_ok=True)
G = np.logspace
SCEN = {
    #             model  free-param grids (log10 ranges)                       fixed       paper row (dm2, Ue2, Um2, g, dMB, duB)
    "osc_full": ("osc", dict(dm2=G(-1.5, 1.5, 25), Ue2=G(-3, -0.3, 12), Um2=G(-3, -0.3, 12)), {}, (0.18, 3.1e-2, 4.2e-1, 0, -33, 24)),
    "I_gfree": ("I", dict(g=np.linspace(0.5, 4, 8), dm2=G(-0.5, 4, 19), Ue2=G(-3, -0.5, 11), Um2=G(-4, -1, 13)), {}, (19, 2.0e-2, 1.1e-2, 3.0, -33, 24)),
    "I_g2.5": ("I", dict(dm2=G(-0.5, 4, 25), Ue2=G(-3, -0.5, 14), Um2=G(-4, -1, 16)), dict(g=2.5), (29, 2.1e-2, 9.8e-3, 2.5, -33, 22)),
    "I_g1": ("I", dict(dm2=G(-0.5, 4.5, 25), Ue2=G(-3, -0.5, 14), Um2=G(-4, -1, 16)), dict(g=1.0), (240, 1.3e-2, 1.2e-2, 1.0, -33, 23)),
    "II_Ue0": ("II", dict(dm2=G(4, 9, 31), Um2=G(-4, -1, 31)), dict(g=1e-3, Ue2=0.0), (2.7e6, 0.0, 1.2e-2, 1e-3, -35, 20)),
    "II_Ue0.1": ("II", dict(dm2=G(4, 9, 31), Um2=G(-4, -1, 31)), dict(g=1e-3, Ue2=0.1), (8.9e6, 0.1, 4.5e-3, 1e-3, -30, 21)),
}
_W = {}


def _init():
    _W["mb"] = hkz.MiniBooNE(); _W["ub"] = hkz.MicroBooNE()


def mk(model, kw):
    return Params(model, kw["dm2"], kw.get("Ue2", 0.0), kw["Um2"], kw.get("g", 0.0))


def _pt(args):
    model, kw = args
    if kw.get("Ue2", 0) + kw["Um2"] > 1:
        return np.inf, np.inf
    p = mk(model, kw)
    return _W["mb"].chi2(p), _W["ub"].chi2(p)


def scenario(name, pool):
    model, grids, fixed, paper = SCEN[name]
    keys = list(grids)
    pts = [dict(zip(keys, v), **fixed) for v in itertools.product(*grids.values())]
    res = np.array(pool.map(_pt, [(model, k) for k in pts], chunksize=64))
    mbn, ubn = _W["mb"].chi2_null(), _W["ub"].chi2_null()
    out = {}
    for tag, col in (("MB", res[:, 0]), ("MB+uB", res[:, 0] + res[:, 1]), ("uB", res[:, 1])):
        i = int(np.argmin(col)); x0 = np.log10([pts[i][k] for k in keys])
        ub_max = {"Um2": -1.0 if model != "osc" else 0.0}

        def f(lx):
            kw = dict(zip(keys, 10 ** lx), **fixed)
            if kw.get("Um2", 0) > 10 ** ub_max["Um2"] or kw.get("Ue2", 0) + kw["Um2"] > 1:
                return 1e9
            a, b = _pt((model, kw))
            return {"MB": a, "MB+uB": a + b, "uB": b}[tag]
        r = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=400))
        best = dict(zip(keys, (10 ** r.x).tolist()), **fixed)
        a, b = _pt((model, best))
        out[tag] = dict(best=best, chi2_MB=a, chi2_uB=b, dMB=a - mbn, duB=b - ubn)
    out["PGOF"] = out["MB+uB"]["chi2_MB"] + out["MB+uB"]["chi2_uB"] - out["MB"]["chi2_MB"] - out["uB"]["chi2_uB"]
    pp = dict(dm2=paper[0], Ue2=paper[1], Um2=paper[2], g=paper[3])
    a, b = _pt((model, pp))
    out["paper_point"] = dict(params=pp, dMB_ours=a - mbn, duB_ours=b - ubn, dMB_paper=paper[4], duB_paper=paper[5])
    out["nulls"] = dict(MB=mbn, uB=ubn)
    return out


def sbn_at(results):
    sets = {"SBND": ["SBND"], "ICARUS_BNB": ["ICARUS_BNB"], "ICARUS_NuMI": ["ICARUS"], "SBN3": ["SBND", "MicroBooNE", "ICARUS_BNB"]}
    S = {k: hkz.SBN(v) for k, v in sets.items()}
    for name, r in results.items():
        model = SCEN[name][0]
        for tag in ("paper_point", "MB"):
            kw = r[tag]["params"] if tag == "paper_point" else r[tag]["best"]
            r[tag]["sbn_asimov_chi2"] = {k: s.chi2(mk(model, kw)) for k, s in S.items()}


if __name__ == "__main__":
    import multiprocessing as mp
    names = sys.argv[1:] or list(SCEN)
    with mp.get_context("fork").Pool(int(os.environ.get("NPROC", 8)), _init) as pool:
        _init()
        res = {}
        for n in names:
            res[n] = scenario(n, pool)
            r = res[n]
            print(f"{n:9s} MB best {json.dumps({k: float('%.3g' % v) for k, v in r['MB']['best'].items()})} dMB {r['MB']['dMB']:.1f} duB {r['MB']['duB']:.1f} "
                  f"| PGOF {r['PGOF']:.2f} | paper pt: ours dMB {r['paper_point']['dMB_ours']:.1f} duB {r['paper_point']['duB_ours']:.1f} "
                  f"(paper {r['paper_point']['dMB_paper']}, {r['paper_point']['duB_paper']})", flush=True)
    sbn_at(res)
    fn = os.path.join(OUT, "table1.json"); json.dump(res, open(fn, "w"), indent=1, default=float); print(fn)
