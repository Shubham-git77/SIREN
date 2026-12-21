"""HKZ appendix figures: 3D chi2 cubes for Fig. 9/10 (Model I, g_phi = 1) and Fig. 12 (3+1), plus Fig. 11 planes.

usage: python appendix.py cube_I | cube_osc | fig11      -> out/appendix_<name>.npz   (NPROC env)
Cubes are on grids that contain the paper's slice values exactly.
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0")
import hkz  # noqa: E402
from hkz import Params  # noqa: E402

OUT = os.environ.get("OUT", os.path.join(HERE, "out")); os.makedirs(OUT, exist_ok=True)
FIG9_DM2 = [0.1, 0.3, 0.8, 2.0, 7.0, 20.0, 60.0, 240.0, 490.0]
FIG10_UE = [1e-3, 2.2e-3, 4.9e-3, 1.3e-2, 2.1e-2, 4.6e-2, 0.1, 0.2, 0.5]
FIG12_U = [1e-3, 2e-3, 5e-3, 1e-2, 2.1e-2, 5.1e-2, 0.109, 0.234, 0.5]


def merged(lo, hi, n, extra):
    return np.unique(np.round(np.r_[np.logspace(np.log10(lo), np.log10(hi), n), extra], 12))


GRIDS = {
    "cube_I": dict(model="I", g=1.0, dm2=merged(0.1, 1e5, 36, FIG9_DM2), ue=merged(1e-4, 0.5, 34, FIG10_UE), um=merged(1e-4, 0.5, 40, [])),
    "cube_osc": dict(model="osc", g=0.0, dm2=merged(0.01, 100, 40, []), ue=merged(1e-3, 0.5, 30, FIG12_U), um=merged(1e-3, 0.5, 30, FIG12_U)),
}
_W = {}


def _init():
    _W["mb"] = hkz.MiniBooNE(); _W["ub"] = hkz.MicroBooNE()
    import mb_fit
    _W["mb0"] = mb_fit.MB()


def _cube_row(args):
    name, i = args
    G = GRIDS[name]; m = G["dm2"][i]
    a = np.full((2, len(G["ue"]), len(G["um"])), np.nan)
    for j, ue in enumerate(G["ue"]):
        for k, um in enumerate(G["um"]):
            if ue + um <= 1:
                p = Params(G["model"], m, ue, um, G["g"])
                a[0, j, k] = _W["mb"].chi2(p); a[1, j, k] = _W["ub"].chi2(p)
    return i, a


S2 = np.logspace(-4, -0.3, 45)
DM_APP = np.logspace(-1, np.log10(50), 45)
DM_FULL = np.logspace(-2, np.log10(50), 45)
UE_PROF = np.logspace(-3, 0, 40)


def _fig11_row(i):
    app = np.array([_W["mb0"].nll2(DM_APP[i], s2=s) for s in S2])
    full = np.full(len(S2), np.inf)
    for k, s in enumerate(S2):
        for ue in UE_PROF:
            um = s / (4 * ue)
            if um <= 1 and ue + um <= 1:
                full[k] = min(full[k], _W["mb"].chi2(Params("osc", DM_FULL[i], ue, um)))
    return i, app, full


def run(name):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(int(os.environ.get("NPROC", 55)), _init) as pool:
        _init()
        nulls = dict(MB=_W["mb"].chi2_null(), uB=_W["ub"].chi2_null(), MB0=_W["mb0"].nll2(1.0, 0.0, 0.0))
        if name in GRIDS:
            G = GRIDS[name]
            rows = dict(pool.map(_cube_row, [(name, i) for i in range(len(G["dm2"]))]))
            C = np.array([rows[i] for i in range(len(G["dm2"]))])          # (ndm, 2, nue, num)
            np.savez_compressed(os.path.join(OUT, f"appendix_{name}.npz"), MB=C[:, 0], uB=C[:, 1], dm2=G["dm2"], ue=G["ue"],
                                um=G["um"], nulls=json.dumps(nulls))
        else:
            rows = pool.map(_fig11_row, range(len(DM_APP)))
            app = np.array([r[1] for r in sorted(rows, key=lambda t: t[0])]); full = np.array([r[2] for r in sorted(rows, key=lambda t: t[0])])
            np.savez_compressed(os.path.join(OUT, "appendix_fig11.npz"), app=app, full=full, s2=S2, dm_app=DM_APP, dm_full=DM_FULL,
                                nulls=json.dumps(nulls))
    print(name, "done", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
