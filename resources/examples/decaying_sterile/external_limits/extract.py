"""Turn the published limit curves into csv (|Umu4|^2 or sin^2 2theta14, dm2/eV^2).
usage: python extract.py <dir with the arXiv sources src_<id>/>      sources: see README.md here"""
import sys, os, numpy as np, fitz, uproot
S = sys.argv[1]; O = os.path.dirname(os.path.abspath(__file__))


def path(f, i, xt, yt):
    """Points of drawing i; xt, yt = ((page coordinate, log10 value), (.., ..)) for two major ticks."""
    p = fitz.open(os.path.join(S, f))[0]; M = p.rotation_matrix; q = []
    for it in p.get_drawings()[i]["items"]:
        for v in it[1:]:
            v = v * M
            if not q or (v.x, v.y) != q[-1]: q.append((v.x, v.y))
    q = np.array(q); g = lambda v, t: 10 ** (t[0][1] + (v - t[0][0]) * (t[1][1] - t[0][1]) / (t[1][0] - t[0][0])); return np.c_[g(q[:, 0], xt), g(q[:, 1], yt)]


def out(n, a, h):
    np.savetxt(os.path.join(O, n), a, delimiter=",", header=h, fmt="%.6g"); print(n, len(a), "x", a[:, 0].min(), a[:, 0].max(), "dm2", a[:, 1].min(), a[:, 1].max())


f = uproot.open(os.path.join(S, "src_1710.06488/anc/dataRelease.root"))
for c in ("90", "99"): out(f"minos_{c}_3p1.csv", np.c_[f[f"minosPlus{c}CL_0"].values()], f"sin2theta24, dm2; MINOS/MINOS+ {c}% CL, arXiv:1710.06488 data release")
a = path("src_2405.08070/results.pdf", 133, ((142.14, -2), (393.38, 0)), ((10.83, 2), (255.52, -1))); a[:, 0] = (1 - np.sqrt(np.clip(1 - a[:, 0], 0, 1))) / 2
out("icecube_99_3p1.csv", a, "sin2theta24 (from sin2 2theta24), dm2; IceCube 99% CL, arXiv:2405.08070 results figure")
X, Y = ((52.04, -4), (199.66, -1)), ((29.19, 4), (167.61, -1)); D = "src_2406.04401/MH_decay_Umu4SQR_profiled_gfixed_"
out("minos_90_modelI_g2.5.csv", path(D + "2.5_solar.pdf", 25, X, Y), "|Umu4|^2, dm2; MINOS+ 90% CL recast for Model I g=2.5, arXiv:2406.04401 Fig. 3")
out("minos_90_modelII.csv", path(D + "1e-3.pdf", 13, ((60.3, -4), (221., -1)), ((20.86, 9), (175.94, 4))), "|Umu4|^2, dm2; MINOS+ 90% CL recast for Model II g_e=1e-3, arXiv:2406.04401 Fig. 4")
out("dayabay_bugey_90_3p1.csv", path("src_2002.00301/dyb_plot_v7.pdf", 87, ((79.37, -3), (544.25, 0)), ((32.55, 1), (407.71, -3))), "sin2 2theta14, dm2; Daya Bay + Bugey-3 90% CLs, arXiv:2002.00301 Fig. 1")
for n, q in (("check MB 2 sigma edge Model I", path(D + "2.5_solar.pdf", 14, X, Y)),): print(n, q.min(0), q.max(0))
G = "src_2406.04401/IceCube_allslices_0.050.pdf"; X, Y = ((273.04, -3), (389.29, -1)), ((181.49, 4), (280.07, 0))
out("minos_99_modelI_g2.5.csv", path(G, 233, X, Y), "|Umu4|^2, dm2; MINOS+ 99% CL recast for Model I g^2=2pi (g=2.507), arXiv:2406.04401 g-slices figure")
out("icecube_99_modelI_g2.5.csv", path(G, 235, X, Y), "|Umu4|^2, dm2; IceCube 99% CL for g^2=2pi (g=2.507, invisible decay), arXiv:2406.04401 g-slices figure")
c = path(G, 41, ((84.04, -3), (200.29, -1)), ((33.08, 4), (131.66, 0))); m = np.loadtxt(os.path.join(O, "minos_99_3p1.csv"), delimiter=",")
for d in (.3, 1, 10, 100, 500): print("check MINOS 99% g=0 at dm2", d, "recast %.4f official %.4f" % tuple(q[np.argmin(np.abs(np.log(q[:, 1] / d))), 0] for q in (c, m)))
MI, IC = (41, 92, 139, 186, 233, 280, 327, 372, 417), (43, 94, 141, 188, 235, 282, 329, 374, 419)     # g^2 = 0, pi/2 .. 4 pi (for swap_test.py, g free)
for s in range(9):
    X = ((84.04 + 189 * (s % 3), -3), (200.29 + 189 * (s % 3), -1)); Y = (((33.08, 4), (131.66, 0)), ((181.49, 4), (280.07, 0)), ((329.91, 4), (428.48, 0)))[s // 3]
    for n, i in (("minos", MI[s]), ("icecube", IC[s])): out(f"{n}_99_modelI_slice{s}.csv", path(G, i, X, Y), f"|Umu4|^2, dm2; {n} 99% CL, Model I g^2 = {s / 2} pi, arXiv:2406.04401 g-slices figure")
