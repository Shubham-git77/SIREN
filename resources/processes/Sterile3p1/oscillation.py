"""3+1 short-baseline oscillation probabilities (one dominant mass splitting).

The model is the "full 3+1" of MiniBooNE+MicroBooNE, PRL 129, 201801 (2022), arXiv:2201.01724:
one sterile state, U_tau4 = 0, and Delta m^2_41 >> the atmospheric/solar splittings.
Then, for any alpha, beta in {e, mu, s}:

    P(alpha -> beta) = delta_ab - 4 |U_a4|^2 (delta_ab - |U_b4|^2) sin^2(1.267 dm2 L / E)

with dm2 in eV^2, L in m, E in MeV (equivalently L km / E GeV). CP violation does not
enter at one dominant splitting, so neutrinos and antineutrinos share these formulae.

    P_mue  = sin^2(2 theta_mue) S,  sin^2(2 theta_mue) = 4 |Ue4|^2 |Umu4|^2
    P_ee   = 1 - 4 |Ue4|^2 (1 - |Ue4|^2) S
    P_mumu = 1 - 4 |Umu4|^2 (1 - |Umu4|^2) S
    P_mus  = 4 |Umu4|^2 |Us4|^2 S,  |Us4|^2 = 1 - |Ue4|^2 - |Umu4|^2   (NC deficit)

S is sin^2 of the phase, averaged over a (L, E) cell (see `avg_sin2`) so that a coarse
grid does not alias fast oscillations at large dm2: in the fast limit S -> 1/2, as it must.
"""
import numpy as np

K_OSC = 1.267          # 1.267 * dm2[eV^2] * L[m] / E[MeV]  (= L[km]/E[GeV])

FLAV = {"e": 0, "mu": 1}


def _mean_sin2(xlo, xhi):
    """<sin^2 x> for x uniform in [xlo, xhi] (vectorised; exact)."""
    dx = xhi - xlo
    small = np.abs(dx) < 1e-6
    safe = np.where(small, 1.0, dx)
    avg = 0.5 - (np.sin(2 * xhi) - np.sin(2 * xlo)) / (4 * safe)
    return np.where(small, np.sin(0.5 * (xlo + xhi)) ** 2, avg)


def avg_sin2(dm2, L_lo, L_hi, E_lo, E_hi, n_sub=4):
    """sin^2(1.267 dm2 L/E) averaged over the cell [L_lo,L_hi] x [E_lo,E_hi].

    L in m, E in GeV. Exact in L (closed form), Simpson-like midpoint sampling in E with
    n_sub points; the phase varies as 1/E so a few points suffice once L is integrated.
    Arrays broadcast: pass E as column (nE,1) and L as row (1,nL) to get (nE,nL).
    """
    E_lo = np.asarray(E_lo, float); E_hi = np.asarray(E_hi, float)
    out = 0.0
    for k in range(n_sub):
        f = (k + 0.5) / n_sub
        E = (E_lo + f * (E_hi - E_lo)) * 1e3          # MeV
        c = K_OSC * dm2 / E
        out = out + _mean_sin2(c * L_lo, c * L_hi)
    return out / n_sub


def prob(src, dst, S, Ue2, Um2):
    """P(src -> dst) given the averaged S. src in {'e','mu'}, dst in {'e','mu','s'}.

    Ue2 = |U_e4|^2, Um2 = |U_mu4|^2. Returns an array like S.
    """
    U = {"e": Ue2, "mu": Um2, "s": 1.0 - Ue2 - Um2}
    if src == dst:
        return 1.0 - 4 * U[src] * (1 - U[src]) * S
    return 4 * U[src] * U[dst] * S


def nc_survival(src, S, Ue2, Um2):
    """Fraction of a src-flavour beam that is still active (NC rate factor) = 1 - P(src->s)."""
    return 1.0 - prob(src, "s", S, Ue2, Um2)


def sin2_2theta_mue(Ue2, Um2):
    return 4 * Ue2 * Um2


def check_physical(Ue2, Um2):
    """Unitarity: |Ue4|^2 + |Umu4|^2 <= 1 (U_tau4 = 0 leaves the rest in |Us4|^2)."""
    return (Ue2 >= 0) & (Um2 >= 0) & (Ue2 + Um2 <= 1)


if __name__ == "__main__":
    # self-checks: unitarity of each row and the fast-oscillation limit
    rng = np.random.default_rng(1)
    for _ in range(5):
        Ue2, Um2 = rng.uniform(0, .5, 2)
        S = rng.uniform(0, 1)
        for a in ("e", "mu"):
            tot = sum(prob(a, b, S, Ue2, Um2) for b in ("e", "mu", "s"))
            assert abs(tot - 1) < 1e-12, tot
    s_fast = avg_sin2(1000.0, 500, 510, 0.5, 0.55)
    assert abs(s_fast - 0.5) < 0.02, s_fast
    s_slow = avg_sin2(1e-4, 500, 501, 0.5, 0.501)
    assert abs(s_slow - np.sin(K_OSC * 1e-4 * 500.5 / 500.5) ** 2) < 1e-8
    print("oscillation.py self-checks OK; fast limit <S> =", round(float(s_fast), 4))
