"""
Orr-Sommerfeld solver for the Blasius flat-plate boundary layer
(Chebyshev collocation, locally-parallel, temporal framework).

Lengths are scaled by the displacement thickness delta*, speeds by the free-stream
speed, so Re = U_inf * delta* / nu.  Wall at y = 0, far field at y = ymax.

Same equation as the Poiseuille code:
  A phi = c B phi,   L = D2 - alpha^2 I
  A = U L - U'' + (i/(alpha Re)) L^2,   B = L
Only the base flow U(y), U''(y), the domain, and the BC locations change.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.optimize import brentq


def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(D.sum(axis=1))
    return D, x


# ---------- Base flow: Blasius equation  f''' + 0.5 f f'' = 0 ----------
def blasius_solution(eta_max=60.0):
    """Solve for f, f', f'' on [0, eta_max]. Returns a dense interpolant and delta*."""
    fpp0 = 0.33205733621519630            # f''(0), found by shooting so that f'(inf) = 1

    def rhs(eta, s):
        f, fp, fpp = s
        return [fp, fpp, -0.5 * f * fpp]

    sol = solve_ivp(rhs, [0, eta_max], [0, 0, fpp0], rtol=1e-12, atol=1e-14,
                    dense_output=True)
    f_end, fp_end, _ = sol.y[:, -1]
    delta_star = eta_max - f_end          # displacement thickness in eta units (~1.7208)
    return sol, delta_star, fp_end


def blasius_base_flow(y, sol, delta_star):
    """U(y) and U''(y) with y measured in units of delta*."""
    eta = y * delta_star
    f, fp, fpp = sol.sol(eta)
    U = fp
    # U'' wrt y:  d^2U/dy^2 = delta*^2 * f''' = delta*^2 * (-0.5 f f'')
    Upp = delta_star**2 * (-0.5 * f * fpp)
    return U, Upp


# ---------- OS eigenvalue problem ----------
def os_blasius(alpha, Re, N=120, ymax=40.0, base=None):
    if base is None:
        base = blasius_solution(eta_max=ymax * 1.7208 + 5)
    sol, delta_star, _ = base

    D1, x = cheb(N)
    y = ymax * (1 + x) / 2                # x=+1 -> y=ymax (far),  x=-1 -> y=0 (wall)
    D = (2 / ymax) * D1                   # chain rule for the mapping
    D2 = D @ D
    D4 = D2 @ D2
    I = np.eye(N + 1)

    U, Upp = blasius_base_flow(y, sol, delta_star)

    L = D2 - alpha**2 * I
    L2 = D4 - 2 * alpha**2 * D2 + alpha**4 * I
    A = (np.diag(U) @ L - np.diag(Upp) + (1j / (alpha * Re)) * L2).astype(complex)
    B = L.astype(complex)

    # BCs: phi = phi' = 0 at far field (index 0,1) and at the wall (index N, N-1)
    A[0, :] = I[0, :];      B[0, :] = 0
    A[1, :] = D[0, :];      B[1, :] = 0
    A[N, :] = I[N, :];      B[N, :] = 0
    A[N - 1, :] = D[N, :];  B[N - 1, :] = 0

    c, V = eig(A, B)
    keep = np.isfinite(c)
    return c[keep], V[:, keep], y


def ts_mode(alpha, Re, N=120, ymax=40.0, base=None):
    """Pick the TS mode: most unstable eigenvalue with a physical wave speed (0 < c_r < 1)."""
    c, V, y = os_blasius(alpha, Re, N, ymax, base)
    ok = (c.real > 0.05) & (c.real < 1.0) & (np.abs(c.imag) < 1)
    idx = np.where(ok)[0]
    i = idx[np.argmax(c.imag[idx])]
    return c[i], V[:, i], y


def critical_reynolds(N=120, ymax=40.0, base=None):
    """Scan alpha, find the lowest Re at which c_i = 0 (lower branch) -> critical Re."""
    if base is None:
        base = blasius_solution(eta_max=ymax * 1.7208 + 5)
    best = (np.inf, None)
    for alpha in np.arange(0.24, 0.36, 0.01):
        f = lambda Re: ts_mode(alpha, Re, N, ymax, base)[0].imag
        try:
            Re0 = brentq(f, 300, 800, xtol=0.01)
        except ValueError:
            continue
        if Re0 < best[0]:
            best = (Re0, alpha)
    return best


if __name__ == "__main__":
    sol, ds, fp_end = blasius_solution(60)
    print("TEST 1: base flow")
    print(f"  f''(0)   = 0.33205734 (input)")
    print(f"  delta*   = {ds:.5f}   (reference 1.72078 in eta units)")
    print(f"  f'(60)   = {fp_end:.8f} (should be 1)")

    base = blasius_solution(eta_max=40 * 1.7208 + 5)

    print("\nTEST 2: convergence in N  (alpha=0.3, Re=1000, ymax=40)")
    for N in [80, 100, 120, 160]:
        c, _, _ = ts_mode(0.3, 1000, N, 40, base)
        print(f"  N={N:4d}  c = {c.real:.7f} + {c.imag:.7f}i")

    print("\nTEST 3: independence from ymax  (alpha=0.3, Re=1000, N=120)")
    for ym in [25, 40, 60]:
        b = blasius_solution(eta_max=ym * 1.7208 + 5)
        c, _, _ = ts_mode(0.3, 1000, 120, ym, b)
        print(f"  ymax={ym:3d}  c = {c.real:.7f} + {c.imag:.7f}i")

    print("\nTEST 4: critical Reynolds number")
    Rec, ac = critical_reynolds(120, 40, base)
    print(f"  Re_crit ~ {Rec:.1f} at alpha ~ {ac:.2f}   (reference ~520, alpha ~0.30)")
