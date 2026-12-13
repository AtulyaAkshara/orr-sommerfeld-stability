"""
Orr-Sommerfeld solver for plane Poiseuille flow (Chebyshev collocation).

Flow between walls at y = -1 and y = +1, base flow U(y) = 1 - y^2.
Disturbance: streamfunction phi(y) * exp(i*alpha*(x - c*t)).
  c = c_r + i*c_i  ->  growth rate = alpha * c_i  (c_i > 0 means it grows)

OS equation:
  (U - c)(phi'' - alpha^2 phi) - U'' phi = (1/(i*alpha*Re)) (phi'''' - 2 alpha^2 phi'' + alpha^4 phi)
Rewritten as a generalized eigenvalue problem:  A phi = c B phi
  L = D2 - alpha^2 I
  A = U*L - U'' + (i/(alpha*Re)) * L^2
  B = L
"""
import numpy as np
from scipy.linalg import eig


def cheb(N):
    """Chebyshev points x (N+1 of them, from +1 to -1) and differentiation matrix D.
    Translated from Trefethen, Spectral Methods in MATLAB."""
    if N == 0:
        return np.zeros((1, 1)), np.array([1.0])
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(D.sum(axis=1))
    return D, x


def os_poiseuille(alpha, Re, N=80):
    """Return eigenvalues c and eigenvectors phi for given alpha and Re."""
    D, y = cheb(N)
    D2 = D @ D
    D4 = D2 @ D2
    I = np.eye(N + 1)

    U = 1 - y**2          # base flow
    Upp = -2 * np.ones_like(y)   # U''

    # L = D2 - alpha^2 I ,  L^2 = D4 - 2 alpha^2 D2 + alpha^4 I
    L = D2 - alpha**2 * I
    L2 = D4 - 2 * alpha**2 * D2 + alpha**4 * I

    A = np.diag(U) @ L - np.diag(Upp) + (1j / (alpha * Re)) * L2
    B = L.astype(complex)
    A = A.astype(complex)

    # Boundary conditions: phi = 0 and phi' = 0 at both walls.
    # Replace 4 rows (two at each end) with the BC equations, and zero the
    # same rows in B (this creates harmless infinite eigenvalues we filter out).
    A[0, :] = I[0, :]; B[0, :] = 0                 # phi(+1) = 0
    A[1, :] = D[0, :]; B[1, :] = 0                 # phi'(+1) = 0
    A[N, :] = I[N, :]; B[N, :] = 0                 # phi(-1) = 0
    A[N - 1, :] = D[N, :]; B[N - 1, :] = 0         # phi'(-1) = 0

    c, V = eig(A, B)
    keep = np.isfinite(c) & (np.abs(c) < 10)       # drop infinite / huge spurious values
    return c[keep], V[:, keep], y


def most_unstable(alpha, Re, N=80):
    c, V, y = os_poiseuille(alpha, Re, N)
    i = np.argmax(c.imag)
    return c[i], V[:, i], y


if __name__ == "__main__":
    # TEST 1: known eigenvalue (Orszag 1971): c = 0.23752649 + 0.00373967i
    print("Test 1: alpha=1, Re=10000")
    for N in [40, 60, 80, 100]:
        c, _, _ = most_unstable(1.0, 10000, N)
        print(f"  N={N:4d}  c = {c.real:.8f} + {c.imag:.8f}i")
    print("  Reference: 0.23752649 + 0.00373967i")

    # TEST 2: neutral stability near the critical point (Re_c ~ 5772.2, alpha_c ~ 1.0206)
    print("\nTest 2: growth rate near critical point (alpha=1.0206)")
    for Re in [5000, 5772, 6500]:
        c, _, _ = most_unstable(1.0206, Re, 80)
        print(f"  Re={Re}  c_i = {c.imag:+.6f}  ->", "grows" if c.imag > 0 else "decays")
