"""Generate the figures in figures/: eigenvalue spectrum and neutral stability curves."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from os_poiseuille import os_poiseuille, most_unstable
from os_blasius import blasius_solution, ts_mode


def spectrum():
    c, _, _ = os_poiseuille(1.0, 10000, N=100)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(c.real, c.imag, "k.", ms=4)
    ct, _, _ = most_unstable(1.0, 10000, 100)
    ax.plot(ct.real, ct.imag, "ro", ms=7, label="Tollmien-Schlichting mode")
    ax.set_xlim(0, 1); ax.set_ylim(-1, 0.1)
    ax.set_xlabel(r"$c_r$"); ax.set_ylabel(r"$c_i$")
    ax.set_title(r"Poiseuille OS spectrum ($\alpha=1$, Re=10000)")
    ax.legend(loc="lower left"); fig.tight_layout()
    fig.savefig("figures/poiseuille_spectrum.png", dpi=200); plt.close(fig)


def neutral_poiseuille():
    alphas = np.linspace(0.5, 1.4, 45)
    Res = np.linspace(3000, 15000, 49)
    ci = np.zeros((len(alphas), len(Res)))
    for i, a in enumerate(alphas):
        for j, R in enumerate(Res):
            ci[i, j] = most_unstable(a, R, 60)[0].imag
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.contour(Res, alphas, ci, levels=[0], colors="k")
    ax.plot(5772.22, 1.0205, "ro", label=r"$Re_c=5772.22$")
    ax.set_xlabel("Re"); ax.set_ylabel(r"$\alpha$")
    ax.set_title("Plane Poiseuille flow: neutral stability curve")
    ax.legend(); fig.tight_layout()
    fig.savefig("figures/poiseuille_neutral_curve.png", dpi=200); plt.close(fig)


def neutral_blasius():
    base = blasius_solution(eta_max=40 * 1.7208 + 5)
    alphas = np.linspace(0.08, 0.45, 38)
    Res = np.linspace(250, 2000, 36)
    ci = np.full((len(alphas), len(Res)), np.nan)
    for i, a in enumerate(alphas):
        for j, R in enumerate(Res):
            try:
                ci[i, j] = ts_mode(a, R, 100, 40, base)[0].imag
            except Exception:
                pass
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.contour(Res, alphas, ci, levels=[0], colors="k")
    ax.plot(519.4, 0.30, "ro", label=r"$Re_{crit}\approx 519.4$")
    ax.set_xlabel(r"$Re_{\delta^*}$"); ax.set_ylabel(r"$\alpha$")
    ax.set_title("Blasius boundary layer: neutral stability curve")
    ax.legend(); fig.tight_layout()
    fig.savefig("figures/blasius_neutral_curve.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    spectrum(); neutral_poiseuille(); neutral_blasius()
