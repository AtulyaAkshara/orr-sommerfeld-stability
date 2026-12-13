# Orr-Sommerfeld Stability Solvers

Python spectral solvers for the Orr-Sommerfeld equation, used to study the linear temporal stability of two classical flows:

- **Plane Poiseuille flow** (`os_poiseuille.py`)
- **Blasius flat-plate boundary layer** (`os_blasius.py`), with the base flow computed numerically from the Blasius equation

Both codes discretise the equation with **Chebyshev collocation** and solve the resulting generalized eigenvalue problem `A phi = c B phi`, where `c = c_r + i c_i` is the complex wave speed (`c_i > 0` means the disturbance grows).

## Results and validation

| Check | This code | Reference |
|---|---|---|
| Poiseuille, Orszag (1971) eigenvalue (alpha = 1, Re = 10000) | 0.23752649 + 0.00373967i | 0.23752649 + 0.00373967i |
| Poiseuille critical Reynolds number | Re_c = 5772.22 at alpha_c = 1.0205 | 5772.22 at 1.02056 |
| Blasius critical Reynolds number | Re ~ 519.4 at alpha ~ 0.30 | ~ 520 at ~ 0.30 |
| Blasius displacement thickness | 1.72079 | 1.72078 |

Convergence studies for the Blasius solver (`python os_blasius.py`): the Tollmien-Schlichting eigenvalue at alpha = 0.3, Re = 1000 agrees to about six digits between N = 120 and N = 160 Chebyshev points, and is unchanged to six digits when the domain height is varied between 25 and 60 displacement thicknesses.

### Figures

| | |
|---|---|
| ![Poiseuille spectrum](figures/poiseuille_spectrum.png) | ![Poiseuille neutral curve](figures/poiseuille_neutral_curve.png) |
| ![Blasius neutral curve](figures/blasius_neutral_curve.png) | |

## Usage

```bash
pip install -r requirements.txt
python os_poiseuille.py     # Orszag eigenvalue test and growth rate near the critical point
python os_blasius.py        # base flow, convergence in N, domain independence, critical Re
python make_figures.py      # regenerates the figures (about 30 seconds)
```

## Method notes

- Chebyshev differentiation matrices follow Trefethen, *Spectral Methods in MATLAB* (2000).
- Boundary conditions (`phi = phi' = 0` at the walls or far field) replace four rows of the system, and the same rows of `B` are zeroed. This produces spurious infinite eigenvalues, which are filtered out.
- The Blasius solver uses the locally-parallel approximation. Lengths are scaled by the displacement thickness, and the base flow comes from integrating `f''' + 0.5 f f'' = 0` with a high-accuracy ODE solver.

## Roadmap

- Extend the solvers to Falkner-Skan profiles to study the effect of favourable and adverse pressure gradients.
- Use stability-derived quantities as features for a machine-learning model of boundary-layer transition prediction.

## Author

Atulya Akshara, B.Tech Aerospace Engineering, VIT. Contact: atulyaakshara@gmail.com

## License

MIT, see `LICENSE`.
