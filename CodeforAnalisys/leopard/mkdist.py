"""Write a gyrotropic ion distribution file for LEOPARD (mode 1): columns v_par, v_perp, f.

Velocities in v_A; f is normalized to 1 in 3-D. bi-kappa with the same second moment as the
bi-Maxwellian (the PSC convention): theta^2 = (2 - 3/kappa) k_B T / m, i.e.
theta_par^2 = (2 - 3/kappa) beta_par / 2 in v_A units. write() returns (n, beta_par, beta_perp)
recomputed from the grid, as a check of normalization and moments.
For kappa = 3 use vmax = 30 and npar x nperp = 301 x 151, otherwise the tail is truncated.
"""
import numpy as np
from scipy.special import gammaln
def grid(bpar, bperp, kappa=None, vmax=20.0, npar=255, nperp=128):
    """Return vpa, vpe, F and the recomputed (n, beta_par, beta_perp)."""
    vpa = np.linspace(-vmax, vmax, npar); vpe = np.linspace(0, vmax, nperp)
    P, Q = np.meshgrid(vpa, vpe, indexing="ij")
    if kappa is None:
        F = np.exp(-P**2/bpar - Q**2/bperp) / (np.pi**1.5 * bperp * np.sqrt(bpar))
    else:
        tpa2 = (2 - 3/kappa) * bpar/2; tpe2 = (2 - 3/kappa) * bperp/2
        lognorm = gammaln(kappa+1) - gammaln(kappa-0.5) - 1.5*np.log(np.pi*kappa) - 0.5*np.log(tpa2) - np.log(tpe2)
        F = np.exp(lognorm - (kappa+1)*np.log1p(P**2/(kappa*tpa2) + Q**2/(kappa*tpe2)))
    F[F < 1e-300] = 0.0
    # checks: 3D normalization and second moments
    dpa, dpe = vpa[1]-vpa[0], vpe[1]-vpe[0]
    n = 2*np.pi*np.sum(F*Q)*dpa*dpe
    Tpa = 2*np.pi*np.sum(F*Q*P**2)*dpa*dpe/n; Tpe = 2*np.pi*np.sum(F*Q**3)*dpa*dpe/n/2
    return vpa, vpe, F, (n, 2*Tpa, 2*Tpe)   # 2<v^2> per direction = beta in vA units


def write(path, bpar, bperp, kappa=None, vmax=20.0, npar=255, nperp=128):
    vpa, vpe, F, moments = grid(bpar, bperp, kappa, vmax, npar, nperp)
    with open(path, "w") as f:
        for i in range(npar):
            for j in range(nperp):
                f.write(f"{vpa[i]:.10e} {vpe[j]:.10e} {F[i,j]:.10e}\n")
    return moments


if __name__ == "__main__":
    # initial ion states of the mirror moderate runs: beta_par = 5, A = 2
    for tag, k, vmax, npar, nperp in (("max", None, 20.0, 255, 128), ("k5", 5.0, 20.0, 255, 128),
                                      ("k3", 3.0, 30.0, 301, 151)):
        print(tag, write(f"dist_{tag}_init.dat", 5.0, 10.0, k, vmax, npar, nperp))
