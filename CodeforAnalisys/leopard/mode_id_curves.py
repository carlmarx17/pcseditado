"""LEOPARD dispersion curves for the mode-identification figure of the article.

Initial ion state of the ion-cyclotron runs (beta_par_i = 5, A_i = 2, electrons beta 1
isotropic), for bi-Maxwellian, kappa_0 = 5 and kappa_0 = 3 ions (mkdist.py, PSC same-T
convention):
- parallel ion-cyclotron branch (theta = 0.5 deg): omega_r(k), gamma(k);
- mirror branch at theta = 45 deg, the angle of box mode (1,1): gamma(k), non-propagating roots.

Usage: python mode_id_curves.py OUTDIR
Writes OUTDIR/leopard_mode_id_curves.npz with arrays ic_<tag> and mirror45_<tag>, columns
(k d_i, omega_r / Omega_ci, gamma / Omega_ci), tag in (max, k5, k3).
"""
import os, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp, mkdist

BPAR, A = 5.0, 2.0
ELECTRONS = dict(beta_par=1.0, beta_perp=1.0)
CASES = (("max", None, 20.0, 255, 128), ("k5", 5.0, 20.0, 255, 128), ("k3", 3.0, 30.0, 301, 151))


def ic_curve(distr):
    out, _ = lp.run(0.15, 0.90, 31, 0.5, (0.25, 0.08), (0.02, 0.004),
                    ions=dict(beta_par=BPAR, beta_perp=A * BPAR), electrons=ELECTRONS, distr=distr)
    return out


def mirror_curve(distr, ks=np.linspace(0.10, 0.70, 25), seeds=(0.01, 0.03, 0.06, 0.09)):
    """Best non-propagating root at each k (several Muller seeds, as in grid.py)."""
    rows = []
    for k in ks:
        best = None
        for g in seeds:
            try:
                out, _ = lp.run(k, k * 1.001, 3, 45.0, (1e-4, g), (0.0, 0.0),
                                ions=dict(beta_par=BPAR, beta_perp=A * BPAR),
                                electrons=ELECTRONS, distr=distr, timeout=600)
            except Exception:
                continue
            if len(out) and abs(out[0, 1]) < 1e-3 and (best is None or out[0, 2] > best[2]):
                best = out[0]
        if best is not None:
            rows.append(best)
    return np.array(rows).reshape(-1, 3)


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix="leopard_dist_")
    paths = {}
    for tag, kappa, vmax, npar, nperp in CASES:
        paths[tag] = os.path.join(work, f"dist_{tag}.dat")
        mkdist.write(paths[tag], BPAR, A * BPAR, kappa, vmax, npar, nperp)
    jobs = {}
    with ThreadPoolExecutor(6) as ex:
        for tag in paths:
            jobs[f"ic_{tag}"] = ex.submit(ic_curve, paths[tag])
            jobs[f"mirror45_{tag}"] = ex.submit(mirror_curve, paths[tag])
        res = {name: f.result() for name, f in jobs.items()}
    np.savez(os.path.join(outdir, "leopard_mode_id_curves.npz"), **res)
    for name, arr in res.items():
        print(name, arr.shape, "max gamma" if len(arr) else "", arr[:, 2].max() if len(arr) else "")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
