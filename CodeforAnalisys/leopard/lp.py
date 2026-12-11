"""Small driver for LEOPARD (Astfalk & Jenko 2017): write input.dat, run dsolve in a fresh
directory, parse omega.dat.

LEOPARD solves the full linear Vlasov-Maxwell dispersion relation at arbitrary angle, for
bi-Maxwellian species (mode 0) or a gyrotropic distribution read from a file (mode 1).
Units: k in d_i^-1, omega and gamma in Omega_ci, velocities in v_A.

The executable is taken from $LEOPARD_EXE (default ~/opt/LEOPARD_nt/dsolve). Build it without
floating-point traps (see README.md): with -ffpe-trap the oblique runs die with SIGILL.
"""
import subprocess, tempfile, os, shutil, numpy as np
EXE = os.path.expanduser(os.environ.get("LEOPARD_EXE", "~/opt/LEOPARD_nt/dsolve"))
DELTA = 1/176.8   # Omega_ci/omega_pi = vA/c of the PSC mirror runs
MR = 200.0        # m_i/m_e of the PSC mirror runs

def run(k0, k1, nk, theta, guess, inc=(0.0, 0.0), ions=None, electrons=None,
        distr=None, rf=1e-3, eps=1e-6, timeout=3000):
    """Return (rows, process). rows: array of (k, omega_r, gamma), one per k that converged.

    ions/electrons: dict(beta_par, beta_perp) for mode 0; distr: path of an ion distribution
    file (mkdist.py format), which switches the ions to mode 1. guess/inc: initial guess for the
    Muller iteration at kstart and its increment per k step, as (re, im)."""
    d = tempfile.mkdtemp(prefix="leopard_")
    os.makedirs(f"{d}/distribution")
    mode_i = 1 if distr else 0
    if distr: shutil.copy(distr, f"{d}/distribution/distribution1.dat")
    bi = ions or dict(beta_par=1.0, beta_perp=1.0)
    be = electrons or dict(beta_par=1.0, beta_perp=1.0)
    txt = f"""&wavenumber
kstart = {k0}
kend = {k1}
nk = {nk}
/
&initial_guess
omega_r = {guess[0]}
omega_i = {guess[1]}
increment_r = {inc[0]}
increment_i = {inc[1]}
/
&setup
Nspecies = 2
theta = {theta}
delta = {DELTA}
/
&accuracy
rf_error = {rf}
eps_error = {eps}
/
&species
mode_in = {mode_i}
q_in = 1.0
mu_in = 1.0
dens_in = 1.0
drift_in = 0.0
beta_para_in = {bi['beta_par']}
beta_perp_in = {bi['beta_perp']}
/
&species
mode_in = 0
q_in = -1.0
mu_in = {MR}
dens_in = 1.0
drift_in = 0.0
beta_para_in = {be['beta_par']}
beta_perp_in = {be['beta_perp']}
/
"""
    open(f"{d}/input.dat", "w").write(txt)
    p = subprocess.run([EXE], cwd=d, capture_output=True, text=True, timeout=timeout)
    try:
        out = np.loadtxt(f"{d}/omega.dat", ndmin=2)
    except Exception:
        out = np.empty((0, 3))
    shutil.rmtree(d)
    return out, p
