"""hybrid_ic1d.py — self-consistent 1-D hybrid model of the ion-cyclotron runs, free of PIC noise.

Why: in the PIC runs the ion kappa index changes through the waves and through a
numerical background, and the stable controls end before the waves saturate
(t Omega_ci = 74 for kappa 5), so the runs cannot say how much the waves do.
Test particles in a prescribed wave (ic_test_particles.py) do not relax the
anisotropy as the PIC run does, because the wave does not react. Here the ions
and the waves evolve together in the box of the runs, with a background small
enough to be measured and neglected.

Model (Omega_ci = v_A = d_i = B0 = n0 = 1, everything depends on z || B0 only):
    ions       kinetic, three velocity components, full Lorentz force;
    electrons  massless isothermal fluid, p_e = (beta_e/2) n, n_e = n_i;
    Ohm        E = -u x B + (curl B) x B / n - grad p_e / n;
    Faraday    dB/dt = -curl E.
It keeps the parallel ion-cyclotron and fast/whistler branches, cyclotron and
Landau resonances and wave-particle trapping. It leaves out oblique modes
(91-96 % of dB_perp^2 of the runs sits in one parallel mode, theory_estimates.md;
the mirror mode of the box grows 2.4-3 times slower, leopard/README.md),
electron kinetics, and with them the numerical electron heating of the runs.

Discretisation: the fields keep the harmonics |m| <= n_modes of the box and the
ions are collected on the same harmonics (hybrid_ic1d_kernel.c). Without a grid
the semi-discrete system conserves
    <v^2>/2 + <|dB|^2>/2 + (beta_e/2) <n ln n>
exactly, so the drift of that sum measures the time step alone. Time stepping
is the predictor-predictor-corrector of Kunz, Stone & Bai (2014), second order.
Ions are loaded with a quiet start (load_ions) and the seeded waves as linear
eigenmodes (add_eigenmodes), not from particle noise or a bare wave with its
free-streaming transient. The k d_i = 0.314 wave then grows at the linear rate
from t = 0 (to 1 % for kappa0 = inf and 5, 5-10 % for 3). The weakly growing
k d_i = 0.628 wave (gamma/omega ~ 0.1) does not: at the PIC amplitude its
resonant ions are already nonlinear (omega_tr/gamma ~ 0.3, seed_linearity), and
the finite set of loaded velocities moves its root by 10-20 %. Its growth to
t ~ 40 is off by tens of per cent and depends on the velocity sample; the k5_m1
check runs without it.

Runs (build_cases): the three PIC runs (beta_i|| = 5, A_i = 2, L = 20 d_i, kappa0 =
inf, 5, 3), started from the ideal initial ions, with the k d_i = 0.314 and 0.628
waves seeded so that they reach the PIC amplitude, split between the two
directions as in the PIC, at t Omega_ci = 35; an isotropic control; and checks of
the kappa 0 = 5 run in ion count, time step, harmonics, electron beta, direction
split and seeding.

Waves are written b = dBx + i dBy = sum_m c_m exp(i m k0 z). A left-hand
(ion-cyclotron) wave travelling along +z is c_{+m} ~ exp(-i omega t) and one
travelling along -z is c_{-m} ~ exp(-i omega t); both rotate with the ions.

Usage (OUT = analysis_results/paper_results/theory/hybrid_ic1d, about 8 min a run):
    python hybrid_ic1d.py --outdir OUT                      # the three runs and the control
    python hybrid_ic1d.py --outdir OUT --cases all          # also the checks
    python hybrid_ic1d.py --outdir OUT --plot-only          # redraw from OUT/runs/*.npz
"""
from __future__ import annotations

import csv
import ctypes
import functools
import glob
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy import special
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
KERNEL_SOURCE = HERE / "hybrid_ic1d_kernel.c"
MAX_MODES = 64                      # MAX_MODES of the kernel


# ── Kernel ───────────────────────────────────────────────────────────────────

def _compilers() -> list[str]:
    """Candidate C compilers: $CC, then versioned gcc (OpenMP on macOS), then the defaults."""
    found = [os.environ.get("CC")]
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        found += sorted(glob.glob(os.path.join(folder, "gcc-[0-9]*")), reverse=True)
    found += [shutil.which(name) for name in ("gcc", "cc", "clang")]
    return list(dict.fromkeys(c for c in found if c))


def build_kernel(folder: Path = HERE / "__pycache__") -> Path:
    """Compile the kernel once per source version; OpenMP when a compiler supports it."""
    source = KERNEL_SOURCE.read_bytes()
    base = ["-O3", "-march=native", "-ffast-math", "-shared", "-fPIC"]
    target = folder / f"hybrid_ic1d_kernel-{hashlib.sha1(source).hexdigest()[:12]}.so"
    if target.exists():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    errors = []
    for extra in (["-fopenmp"], []):
        for cc in _compilers():
            partial = target.with_suffix(f".{os.getpid()}.tmp")
            done = subprocess.run([cc, *base, *extra, str(KERNEL_SOURCE), "-o", str(partial), "-lm"],
                                  capture_output=True, text=True)
            if done.returncode == 0:
                partial.replace(target)
                return target
            errors.append(f"{cc} {' '.join(extra)}: {done.stderr.strip()[:200]}")
    raise RuntimeError("No C compiler could build hybrid_ic1d_kernel.c:\n" + "\n".join(errors))


_D = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")


def load_kernel():
    function = ctypes.CDLL(str(build_kernel())).push_and_collect
    function.restype = None
    function.argtypes = [ctypes.c_long, _D, _D, _D, _D, ctypes.c_int, _D,
                         ctypes.c_double, ctypes.c_double, ctypes.c_int, _D]
    return function


# ── Ions ─────────────────────────────────────────────────────────────────────

def quiet_lattice(n_modes: int) -> tuple[int, int]:
    """(copies, turns): copy j of an ion sits at x + j/copies with gyrophase + 2 pi turns j/copies.

    The smallest lattice on which exp(i d 2 pi x + i l phase) averages to zero for
    every (d, l) != (0, 0) with |d| <= 2 n_modes and |l| <= 2, the products that
    the linear response of the harmonics |m| <= n_modes contains.
    """
    span, copies = 2 * n_modes, 8
    while True:
        for turns in range(1, copies, 2):
            if copies > span and all((d + turns * l) % copies for l in (1, 2)
                                     for d in range(-span, span + 1)):
                return copies, turns
        copies *= 2


def ion_velocities(power: int, kappa: float | None, beta_par: float, anisotropy: float,
                   seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(u, v_par, v_perp) of the 2**power distinct velocities of the quiet start.

    PSC convention: the variance is T/m for every kappa, i.e. beta_par/2 along B0
    and anisotropy beta_par/2 per perpendicular component. The bi-kappa law
    (1 + v_par^2/nu S_par + v_perp^2/nu S_perp)^-(kappa+1), nu = 2 kappa - 1, has a
    Student-t marginal along B0 and, at fixed v_par, an explicit law for v_perp, so
    two uniform numbers sample it exactly. (v_par, v_perp) are the first two
    coordinates of a scrambled Sobol sequence, one point in every equal-probability
    cell, so the resonant ions carry the right perpendicular energy at every v_par;
    u[:, 2:] are left for the gyrophase and the position. v_par has zero mean.
    """
    u = qmc.Sobol(d=4, scramble=True, seed=seed).random_base2(power)
    u = np.clip(u, 1e-15, 1.0 - 1e-15)
    t_par, t_perp = 0.5 * beta_par, 0.5 * beta_par * anisotropy
    if kappa:
        nu = 2.0 * kappa - 1.0
        z = special.stdtrit(nu, u[:, 0])
        v_par = np.sqrt(t_par * (nu - 2.0) / nu) * z
        v_perp = np.sqrt(t_perp * (nu - 2.0) / nu * (nu + z * z) * np.expm1(-np.log(u[:, 1]) / kappa))
    else:
        v_par = np.sqrt(t_par) * special.ndtri(u[:, 0])
        v_perp = np.sqrt(-2.0 * t_perp * np.log(u[:, 1]))
    return u, v_par - v_par.mean(), v_perp


def load_ions(n: int, kappa: float | None, beta_par: float, anisotropy: float,
              n_modes: int = 8, seed: int = 1) -> tuple[np.ndarray, ...]:
    """x = z/L in [0, 1) and (vx, vy, vz) of a uniform bi-kappa or bi-Maxwellian plasma.

    Quiet start, so the waves grow from the seed and not from sampling errors:
    the velocities of ion_velocities, each used several times, with position and
    gyrophase advancing together around the box and the gyration circle
    (quiet_lattice), so the plasma is uniform and gyrotropic to round-off on the
    harmonics |m| <= n_modes and forward and backward waves do not couple. Use the
    n_modes of the model. n/copies is rounded up to a power of two, which the
    Sobol sequence needs to stay balanced.

    What remains: the copies of one velocity move together, as one cold ring beam,
    so the plasma is n/copies beams. Their dispersion relation
    (discrete_dispersion) has the linear-theory root of the k d_i = 0.314 wave to
    1 % at 2^16 beams (5-10 % for kappa0 = 3, whose perpendicular tail is heavy),
    but moves the weakly growing k d_i = 0.628 root by 10-20 %.
    """
    copies, turns = quiet_lattice(n_modes)
    u, v_par, v_perp = ion_velocities(int(np.ceil(np.log2(n / copies))), kappa, beta_par, anisotropy, seed)
    turn = np.arange(copies)[:, None] / copies
    phase = 2.0 * np.pi * (u[:, 2] + turns * turn)
    return ((u[:, 3] + turn).ravel() % 1.0, (v_perp * np.cos(phase)).ravel(),
            (v_perp * np.sin(phase)).ravel(), np.tile(v_par, copies))


# ── Model ────────────────────────────────────────────────────────────────────

class Hybrid1D:
    """Ions and parallel waves of a periodic box of ``length`` d_i along B0."""

    def __init__(self, ions, length: float, beta_e: float = 1.0, n_modes: int = 8,
                 waves: dict[int, complex] | None = None):
        if not 1 <= n_modes <= MAX_MODES:
            raise ValueError(f"n_modes must be between 1 and {MAX_MODES}")
        self.x, self.vx, self.vy, self.vz = (np.ascontiguousarray(a, dtype=np.float64).copy()
                                             for a in ions)
        self.length, self.nm, self.t = float(length), int(n_modes), 0.0
        self.te = 0.5 * beta_e
        self.k = 2.0 * np.pi / length * np.arange(n_modes + 1)
        # Products of up to three fields are formed on 4 (n_modes + 1) points.
        ng = 4 * (n_modes + 1)
        angle = 2.0 * np.pi * np.arange(ng)[:, None] * np.arange(n_modes + 1)[None, :] / ng
        self._cos, self._sin = np.cos(angle), np.sin(angle)
        self._norm = np.r_[1.0, np.full(n_modes, 2.0)] / ng
        self._push = load_kernel()
        self.b = np.zeros((2, 2, n_modes + 1))       # (Bx, By), (cos, sin), m
        for m, c in (waves or {}).items():
            self.add_wave(m, c)
        self.mom = self._collect(None, 0.0, update=False)
        self.e = self.ohm(self.mom, self.b)

    # -- harmonics <-> points --
    def _points(self, coef):
        return coef[..., 0, :] @ self._cos.T + coef[..., 1, :] @ self._sin.T

    def _harmonics(self, values):
        return np.stack([values @ self._cos * self._norm, values @ self._sin * self._norm], axis=-2)

    def _ddz(self, coef):
        return np.stack([self.k * coef[..., 1, :], -self.k * coef[..., 0, :]], axis=-2)

    def add_wave(self, m: int, c: complex) -> None:
        """Add c exp(i m k0 z) to b = dBx + i dBy (m > 0 or m < 0)."""
        s, a = np.sign(m), abs(m)
        self.b[0, :, a] += [np.real(c), -s * np.imag(c)]
        self.b[1, :, a] += [np.imag(c), s * np.real(c)]

    def wave(self, m: int) -> complex:
        """Complex amplitude c_m of b = dBx + i dBy."""
        s, a = np.sign(m), abs(m)
        bx = self.b[0, 0, a] - 1j * s * self.b[0, 1, a]
        by = self.b[1, 0, a] - 1j * s * self.b[1, 1, a]
        return 0.5 * (bx + 1j * by)

    # -- equations --
    def ohm(self, mom, b):
        """Harmonics of E = -u x B + (curl B) x B/n - T_e dn/dz / n."""
        n, jx, jy, jz = self._points(mom)
        bx, by = self._points(b)
        dbx, dby = self._points(self._ddz(b))
        dn = self._points(self._ddz(mom[0]))
        ux, uy, uz, cx, cy = jx / n, jy / n, jz / n, -dby / n, dbx / n
        return self._harmonics(np.stack([
            -(uy - uz * by) + cy,
            -(uz * bx - ux) - cx,
            -(ux * by - uy * bx) + (cx * by - cy * bx) - self.te * dn / n]))

    def _advanced_b(self, e, dt):
        """B after dt of Faraday's law with the electric field e."""
        de = self._ddz(e)
        return self.b + dt * np.stack([de[1], -de[0]])

    def _collect(self, fields, dt, update):
        mom = np.empty((4, 2, self.nm + 1))
        field = np.zeros((5, 2, self.nm + 1)) if fields is None else np.concatenate(fields)
        self._push(self.x.size, self.x, self.vx, self.vy, self.vz, self.nm, field,
                   dt, self.length, int(update), mom)
        return mom

    def step(self, dt: float) -> None:
        """One predictor-predictor-corrector step (Kunz, Stone & Bai 2014, their section 3.2)."""
        b1 = self._advanced_b(self.e, dt)
        eh, bh = 0.5 * (self.e + self.ohm(self.mom, b1)), 0.5 * (self.b + b1)
        mom = self._collect((eh, bh), dt, update=False)
        b2 = self._advanced_b(eh, dt)
        eh, bh = 0.5 * (self.e + self.ohm(mom, b2)), 0.5 * (self.b + b2)
        self.mom = self._collect((eh, bh), dt, update=True)
        self.b = self._advanced_b(eh, dt)
        self.e = self.ohm(self.mom, self.b)
        self.t += dt

    # -- diagnostics --
    def energy(self) -> dict:
        """Energy densities in n0 m_i v_A^2; their sum is conserved by the exact solution."""
        n = self._points(self.mom[0])
        kinetic = 0.5 * sum(float(np.mean(v * v)) for v in (self.vx, self.vy, self.vz))
        field = 0.25 * float(np.sum(self.b[:, :, 1:] ** 2))
        electron = self.te * float(np.mean(n * np.log(n)))
        return {"ions": kinetic, "field": field, "electrons": electron,
                "total": kinetic + field + electron}

    def temperatures(self) -> tuple[float, float]:
        """(T_par, T_perp) per ion mass: variances about the box-mean flow, as in the PIC tables."""
        return float(np.var(self.vz)), 0.5 * float(np.var(self.vx) + np.var(self.vy))

    def fields_at(self, x: np.ndarray, chunk: int = 1 << 19) -> tuple[np.ndarray, np.ndarray]:
        """(dBx, dBy) at the positions x (in turns), in chunks to bound the memory."""
        bx, by = np.empty_like(x), np.empty_like(x)
        m = np.arange(self.nm + 1)
        for start in range(0, x.size, chunk):
            angle = 2.0 * np.pi * x[start:start + chunk, None] * m
            c, s = np.cos(angle), np.sin(angle)
            bx[start:start + chunk] = c @ self.b[0, 0] + s @ self.b[0, 1]
            by[start:start + chunk] = c @ self.b[1, 0] + s @ self.b[1, 1]
        return bx, by

    def local_parallel_velocity(self) -> np.ndarray:
        """v . b of every ion, b = B/|B| at its position (B = B0 z + dB, dBz = 0 in 1-D)."""
        bx, by = self.fields_at(self.x)
        return (self.vx * bx + self.vy * by + self.vz) / np.sqrt(1.0 + bx * bx + by * by)


# ── Kappa as the PIC series measure it ───────────────────────────────────────

VDF_SIGMAS = 5.0                              # physical_diagnostics.VDF_SIGMAS
SHAPE_EDGES = np.linspace(-6.0, 6.0, 97)      # vdf_spatial.SHAPE_EDGES
LOCAL_CUT = 5.0                               # |u| cut of kappa_kurtosis_series.csv used in the figures


def vdf_kappa(vx, vy, vz, sigma0: tuple[float, float]) -> dict:
    """A and 1/kappa of the ions with the histogram and estimators of the PIC ellipse series.

    Same recipe as physical_diagnostics.plot_vdf2d and ellipse_kappa.load_run:
    velocities centred on their mean, v_par along B0, counts of (v_par, |v_perp|)
    in 100 x 50 bins spanning VDF_SIGMAS times the larger of the initial (sigma0)
    and the current spread, 1/kappa from the 3-D Mardia statistic and from the
    parallel marginal.
    """
    import ellipse_kappa as ek
    vpar, wx, wy = vz - vz.mean(), vx - vx.mean(), vy - vy.mean()
    s_par = float(np.sqrt(np.mean(vpar ** 2)))
    s_perp = float(np.sqrt(0.5 * (np.mean(wx ** 2) + np.mean(wy ** 2))))
    half, top = VDF_SIGMAS * max(sigma0[0], s_par), VDF_SIGMAS * max(sigma0[1], s_perp)
    par_edges, perp_edges = np.linspace(-half, half, 101), np.linspace(0.0, top, 51)
    counts = np.histogram2d(vpar, np.hypot(wx, wy), bins=(par_edges, perp_edges))[0]
    mardia = ek.mardia_from_histogram(counts, par_edges, perp_edges, s_par, s_perp)
    par = ek.parallel_index(counts, par_edges, s_par)
    return {"A_vdf": (s_perp / s_par) ** 2, "inv_kappa_par": par["inv"],
            "inv_kappa_par_err": par["err"], "inv_kappa_mardia": mardia["inv_kappa"]}


def local_parallel_index(v_par: np.ndarray, cut: float = LOCAL_CUT) -> float:
    """1/kappa_par along the local field, as vdf_spatial.py and kappa_kurtosis.py measure it."""
    import kappa_kurtosis as kk
    u = (v_par - v_par.mean()) / v_par.std()
    counts = np.histogram(u, bins=SHAPE_EDGES)[0]
    density = counts / (u.size * np.diff(SHAPE_EDGES))
    return float(kk.directional_index(density, SHAPE_EDGES, counts.sum(), u_max=cut)["inv"])


# ── Runs ─────────────────────────────────────────────────────────────────────

T_END = 158.333                    # last snapshot of the PIC runs, t Omega_ci
REPO = HERE.parent
PIC_SERIES = REPO / "analysis_results" / "analisis_cosma" / "tesis_pendientes"
PIC_ELLIPSE = REPO / "analysis_results" / "paper_results" / "theory" / "ellipse"
PIC_RUNS = {   # key: (run folder, case folder, kappa0, label)
    "max": ("psc_mirror_bimaxwellian_moderate_11596993", "mirror_bimaxwellian_moderate", None, "bi-Maxwellian"),
    "k5": ("psc_mirror_bikappa5_moderate_12063822", "mirror_bikappa5_moderate", 5.0, r"$\kappa_0 = 5$"),
    "k3": ("psc_mirror_bikappa3_moderate_11618877", "mirror_bikappa3_moderate", 3.0, r"$\kappa_0 = 3$"),
}
#: Power of the dominant over the counter-propagating left-hand wave at k d_i = 0.314
#: in the PIC runs at t Omega_ci ~ 45 (direction-resolved field spectra, 2026-12-11;
#: the full history to t = 158 was not measured). Which direction dominates is
#: arbitrary; the hybrid puts it along +z.
DIRECTION_RATIO = {"max": 3.0, "k5": 250.0, "k3": 9.0}
#: The PIC amplitude is matched in its exponential phase (fit window) at T_MATCH.
FIT_WINDOW, T_MATCH = (30.0, 45.0), 35.0


@dataclass
class Case:
    """One hybrid run. ``targets`` are the amplitudes |c_m| the linear eigenmodes reach at t_match."""
    name: str
    kappa: float | None
    beta_par: float = 5.0
    anisotropy: float = 2.0
    length: float = 20.0
    beta_e: float = 1.0
    n_ions: int = 2 ** 22
    n_modes: int = 8
    dt: float = 0.02
    t_end: float = T_END
    targets: dict = field(default_factory=dict)
    t_match: float = T_MATCH
    noise: float = 0.0              # random-phase seed of every harmonic, instead of targets
    seed: int = 1


def pic_mode_amplitude(key: str, k_tag: str, series: Path = PIC_SERIES) -> tuple[np.ndarray, np.ndarray]:
    run, case = PIC_RUNS[key][:2]
    path = series / "runs" / run / case / "09_physical_diagnostics" / "mode_amplitude_timeseries.csv"
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["omega_ci_t"]) for r in rows])
    order = np.argsort(t)
    return t[order], np.array([float(r[f"amp_over_B0_kpar{k_tag}_kperp+0.000"]) for r in rows])[order]


def pic_targets(key: str, ratio: float | None = None, with_m2: bool = True,
                series: Path = PIC_SERIES) -> dict[int, float]:
    """|c_m| at T_MATCH from an exponential fit of the PIC amplitude over FIT_WINDOW.

    The PIC amplitude is sqrt(<|dB_perp|^2>) of the +-k pair, i.e. sqrt(|c_m|^2 +
    |c_-m|^2) here. m = 1 is split by the measured direction ratio; the split of
    m = 2 was not measured and is taken even.
    """
    ratio = DIRECTION_RATIO[key] if ratio is None else ratio
    out = {}
    for m, tag in ((1, "0.314"), (2, "0.628"))[:2 if with_m2 else 1]:
        t, a = pic_mode_amplitude(key, tag, series)
        sel = (t >= FIT_WINDOW[0]) & (t <= FIT_WINDOW[1]) & (a > 0)
        slope, icept = np.polyfit(t[sel], np.log(a[sel]), 1)
        amp = float(np.exp(icept + slope * T_MATCH))
        share = 1.0 / (1.0 + ratio) if m == 1 and np.isfinite(ratio) else (0.0 if m == 1 else 0.5)
        out[m], out[-m] = amp * np.sqrt(1.0 - share), amp * np.sqrt(share)
    return {m: a for m, a in out.items() if a > 0}


def eigenfrequency(kappa: float | None, k: float, beta_par: float = 5.0, anisotropy: float = 2.0) -> complex:
    """Complex frequency of the left-hand ion-cyclotron wave at |k| (massless electrons, v_A << c)."""
    from linear_theory import ParallelDispersion
    disp = ParallelDispersion(beta_par, anisotropy, 1.0, 1.0, 1e6, 1e4, kappa)
    return complex(disp.solve(abs(k), "plus", complex(0.45, 0.04 / abs(k))))


def add_eigenmodes(ions, waves: dict[int, complex], omegas: dict[int, complex], length: float):
    """The ions of the uniform plasma displaced into the linear eigenmodes of ``waves``.

    For b = dBx + i dBy = c exp(i (k z - omega t)) with Im omega > 0 the orbit
    perturbations, integrated from t = -infinity where the wave vanishes, are
        d(vx + i vy) = (omega - k v_par) / (k (omega - k v_par - 1)) b,
        d v_par = Im X,   dz = Im(X / (i a)),   X = (vx - i vy) b / (i a),
        a = k v_par - omega + 1,
    with b at the unperturbed position (Omega_ci = 1, E = -i omega b / k). A bare
    wave in the unperturbed plasma is not an eigenmode: only part of it grows and
    the rest streams freely with the ions, a transient that the discrete velocities
    never phase-mix away and that spoils the weakly growing harmonics. Loaded this
    way every wave grows as exp(-i omega t) from t = 0.
    """
    x, vx, vy, vz = ions
    z0, k0 = x * length, 2.0 * np.pi / length
    conj_v = vx - 1j * vy
    dv_perp = np.zeros(x.size, dtype=complex)
    dv_par, dz = np.zeros(x.size), np.zeros(x.size)
    for m, c in waves.items():
        k, omega = k0 * m, omegas[m]
        b = c * np.exp(1j * k * z0)
        dv_perp += (omega - k * vz) / (k * (omega - k * vz - 1.0)) * b
        a = k * vz - omega + 1.0
        x_term = conj_v * b / (1j * a)
        dv_par += x_term.imag
        dz += (x_term / (1j * a)).imag
    return (x + dz / length) % 1.0, vx + dv_perp.real, vy + dv_perp.imag, vz + dv_par


def discrete_dispersion(omega: complex, k: float, v_par: np.ndarray,
                        v_perp2: np.ndarray) -> tuple[complex, complex]:
    """D and dD/domega of parallel left-hand waves in a plasma of the given ion velocities.

        D = <(omega - k v_par)/a + (k^2/2) v_perp^2/a^2> + k^2 + omega,   a = omega - k v_par - 1,

    with massless electrons, from the orbit perturbations of add_eigenmodes;
    averaged over a bi-Maxwellian it is the Z-function relation of linear_theory.
    For the quiet start pass one entry per distinct velocity (ion_velocities): its
    copies move together and respond as one cold ring beam. Upper half plane only,
    a discrete set has no Landau continuation.
    """
    a = omega - k * v_par - 1.0
    s = 0.5 * k * k * v_perp2
    d = np.mean((omega - k * v_par) / a + s / (a * a)) + k * k + omega
    dd = np.mean(-1.0 / (a * a) - 2.0 * s / (a * a * a)) + 1.0
    return complex(d), complex(dd)


def discrete_root(k: float, v_par: np.ndarray, v_perp2: np.ndarray, guess: complex) -> complex | None:
    """The root of discrete_dispersion that Newton's method reaches from the linear-theory root ``guess``.

    None if the iteration leaves |omega - guess| < Im(guess)/2: the beams then have
    no single root standing for the continuum one.
    """
    w = complex(guess)
    for _ in range(50):
        d, dd = discrete_dispersion(w, k, v_par, v_perp2)
        w -= d / dd
        if abs(w - guess) > 0.5 * guess.imag:
            return None
        if abs(d / dd) < 1e-12:
            return w
    return None


@functools.lru_cache(maxsize=8)
def _beams(n_ions: int, n_modes: int, kappa: float | None, beta_par: float, anisotropy: float,
           seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(v_par, v_perp^2) of the distinct velocities of a load_ions call."""
    copies, _ = quiet_lattice(n_modes)
    _, v_par, v_perp = ion_velocities(int(np.ceil(np.log2(n_ions / copies))), kappa, beta_par, anisotropy, seed)
    return v_par, v_perp ** 2


def eigenmode_seeds(case: Case) -> tuple[dict[int, complex], dict[int, complex]]:
    """(omegas, seeds): linear frequency of each target wave and its amplitude at t = 0."""
    k0 = 2.0 * np.pi / case.length
    omegas = {m: eigenfrequency(case.kappa, k0 * m, case.beta_par, case.anisotropy) for m in case.targets}
    return omegas, {m: complex(a * np.exp(-omegas[m].imag * case.t_match)) for m, a in case.targets.items()}


def seed_linearity(case: Case) -> dict:
    """How linear each seeded wave starts, and how well the loaded ions carry its linear root.

    Per target harmonic: the linear-theory frequency; the root of the loaded beams
    (discrete_root, None if they have no single root near it); and omega_tr/gamma at
    the seed, with omega_tr = (|k| v_perp,rms |c|)^(1/2) the trapping frequency of
    cyclotron-resonant ions. The resonant response is linear while omega_tr/gamma
    << 1. For a weakly growing wave, whose gamma is the small difference of a
    resonant drive and damping, ~0.3 already changes the growth by tens of per cent
    (test_hybrid_ic1d.py); in the PIC the particle noise blurs that resonance.
    """
    if case.noise or not case.targets:
        return {}
    omegas, seeds = eigenmode_seeds(case)
    v_par, v_perp2 = _beams(case.n_ions, case.n_modes, case.kappa, case.beta_par, case.anisotropy, case.seed)
    v_perp_rms = np.sqrt(case.beta_par * case.anisotropy)
    out = {}
    for m in sorted(seeds):
        k, omega = 2.0 * np.pi / case.length * m, omegas[m]
        root = discrete_root(k, v_par, v_perp2, omega)
        out[str(m)] = {"omega_theory": [omega.real, omega.imag],
                       "omega_loaded": None if root is None else [root.real, root.imag],
                       "trapping_over_growth": float(np.sqrt(abs(k) * v_perp_rms * abs(seeds[m])) / omega.imag)}
    return out


def initial_state(case: Case):
    """Ions and seed waves at t = 0: each target wave as a growing eigenmode, or noise."""
    ions = load_ions(case.n_ions, case.kappa, case.beta_par, case.anisotropy, case.n_modes, case.seed)
    if case.noise:
        rng = np.random.default_rng(case.seed)
        return ions, {m: case.noise * np.exp(2j * np.pi * rng.random())
                      for m in range(-case.n_modes, case.n_modes + 1) if m}
    omegas, seeds = eigenmode_seeds(case)
    return add_eigenmodes(ions, seeds, omegas, case.length), seeds


def run(case: Case, every: float = 0.25, kappa_every: float = T_END / 30, log=print) -> dict:
    """Integrate one case; record the waves and moments every ``every`` and kappa every ``kappa_every``."""
    ions, seeds = initial_state(case)
    sim = Hybrid1D(ions, case.length, case.beta_e, case.n_modes, seeds)
    del ions
    sigma0 = (np.sqrt(0.5 * case.beta_par), np.sqrt(0.5 * case.beta_par * case.anisotropy))
    modes = np.arange(-case.n_modes, case.n_modes + 1)
    rec = {k: [] for k in ("t", "waves", "energy", "t_par", "t_perp")}
    kap = {k: [] for k in ("t", "A_vdf", "inv_kappa_par", "inv_kappa_par_err", "inv_kappa_mardia",
                           "inv_kappa_par_local")}
    next_rec = next_kap = 0.0
    clock = time.time()
    while True:
        if sim.t >= next_rec - 0.5 * case.dt:
            e = sim.energy()
            rec["t"].append(sim.t)
            rec["waves"].append([sim.wave(m) if m else 0.0 for m in modes])
            rec["energy"].append([e["ions"], e["field"], e["electrons"], e["total"]])
            tpar, tperp = sim.temperatures()
            rec["t_par"].append(tpar)
            rec["t_perp"].append(tperp)
            next_rec += every
        if sim.t >= next_kap - 0.5 * case.dt:
            row = vdf_kappa(sim.vx, sim.vy, sim.vz, sigma0)
            row["inv_kappa_par_local"] = local_parallel_index(sim.local_parallel_velocity())
            kap["t"].append(sim.t)
            for k, v in row.items():
                kap[k].append(v)
            log(f"{case.name}: t {sim.t:6.1f}  |c1| {abs(sim.wave(1)):.4f} |c-1| {abs(sim.wave(-1)):.4f}  "
                f"A {row['A_vdf']:.3f}  1/kappa_par {row['inv_kappa_par']:+.4f}  "
                f"dE/E {(e['total'] - rec['energy'][0][3]) / rec['energy'][0][3]:+.1e}  "
                f"{time.time() - clock:5.0f} s")
            next_kap += kappa_every
        if sim.t >= case.t_end - 0.5 * case.dt:
            break
        sim.step(case.dt)
    out = {k: np.asarray(v) for k, v in rec.items()}
    out.update({f"kappa_{k}": np.asarray(v) for k, v in kap.items()})
    out["modes"] = modes
    out["seeds"] = json.dumps({str(m): [c.real, c.imag] for m, c in seeds.items()})
    out["case"] = json.dumps(asdict(case))
    return out


def save_run(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, **result)
    partial.replace(path)


def load_run(path: Path) -> dict:
    with np.load(path) as d:
        out = {k: d[k] for k in d.files}
    out["case"] = json.loads(str(out["case"]))
    out["seeds"] = json.loads(str(out["seeds"]))
    return out


def build_cases(n_ions: int = 2 ** 22, series: Path = PIC_SERIES) -> dict[str, Case]:
    """The three PIC runs, a stable control and the checks of the kappa 5 run."""
    cases = {key: Case(key, PIC_RUNS[key][2], n_ions=n_ions, targets=pic_targets(key, series=series))
             for key in PIC_RUNS}
    # Isotropic control of the PIC runs (beta = 25/3, same thermal energy), seeded
    # with the PIC noise level of one harmonic (2e-4 B0 per +-k pair).
    cases["k5_iso"] = Case("k5_iso", 5.0, beta_par=25.0 / 3.0, anisotropy=1.0,
                           n_ions=n_ions // 2, noise=2e-4 / np.sqrt(2.0))
    k5 = cases["k5"]
    variants = {
        "k5_n21": dict(n_ions=n_ions // 2),
        "k5_dt01": dict(dt=0.01),
        "k5_nm16": dict(n_modes=16, n_ions=2 * n_ions),
        "k5_be8": dict(beta_e=8.0),
        "k5_even": dict(targets=pic_targets("k5", ratio=1.0, series=series)),
        "k5_forward": dict(targets=pic_targets("k5", ratio=np.inf, series=series)),
        "k5_m1": dict(targets=pic_targets("k5", with_m2=False, series=series)),
    }
    for name, change in variants.items():
        cases[name] = replace(k5, name=name, **change)
    return cases


# ── Figures ──────────────────────────────────────────────────────────────────

CASE_COLOR = {"max": "#0072B2", "k5": "#D55E00", "k3": "#009E73"}
CONTROL_END = {"max": "max_c", "k5": "k5_c"}      # ellipse series of the isotropic controls


def _pic_table(key: str, name: str, series: Path) -> dict:
    run, case = PIC_RUNS[key][:2]
    path = series / "runs" / run / case / "09_physical_diagnostics" / name
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["omega_ci_t"]) for r in rows])
    order = np.argsort(t)
    return {k: np.array([float(r[k]) for r in rows])[order] for k in rows[0] if k}


def _ellipse(name: str, folder: Path) -> dict | None:
    path = folder / f"{name}_vdf_kappa.csv"
    if not path.exists():
        return None
    import ellipse_kappa as ek
    return ek.read_csv(path)


def _pic_local_index(key: str, series: Path, cut: float = LOCAL_CUT) -> tuple[np.ndarray, np.ndarray] | None:
    """1/kappa_par of the PIC run in the local field frame (kappa_dynamics/kappa_kurtosis_series.csv)."""
    path = series / "kappa_dynamics" / "kappa_kurtosis_series.csv"
    if not path.exists():
        return None
    with open(path) as fh:
        rows = [r for r in csv.DictReader(fh) if r["run"] == PIC_RUNS[key][1] and r["direction"] == "par"
                and r["control"] == "False" and float(r["u_max"]) == cut]
    if not rows:
        return None
    t = np.array([float(r["omega_ci_t"]) for r in rows])
    order = np.argsort(t)
    return t[order], np.array([float(r["inv_kappa"]) for r in rows])[order]


def plot_comparison(results: dict, outdir: Path, series: Path = PIC_SERIES,
                    ellipse: Path = PIC_ELLIPSE) -> Path:
    """Wave amplitude, anisotropy and 1/kappa_par of the PIC runs and of the hybrid, per kappa0.

    1/kappa_par twice: in the global frame (ellipse recipe), where the isotropic PIC
    controls exist, and in the local field frame, the index the article quotes
    (PIC runs only)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import plot_style as ps

    ps.apply()
    keys = [k for k in PIC_RUNS if k in results]
    fig, axes = plt.subplots(4, len(keys), figsize=(4.1 * len(keys), 11.6), sharex=True,
                             squeeze=False, constrained_layout=True)
    for j, key in enumerate(keys):
        col, hyb = CASE_COLOR[key], results[key]
        ax_a, ax_A, ax_k, ax_l = axes[:, j]
        # (a) wave at k d_i = 0.314
        t, a = pic_mode_amplitude(key, "0.314", series)
        shown = ps.measured_fluctuation(t)
        ax_a.semilogy(t[shown], a[shown], color=col, lw=1.8)
        m = list(hyb["modes"])
        fwd, bwd = np.abs(hyb["waves"][:, m.index(1)]), np.abs(hyb["waves"][:, m.index(-1)])
        th = hyb["t"]
        shown = ps.measured_fluctuation(th)
        ax_a.semilogy(th[shown], np.hypot(fwd, bwd)[shown], color="k", lw=1.4)
        ax_a.semilogy(th[shown], fwd[shown], color="0.55", lw=0.9)
        ax_a.semilogy(th[shown], bwd[shown], color="0.55", lw=0.9, ls="--")
        ax_a.set_ylim(1e-4, 0.6)
        # (b) anisotropy
        pic = _pic_table(key, "anisotropy_table.csv", series)
        ax_A.plot(pic["omega_ci_t"], pic["A_i"], color=col, lw=1.8)
        ax_A.plot(th, hyb["t_perp"] / hyb["t_par"], color="k", lw=1.4)
        # (c) change of 1/kappa_par
        run = _ellipse(key, ellipse)
        if run is not None:
            ax_k.plot(run["omega_ci_t"], run["inv_kappa_par"] - run["inv_kappa_par"][0], color=col, lw=1.8)
        ctrl = _ellipse(CONTROL_END.get(key, ""), ellipse) if key in CONTROL_END else None
        if ctrl is not None:
            ax_k.plot(ctrl["omega_ci_t"], ctrl["inv_kappa_par"] - ctrl["inv_kappa_par"][0],
                      color=col, lw=1.4, ls="--")
            tc = ctrl["omega_ci_t"]
            ax_k.plot(tc, np.interp(tc, run["omega_ci_t"], run["inv_kappa_par"] - run["inv_kappa_par"][0])
                      - (ctrl["inv_kappa_par"] - ctrl["inv_kappa_par"][0]), color=col, lw=1.4, ls=":")
        tk, ik = hyb["kappa_t"], hyb["kappa_inv_kappa_par"]
        ax_k.plot(tk, ik - ik[0], color="k", lw=1.4, marker="o", ms=2.5)
        local = _pic_local_index(key, series)
        if local is not None:
            ax_l.plot(local[0], local[1] - local[1][0], color=col, lw=1.8)
        il = hyb["kappa_inv_kappa_par_local"]
        ax_l.plot(tk, il - il[0], color="k", lw=1.4, marker="o", ms=2.5)
        for ax in (ax_k, ax_l):
            ax.axhline(0.0, color="0.75", lw=0.6, zorder=0)
        ax_l.set_xlabel(r"$t\,\Omega_{ci}$")
        ps.style_axes(ax_a, f"({'abc'[j]}) {PIC_RUNS[key][3]}")
    axes[0, 0].set_ylabel(r"$\delta B_\perp(k d_i = 0.314)/B_0$")
    axes[1, 0].set_ylabel(r"$A_i = T_{\perp i}/T_{\parallel i}$")
    axes[2, 0].set_ylabel("$\\Delta(1/\\kappa_\\parallel)$ since $t = 0$\nglobal frame")
    axes[3, 0].set_ylabel("$\\Delta(1/\\kappa_\\parallel)$ since $t = 0$\nlocal field frame")
    for ax in axes[1:].ravel():
        ps.style_axes(ax)
    for row in axes:            # one y range per row, wide enough for every column
        lo = min(min(np.nanmin(l.get_ydata()) for l in ax.get_lines()) for ax in row)
        hi = max(max(np.nanmax(l.get_ydata()) for l in ax.get_lines()) for ax in row)
        if row[0].get_yscale() == "linear":
            pad = 0.05 * (hi - lo)
            for ax in row:
                ax.set_ylim(lo - pad, hi + pad)
        for ax in row[1:]:
            ax.sharey(row[0])
    handles = [Line2D([], [], color="0.4", lw=1.8, label="PIC run (colour of the case)"),
               Line2D([], [], color="0.4", lw=1.4, ls="--", label="PIC isotropic control"),
               Line2D([], [], color="0.4", lw=1.4, ls=":", label="PIC run minus control"),
               Line2D([], [], color="k", lw=1.4, label="hybrid, waves only"),
               Line2D([], [], color="0.55", lw=0.9, label="hybrid forward wave"),
               Line2D([], [], color="0.55", lw=0.9, ls="--", label="hybrid backward wave")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
    path = outdir / "hybrid_ic1d_vs_pic.png"
    ps.save(fig, path)
    return path


def plot_checks(results: dict, outdir: Path) -> Path | None:
    """Change of 1/kappa_par and anisotropy of the kappa 5 run under every numerical and physical change."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import plot_style as ps

    labels = {"k5": "reference", "k5_n21": r"half the ions", "k5_dt01": r"half the time step",
              "k5_nm16": r"16 harmonics", "k5_be8": r"$\beta_e = 8$", "k5_even": "even direction split",
              "k5_forward": "forward wave only", "k5_m1": r"no $k d_i = 0.628$ seed",
              "k5_iso": r"isotropic control ($A = 1$)"}
    names = [n for n in labels if n in results]
    if len(names) < 2:
        return None
    ps.apply()
    colors = ["#000000", "#E69F00", "#56B4E9", "#CC79A7", "#0072B2", "#D55E00", "#009E73", "#999999", "#F0E442"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)
    handles = []
    for name, color in zip(names, colors):
        r = results[name]
        tk, ik = r["kappa_t"], r["kappa_inv_kappa_par"]
        ls = "-" if name in ("k5", "k5_n21", "k5_dt01", "k5_nm16") else "--"
        ax1.plot(tk, ik - ik[0], color=color, lw=1.4, ls=ls)
        ax2.plot(r["t"], r["t_perp"] / r["t_par"], color=color, lw=1.4, ls=ls)
        handles.append(Line2D([], [], color=color, lw=1.4, ls=ls, label=labels[name]))
    ax1.axhline(0.0, color="0.75", lw=0.6, zorder=0)
    for ax in (ax1, ax2):
        ax.set_xlabel(r"$t\,\Omega_{ci}$")
    ax1.set_ylabel(r"$\Delta(1/\kappa_\parallel)$ since $t = 0$")
    ax2.set_ylabel(r"$A_i = T_{\perp i}/T_{\parallel i}$")
    ps.style_axes(ax1, r"(a) parallel kappa index, $\kappa_0 = 5$, hybrid")
    ps.style_axes(ax2, "(b) ion anisotropy")
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
    path = outdir / "hybrid_ic1d_checks.png"
    ps.save(fig, path)
    return path


def summary(results: dict, ellipse: Path = PIC_ELLIPSE) -> dict:
    """1/kappa_par changes at the ends of the PIC controls and at the end, against the PIC,
    with the linearity of each seeded wave (seed_linearity)."""
    out = {}
    for name, r in results.items():
        case = dict(r["case"], targets={int(m): a for m, a in r["case"]["targets"].items()})
        tk, ik = r["kappa_t"], r["kappa_inv_kappa_par"]
        e = r["energy"][:, 3]
        row = {"inv_kappa_par_0": float(ik[0]), "A_end": float(r["t_perp"][-1] / r["t_par"][-1]),
               "max_amplitude_k1": float(np.max(np.hypot(*np.abs(r["waves"][:, [list(r["modes"]).index(1),
                                                                                 list(r["modes"]).index(-1)]]).T))),
               "max_energy_error": float(np.max(np.abs(e - e[0])) / abs(e[0])),
               "seeds": r["seeds"], "seed_linearity": seed_linearity(Case(**case))}
        for t in (73.9, 116.1, T_END):
            row[f"delta_inv_kappa_par_t{t:.0f}"] = float(np.interp(t, tk, ik) - ik[0])
        key = name.split("_")[0]
        if name in PIC_RUNS:
            run, ctrl = _ellipse(key, ellipse), _ellipse(CONTROL_END.get(key, ""), ellipse)
            for t in (73.9, 116.1, T_END):
                if run is not None:
                    d_run = float(np.interp(t, run["omega_ci_t"], run["inv_kappa_par"]) - run["inv_kappa_par"][0])
                    row[f"pic_run_delta_t{t:.0f}"] = d_run
                    if ctrl is not None and t <= ctrl["omega_ci_t"][-1] + 0.5:
                        d_ctrl = float(np.interp(t, ctrl["omega_ci_t"], ctrl["inv_kappa_par"])
                                       - ctrl["inv_kappa_par"][0])
                        row[f"pic_control_delta_t{t:.0f}"] = d_ctrl
                        row[f"pic_run_minus_control_t{t:.0f}"] = d_run - d_ctrl
        out[name] = row
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--cases", nargs="+", default=["max", "k5", "k3", "k5_iso"],
                    help="names from build_cases(); 'all' for every case")
    ap.add_argument("--n-ions", type=int, default=2 ** 22)
    ap.add_argument("--t-end", type=float, default=T_END)
    ap.add_argument("--series", type=Path, default=PIC_SERIES)
    ap.add_argument("--ellipse", type=Path, default=PIC_ELLIPSE)
    ap.add_argument("--plot-only", action="store_true", help="redraw from the saved runs")
    a = ap.parse_args()
    runs = a.outdir / "runs"
    if not a.plot_only:
        cases = build_cases(a.n_ions, a.series)
        for name in (list(cases) if a.cases == ["all"] else a.cases):
            case = replace(cases[name], t_end=min(cases[name].t_end, a.t_end))
            save_run(runs / f"{name}.npz", run(case, log=lambda s: print(s, flush=True)))
    results = {p.stem: load_run(p) for p in sorted(runs.glob("*.npz")) if not p.stem.endswith(".partial")}
    (a.outdir / "hybrid_ic1d.json").write_text(json.dumps(summary(results, a.ellipse), indent=1))
    if any(k in results for k in PIC_RUNS):
        print(plot_comparison(results, a.outdir, a.series, a.ellipse))
    checks = plot_checks(results, a.outdir)
    if checks:
        print(checks)


if __name__ == "__main__":
    main()
