"""Known-answer tests of the 1-D hybrid model (hybrid_ic1d.py and its C kernel).

The model is only quoted against the PIC runs if it passes these: the kernel
against direct numpy sums, the quiet start against its symmetry, the seeded
waves against the linear dispersion relation, Ohm's law against the field of
an eigenmode, the time stepping against its order of accuracy, the loaded
velocities against the continuum root, and the limit of the weak k d_i = 0.628
wave, nonlinear already at the seed of the production runs.
"""
import numpy as np
import pytest

import hybrid_ic1d as h

L = 20.0


def reference_push(x, vx, vy, vz, nm, field, dt, length):
    """Half drift, Boris kick, half drift and moments, written out in numpy."""
    hd, hk = 0.5 * dt / length, 0.5 * dt
    m = np.arange(nm + 1)
    f = field.reshape(5, 2, nm + 1)

    def at(p):
        ang = 2.0 * np.pi * np.outer(p, m)
        return np.cos(ang), np.sin(ang)

    p = x + hd * vz
    c, s = at(p)
    ex, ey, ez, bx, by = (c @ f[k, 0] + s @ f[k, 1] for k in range(5))
    v = np.stack([vx, vy, vz], axis=1) + hk * np.stack([ex, ey, ez], axis=1)
    t = hk * np.stack([bx, by, np.ones_like(bx)], axis=1)
    sfac = 2.0 * t / (1.0 + np.sum(t * t, axis=1))[:, None]
    v = v + np.cross(v + np.cross(v, t), sfac) + hk * np.stack([ex, ey, ez], axis=1)
    p = p + hd * v[:, 2]
    c, s = at(p)
    weight = np.r_[1.0, np.full(nm, 2.0)]
    mom = np.array([[(g[:, None] * c).mean(0) * weight, (g[:, None] * s).mean(0) * weight]
                    for g in (np.ones_like(p), v[:, 0], v[:, 1], v[:, 2])])
    mom[:, 1, 0] = 0.0
    return p - np.floor(p), v, mom


def test_kernel_matches_numpy_push_and_moments():
    rng = np.random.default_rng(3)
    n, nm, dt = 5000, 5, 0.07
    x, vx, vy, vz = rng.random(n), *rng.normal(0.0, 1.5, (3, n))
    field = 0.1 * rng.normal(size=5 * 2 * (nm + 1))
    xr, vr, mom_ref = reference_push(x, vx, vy, vz, nm, field, dt, L)
    push = h.load_kernel()
    xs, vxs, vys, vzs = (a.copy() for a in (x, vx, vy, vz))
    mom = np.empty((4, 2, nm + 1))
    push(n, xs, vxs, vys, vzs, nm, np.ascontiguousarray(field), dt, L, 1, mom)
    assert np.allclose(xs, xr, atol=1e-12)
    assert np.allclose(np.stack([vxs, vys, vzs], 1), vr, atol=1e-12)
    assert np.allclose(mom, mom_ref, atol=1e-12)
    # update = 0 returns the same moments and leaves the ions alone
    before = [a.copy() for a in (x, vx, vy, vz)]
    push(n, x, vx, vy, vz, nm, np.ascontiguousarray(field), dt, L, 0, mom)
    assert np.allclose(mom, mom_ref, atol=1e-12)
    assert all(np.array_equal(a, b) for a, b in zip((x, vx, vy, vz), before))


@pytest.mark.parametrize("n_modes", [1, 2, 4, 8, 12])
def test_quiet_lattice_cancels_the_linear_products(n_modes):
    copies, turns = h.quiet_lattice(n_modes)
    j = np.arange(copies)
    for d in range(-2 * n_modes, 2 * n_modes + 1):
        for l in range(-2, 3):
            if d or l:
                total = np.exp(2j * np.pi * (d + turns * l) * j / copies).sum()
                assert abs(total) < 1e-9, (d, l)


@pytest.mark.parametrize("kappa", [None, 5.0, 3.0])
def test_quiet_start_is_uniform_gyrotropic_and_has_the_run_temperatures(kappa):
    ions = h.load_ions(2 ** 18, kappa, 5.0, 2.0, n_modes=4)
    x, vx, vy, vz = ions
    assert x.min() >= 0.0 and x.max() < 1.0
    assert np.allclose([np.var(vx), np.var(vy), np.var(vz)], [5.0, 5.0, 2.5], rtol=0.02)
    sim = h.Hybrid1D(ions, L, 1.0, 4)
    assert np.abs(sim.mom[0][:, 1:]).max() < 1e-12      # density harmonics
    assert np.abs(sim.mom[1:]).max() < 1e-12             # mean flow and current harmonics
    a = h.vdf_kappa(vx, vy, vz, (np.sqrt(2.5), np.sqrt(5.0)))
    assert a["A_vdf"] == pytest.approx(2.0, rel=0.02)
    # the truncated estimator reads 0.32 for kappa0 = 3, as it does on the PIC run at t = 0
    assert a["inv_kappa_par"] == pytest.approx(0.0 if kappa is None else 1.0 / kappa, abs=0.02)
    # with no wave the local frame is B0: the same index from the other recipe
    assert h.local_parallel_index(vz) == pytest.approx(a["inv_kappa_par"], abs=0.015)


@pytest.mark.parametrize("m,c", [(1, 0.3 + 0.1j), (-1, 0.2j), (3, -0.05 + 0.02j), (-2, 0.07)])
def test_waves_are_read_back_by_direction(m, c):
    sim = h.Hybrid1D(h.load_ions(2 ** 12, None, 5.0, 2.0, n_modes=4), L, 1.0, 4, {m: c})
    assert sim.wave(m) == pytest.approx(c, abs=1e-14)
    assert abs(sim.wave(-m)) < 1e-14
    z = np.linspace(0.0, 1.0, 7, endpoint=False)
    bx, by = sim.fields_at(z)
    assert np.allclose(bx + 1j * by, c * np.exp(2j * np.pi * m * z), atol=1e-14)


def _e_wave(sim, m):
    s, a = np.sign(m), abs(m)
    ex = sim.e[0, 0, a] - 1j * s * sim.e[0, 1, a]
    ey = sim.e[1, 0, a] - 1j * s * sim.e[1, 1, a]
    return 0.5 * (ex + 1j * ey)


@pytest.mark.parametrize("kappa,m,rel", [(None, 1, 0.03), (5.0, -1, 0.03), (3.0, 1, 0.08)])
def test_ohms_law_gives_the_field_of_a_loaded_eigenmode(kappa, m, rel):
    """E = -i omega b / k for the eigenmode: checks the kernel, Ohm's law and add_eigenmodes together.

    Only the fastest harmonic: the root of the weakly growing m = 2 (gamma/omega ~
    0.1) moves by 10-20 % on the finite set of loaded velocities
    (test_discrete_dispersion_has_the_root_of_linear_theory needs 2^20 of them).
    The heavy perpendicular tail of kappa0 = 3 does the same to m = 1 at 2^19 ions
    (7 %; 3 % at 2^21).
    """
    k = 2.0 * np.pi / L * m
    omega = h.eigenfrequency(kappa, k)
    c = 1e-5
    ions = h.add_eigenmodes(h.load_ions(2 ** 19, kappa, 5.0, 2.0, n_modes=4), {m: c}, {m: omega}, L)
    sim = h.Hybrid1D(ions, L, 1.0, 4, {m: c})
    assert _e_wave(sim, m) == pytest.approx(-1j * omega / k * c, rel=rel)


def test_loaded_eigenmode_grows_at_the_linear_rate():
    kappa, m = None, 1
    omega = h.eigenfrequency(kappa, 2.0 * np.pi / L * m)
    assert omega.real == pytest.approx(0.430, abs=0.002) and omega.imag == pytest.approx(0.1238, abs=0.001)
    ions = h.add_eigenmodes(h.load_ions(2 ** 18, kappa, 5.0, 2.0, n_modes=2), {m: 1e-5}, {m: omega}, L)
    sim = h.Hybrid1D(ions, L, 1.0, 2, {m: 1e-5})
    t, c = [], []
    while sim.t < 20.0:
        sim.step(0.02)
        t.append(sim.t)
        c.append(sim.wave(m))
    t, c = np.array(t), np.array(c)
    gamma = np.polyfit(t, np.log(np.abs(c)), 1)[0]
    assert gamma == pytest.approx(omega.imag, rel=0.02)
    assert np.abs(c * np.exp(1j * omega * t) / 1e-5 - 1.0).max() < 0.05


@pytest.mark.parametrize("power,m", [(16, 1), (20, 2)])
def test_discrete_dispersion_has_the_root_of_linear_theory(power, m):
    """Enough loaded velocities carry the continuum root: checks D, its v_perp^2 term and dD/domega.

    2^16 velocities (the production runs) hold the m = 1 root to 0.3 % of gamma;
    the weakly growing m = 2 needs 2^20 for 1.2 %.
    """
    _, v_par, v_perp = h.ion_velocities(power, None, 5.0, 2.0)
    k = 2.0 * np.pi / L * m
    omega = h.eigenfrequency(None, k)
    root = h.discrete_root(k, v_par, v_perp ** 2, omega)
    assert root is not None and abs(root - omega) < 0.02 * omega.imag


def test_weak_harmonic_is_nonlinear_at_the_seed_of_the_runs():
    """m = 2 (gamma/omega ~ 0.1): one eigenmode grows alike at 1e-8 and 1e-6 B0 but not at 1e-4.

    1e-4 is the seed of the production runs, where omega_tr/gamma ~ 0.35
    (seed_linearity) and the growth to t = 20 changes by 17 % here, 40 % at the
    production ion count: the resonant ions already respond nonlinearly, and gamma
    is a small difference of resonant drive and damping. Hence the k5_m1 check.
    """
    omega = h.eigenfrequency(None, 2.0 * np.pi / L * 2)
    base = h.load_ions(2 ** 17, None, 5.0, 2.0, n_modes=2)
    growth = {}
    for amp in (1e-8, 1e-6, 1e-4):
        sim = h.Hybrid1D(h.add_eigenmodes(base, {2: amp}, {2: omega}, L), L, 1.0, 2, {2: amp})
        while sim.t < 20.0:
            sim.step(0.02)
        growth[amp] = abs(sim.wave(2)) / amp
    assert growth[1e-6] == pytest.approx(growth[1e-8], rel=1e-3)
    assert abs(growth[1e-4] / growth[1e-6] - 1.0) > 0.1


def test_seed_linearity_tells_the_two_box_waves_apart():
    """At the seeds of the kappa 5 run m = 1 is linear and carried by the loaded ions; m = 2 is not linear."""
    case = h.Case("k5", 5.0, n_ions=2 ** 20, n_modes=2,
                  targets={1: 6.66e-3, -1: 4.2e-4, 2: 6.9e-4, -2: 6.9e-4})
    report = h.seed_linearity(case)
    assert report["1"]["trapping_over_growth"] < 0.1 < 0.25 < report["2"]["trapping_over_growth"]
    for m in ("1", "-1"):
        loaded, theory = complex(*report[m]["omega_loaded"]), complex(*report[m]["omega_theory"])
        assert abs(loaded - theory) < 0.03 * theory.imag


def test_time_stepping_is_second_order_in_a_saturating_wave():
    omega = h.eigenfrequency(None, 2.0 * np.pi / L)
    errors = []
    for dt in (0.08, 0.04):
        ions = h.add_eigenmodes(h.load_ions(2 ** 15, None, 5.0, 2.0, n_modes=4), {1: 0.005}, {1: omega}, L)
        sim = h.Hybrid1D(ions, L, 1.0, 4, {1: 0.005})
        e0 = sim.energy()["total"]
        while sim.t < 25.0 - 0.5 * dt:
            sim.step(dt)
        assert abs(sim.wave(1)) > 0.04                # grown tenfold, into the nonlinear stage
        errors.append(abs(sim.energy()["total"] - e0) / e0)
    assert 2.5 < errors[0] / errors[1] < 6.0
    assert errors[1] < 1e-4


def test_isotropic_plasma_keeps_its_shape():
    """No unstable wave and no numerical background: kappa and A stay put."""
    case = h.Case("iso", 5.0, beta_par=25.0 / 3.0, anisotropy=1.0, n_ions=2 ** 16, n_modes=4,
                  t_end=20.0, noise=1e-3)
    out = h.run(case, kappa_every=10.0, log=lambda s: None)
    assert np.ptp(out["kappa_inv_kappa_par"]) < 0.01
    assert np.ptp(out["t_perp"] / out["t_par"]) < 0.01
    assert np.abs(out["energy"][:, 3] / out["energy"][0, 3] - 1.0).max() < 1e-6


@pytest.mark.skipif(not (h.PIC_SERIES / "runs").is_dir(), reason="PIC series not on this machine")
@pytest.mark.parametrize("key", list(h.PIC_RUNS))
def test_seeds_reproduce_the_pic_amplitude_and_direction_split(key):
    targets = h.pic_targets(key)
    t, a = h.pic_mode_amplitude(key, "0.314")
    assert np.hypot(targets[1], targets[-1]) == pytest.approx(np.interp(h.T_MATCH, t, a), rel=0.15)
    assert targets[1] ** 2 / targets[-1] ** 2 == pytest.approx(h.DIRECTION_RATIO[key], rel=1e-9)
    assert targets[2] == pytest.approx(targets[-2])
