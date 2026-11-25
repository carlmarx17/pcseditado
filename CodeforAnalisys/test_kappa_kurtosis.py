"""kappa_kurtosis.py: the Moya et al. closure and the directional indices on known distributions."""

import numpy as np
import pytest

import kappa_eff as ke
import kappa_kurtosis as kk

EDGES = np.linspace(-6.0, 6.0, 97)


def _shape_from(v_par, v_p1, v_p2, n_snap=3):
    """A vdf_shape_series-like dict built from particles (same snapshot repeated)."""
    def hist(v):
        u = (v - v.mean()) / v.std()
        counts, _ = np.histogram(u, bins=EDGES)
        return counts / (v.size * np.diff(EDGES)), counts
    pd, pc = hist(v_par)
    qd, qc = hist(np.concatenate([v_p1, v_p2]))
    rep = lambda a: np.repeat(a[None, :], n_snap, axis=0)
    return {"edges": EDGES, "t": np.arange(n_snap, dtype=float),
            "par_density": rep(pd), "par_counts": rep(pc),
            "perp_density": rep(qd), "perp_counts": rep(qc)}


def test_moya_ratio_is_G_over_F_squared_and_inverts():
    for kappa in (2.6, 3.0, 5.0, 8.0, 40.0):
        R = kk.moya_ratio(kappa)
        assert R == pytest.approx(kk.moya_G(kappa) / kk.moya_F(kappa) ** 2, rel=1e-12)
        assert 1.0 / kk.inverse_kappa_from_moya_ratio(R) == pytest.approx(kappa, rel=1e-10)
    assert kk.inverse_kappa_from_moya_ratio(1.0) == 0.0
    assert kk.inverse_kappa_from_moya_ratio(0.95) < 0.0      # flatter than Maxwellian


def test_moya_ratio_equals_the_whitened_kurtosis_over_five_thirds():
    for kappa in (3.0, 5.0, 10.0):
        assert ke.untruncated_K(kappa) == pytest.approx(5.0 / 3.0 * kk.moya_ratio(kappa), rel=1e-12)


@pytest.mark.parametrize("aniso", [0.5, 1.0, 2.0])
def test_moya_estimator_is_blind_to_anisotropy(aniso):
    rng = np.random.default_rng(3)
    v = ke.sample_bikappa(800_000, 8.0, 1.0, np.sqrt(aniso), rng=rng)
    res = kk.moya_kappa_from_velocities(*v)
    assert res["error_defined"]
    assert res["inv_kappa"] == pytest.approx(1 / 8.0, abs=4 * res["inv_kappa_err"] + 0.004)
    m = kk.moya_kappa_from_velocities(*ke.sample_bimaxwellian(800_000, 1.0, np.sqrt(aniso), rng=rng))
    assert abs(m["inv_kappa"]) < 4 * m["inv_kappa_err"] + 0.002


def test_moya_error_matches_the_scatter_over_realisations():
    rng = np.random.default_rng(11)
    draws = [kk.moya_kappa_from_velocities(*ke.sample_bikappa(60_000, 12.0, 1.0, 1.3, rng=rng))
             for _ in range(40)]
    scatter = np.std([d["inv_kappa"] for d in draws])
    quoted = np.median([d["inv_kappa_err"] for d in draws])
    assert quoted == pytest.approx(scatter, rel=0.35)


@pytest.mark.parametrize("u_max", kk.TRUNCATIONS)
def test_binned_inversion_round_trip(u_max):
    for kappa in (2.5, 3.0, 5.0, 12.0, 60.0):
        K = kk.binned_K(kappa, EDGES, u_max)
        assert 1.0 / kk.signed_inverse_kappa_binned(K, EDGES, u_max) == pytest.approx(kappa, rel=1e-5)
    assert kk.signed_inverse_kappa_binned(kk.binned_K_maxwellian(EDGES, u_max), EDGES, u_max) == \
        pytest.approx(0.0, abs=1e-6)


def test_closed_form_on_truncated_data_is_biased_and_the_binned_theory_is_not():
    """K = 3 R holds for the untruncated law only; at kappa = 3 the cut halves it."""
    K = kk.binned_K(3.0, EDGES, 6.0)
    assert K < 0.7 * 3.0 * kk.moya_ratio(3.0)
    R_closed = K / 3.0
    assert 1.0 / kk.inverse_kappa_from_moya_ratio(R_closed) > 3.5     # closed form: 3.8, not 3
    assert 1.0 / kk.signed_inverse_kappa_binned(K, EDGES, 6.0) == pytest.approx(3.0, rel=1e-5)


@pytest.mark.parametrize("kappa", [3.0, 5.0])
def test_directional_indices_agree_for_a_bikappa_at_every_cut(kappa):
    rng = np.random.default_rng(int(kappa))
    shape = _shape_from(*ke.sample_bikappa(800_000, kappa, 1.0, np.sqrt(2.0), rng=rng))
    ki = kk.directional_series(shape)
    for name in ("par", "perp"):
        for cut in ki["cuts"]:
            d = ki[name]["by_cut"][cut]
            assert d["inv"][0] == pytest.approx(1 / kappa, abs=5 * d["err"][0] + 0.004)


def test_a_maxwellian_gives_zero_in_both_directions():
    rng = np.random.default_rng(5)
    shape = _shape_from(*ke.sample_bimaxwellian(800_000, 1.0, np.sqrt(2.0), rng=rng))
    ki = kk.directional_series(shape)
    for name in ("par", "perp"):
        assert abs(ki[name]["inv"][0]) < 5 * ki[name]["err"][0] + 0.002


def test_directional_split_is_detected():
    """Parallel tail relaxed, perpendicular kept: kappa_par > kappa_perp."""
    rng = np.random.default_rng(9)
    v_fast = ke.sample_bikappa(600_000, 3.0, 1.0, 1.0, rng=rng)
    v_par = rng.standard_normal(600_000)
    ki = kk.directional_series(_shape_from(v_par, v_fast[1], v_fast[2]))
    assert abs(ki["par"]["inv"][0]) < 0.01
    assert ki["perp"]["inv"][0] == pytest.approx(1 / 3.0, abs=0.02)


def test_statistical_error_matches_the_scatter():
    rng = np.random.default_rng(21)
    vals, errs = [], []
    for _ in range(30):
        v = ke.sample_bikappa(80_000, 5.0, 1.0, 1.0, rng=rng)[0]
        u = (v - v.mean()) / v.std()
        counts, _ = np.histogram(u, bins=EDGES)
        d = kk.directional_index(counts / np.diff(EDGES), EDGES, v.size, 6.0)
        vals.append(d["inv"])
        errs.append(d["err"])
    assert np.median(errs) == pytest.approx(np.std(vals), rel=0.35)
