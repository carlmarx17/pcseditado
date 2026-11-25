#!/usr/bin/env python3
"""
kappa_kurtosis.py — the kurtosis closure of Moya et al. and directional kappa indices
====================================================================================
Two moment estimators of kappa that complement the truncated, whitened
kappa_eff of kappa_eff.py, and the checks that say how far any of them can be
trusted.

1. **Moya et al. (A&A 707, A78, 2026; arXiv:2601.13888), Eqs. 15-16 and 24.**
   Their quasi-linear theory closes the kappa equation with the total fourth
   moment K = <|v|^4> of the bi-Kappa,

       K = G(kappa) [2 theta_perp^4 + theta_perp^2 theta_par^2 + (3/4) theta_par^4],
       G(kappa) = [kappa/(kappa - 3/2)] [kappa/(kappa - 5/2)] .

   In the measured per-component variances sigma_j^2 = F(kappa) theta_j^2 / 2,
   F = kappa/(kappa - 3/2), this is the ratio of K to the |v|^4 of the
   bi-Maxwellian with the same variances:

       R = <|dv|^4> / (3 sigma_par^4 + 8 sigma_perp^4 + 4 sigma_par^2 sigma_perp^2)
         = G/F^2 = (kappa - 3/2)/(kappa - 5/2)
       <=>  1/kappa = 2 (R - 1)/(5 R - 3) ,

   which is 0 for a Maxwellian (R = 1) and continues smoothly to negative
   values for a distribution flatter than a Maxwellian. The normalisation
   makes R independent of the temperature anisotropy for an exact bi-Kappa,
   and R is unchanged by the core (Moya) or second-moment (these runs)
   convention for theta, because both cancel in the ratio.

   Relation to kappa_eff: the whitened kurtosis of kappa_eff.py has the same
   kappa dependence, K_w = (5/3)(kappa - 3/2)/(kappa - 5/2) = (5/3) R. For
   isotropic temperatures the two are identical; for A != 1 they weight the
   components differently (R by sigma^4, so perpendicular ions dominate at
   A > 1; K_w equally), and they disagree when the parallel and perpendicular
   tails do not share one kappa. The untruncated R needs kappa > 5/2 to
   exist and kappa > 9/2 for its sampling error to exist; on the kappa = 3
   runs it is formally defined but its error bar is not (``error_defined``).
   kappa_eff is its truncated, robust version.

2. **Directional indices kappa_par and kappa_perp.** The marginal of one
   velocity component of the multivariate bi-Kappa (the PSC loader) is a
   Student t with nu = 2 kappa - 1, whose kurtosis is

       K_j = <dv_j^4>/sigma_j^4 = 3 (kappa - 3/2)/(kappa - 5/2) = 3 R .

   For an exact bi-Kappa K_par and K_perp give the same kappa; resonant
   scattering acts on one direction first (the cyclotron resonance picks
   v_par) and splits them. They are measured on the standardised
   histograms that vdf_spatial.py already writes at every snapshot
   (vdf_shape_series.npz, u = dv/sigma in [-6, 6], 96 bins), so they need no
   new pass over the particles, and they are inverted against the *same*
   binned and truncated theory curve, so the binning (Sheppard) bias and the
   truncation cancel by construction.

Error budget, three bands
-------------------------
* statistical: influence function of the kurtosis over the kept bins, with
  n the particle count (the perpendicular histogram pools two components
  of the same ions, so n is the number of ions, not of samples);
* truncation (systematic): the same index inverted with |u| <= 4, 5 and 6.
  A true kappa law gives the same kappa at every cut; a spread larger than
  the statistical band says the shape is *not* a kappa law (core plateau,
  tail depletion), which is information, not noise;
* direction (systematic): kappa_par against kappa_perp.

Usage
-----
    import kappa_kurtosis as kk
    kk.moya_kappa_from_velocities(v_par, v_p1, v_p2, w)
    kk.directional_series(shape)          # shape = kappa_dynamics.load_shape(root)
    python kappa_kurtosis.py --self-test
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import optimize, stats

import kappa_eff as ke

__all__ = [
    "moya_G", "moya_F", "moya_ratio", "inverse_kappa_from_moya_ratio",
    "moya_kappa_from_velocities",
    "marginal_bin_probabilities", "binned_K", "binned_K_maxwellian",
    "signed_inverse_kappa_binned", "binned_kurtosis", "directional_index",
    "directional_series", "TRUNCATIONS",
]

#: |u| cuts of the truncation band; 6 is the edge of the stored histograms.
TRUNCATIONS = (4.0, 5.0, 6.0)
#: Lower end of the 1-D inversion. Below kappa ~ 2 the binned, truncated
#: kurtosis of a 4-sigma cut stops being monotonic in kappa (most of the
#: distinctive tail is beyond the cut and the unit-variance core narrows), so
#: the inversion domain stops there; no run starts below kappa = 3.
KAPPA_MIN_1D = 2.0
KAPPA_MAX = ke.KAPPA_MAX


# ── Moya et al. closure ──────────────────────────────────────────────────────

def moya_F(kappa: float) -> float:
    """F(kappa) = kappa/(kappa - 3/2), kinetic over Maxwellian temperature (their Eq. 6)."""
    return float(kappa) / (float(kappa) - 1.5)


def moya_G(kappa: float) -> float:
    """G(kappa) = [kappa/(kappa - 3/2)][kappa/(kappa - 5/2)] (their Eq. 24); kappa > 5/2."""
    kappa = float(kappa)
    if kappa <= 2.5:
        return float("inf")
    return kappa / (kappa - 1.5) * kappa / (kappa - 2.5)


def moya_ratio(kappa: float) -> float:
    """R = G/F^2 = (kappa - 3/2)/(kappa - 5/2): <|dv|^4> over its bi-Maxwellian value."""
    kappa = float(kappa)
    if not np.isfinite(kappa):
        return 1.0
    if kappa <= 2.5:
        return float("inf")
    return (kappa - 1.5) / (kappa - 2.5)


def inverse_kappa_from_moya_ratio(R: float) -> float:
    """1/kappa = 2 (R - 1)/(5 R - 3); 0 at the Maxwellian, negative when flatter."""
    R = float(R)
    if not np.isfinite(R) or R <= 0.6:
        return float("nan")
    return 2.0 * (R - 1.0) / (5.0 * R - 3.0)


def moya_kappa_from_velocities(v_par, v_p1, v_p2, weights=None) -> dict:
    """Moya et al. total-kurtosis kappa of weighted, field-aligned velocities.

    Untruncated by definition (it is the moment their closure evolves). The
    error is the influence function of R including the two variances; it
    needs <v^8>, i.e. kappa > 9/2, and ``error_defined`` says whether the
    point estimate is in that range.
    """
    v_par = np.asarray(v_par, dtype=float)
    v_p1 = np.asarray(v_p1, dtype=float)
    v_p2 = np.asarray(v_p2, dtype=float)
    w = np.ones(v_par.size) if weights is None else np.asarray(weights, dtype=float)
    nan = {"R": float("nan"), "R_se": float("nan"), "inv_kappa": float("nan"),
           "inv_kappa_err": float("nan"), "kappa": float("nan"), "error_defined": False}
    if v_par.size < 100 or np.sum(w) <= 0:
        return nan
    wsum = np.sum(w)
    dpar = v_par - np.sum(w * v_par) / wsum
    dp1 = v_p1 - np.sum(w * v_p1) / wsum
    dp2 = v_p2 - np.sum(w * v_p2) / wsum
    xa = dpar * dpar
    xb = 0.5 * (dp1 * dp1 + dp2 * dp2)
    x4 = (xa + dp1 * dp1 + dp2 * dp2) ** 2
    a, b, m4 = (np.sum(w * xa) / wsum, np.sum(w * xb) / wsum, np.sum(w * x4) / wsum)
    D = 3.0 * a * a + 8.0 * b * b + 4.0 * a * b
    if D <= 0:
        return nan
    R = m4 / D
    influence = (x4 - m4) / D - m4 / D ** 2 * ((6.0 * a + 4.0 * b) * (xa - a)
                                              + (16.0 * b + 4.0 * a) * (xb - b))
    R_se = float(np.sqrt(np.sum((w * influence) ** 2)) / wsum)
    inv = inverse_kappa_from_moya_ratio(R)
    lo, hi = inverse_kappa_from_moya_ratio(R - R_se), inverse_kappa_from_moya_ratio(R + R_se)
    kappa = 1.0 / inv if inv > 0 else float("inf")
    return {"R": float(R), "R_se": R_se, "inv_kappa": inv,
            "inv_kappa_err": float(0.5 * (hi - lo)), "kappa": kappa,
            "error_defined": bool(kappa > 4.5)}


# ── Binned, truncated 1-D kurtosis (directional indices) ─────────────────────

def _centres(edges) -> np.ndarray:
    edges = np.asarray(edges, dtype=float)
    return 0.5 * (edges[1:] + edges[:-1])


@lru_cache(maxsize=4096)
def _bin_probabilities(kappa: float, edges: tuple) -> np.ndarray:
    e = np.asarray(edges, dtype=float)
    if not np.isfinite(kappa):
        return np.diff(stats.norm.cdf(e))
    nu = 2.0 * kappa - 1.0
    return np.diff(stats.t.cdf(e / np.sqrt((nu - 2.0) / nu), df=nu))


def marginal_bin_probabilities(kappa: float, edges) -> np.ndarray:
    """Probability per bin of one unit-variance component of the bi-Kappa (kappa = inf: Gaussian)."""
    return _bin_probabilities(float(kappa), tuple(np.asarray(edges, dtype=float)))


def _K_of_probabilities(p: np.ndarray, centres: np.ndarray, u_max: float) -> float:
    keep = np.abs(centres) < u_max
    p, x = p[keep], centres[keep] ** 2
    total = np.sum(p)
    if total <= 0:
        return float("nan")
    m2, m4 = np.sum(p * x) / total, np.sum(p * x * x) / total
    return float(m4 / (m2 * m2))


@lru_cache(maxsize=4096)
def _binned_K(kappa: float, edges: tuple, u_max: float) -> float:
    return _K_of_probabilities(_bin_probabilities(kappa, edges),
                               _centres(np.asarray(edges)), u_max)


def binned_K(kappa: float, edges, u_max: float) -> float:
    """Kurtosis of the bi-Kappa marginal binned on ``edges`` and cut at |u| < u_max.

    Bin centres stand for the particles of each bin, exactly as in the
    estimator, and the variance unit is the untruncated one (the histograms
    are standardised by the full-sample sigma before binning).
    """
    return _binned_K(float(kappa), tuple(np.asarray(edges, dtype=float)), float(u_max))


def binned_K_maxwellian(edges, u_max: float) -> float:
    return binned_K(float("inf"), edges, u_max)


def signed_inverse_kappa_binned(K: float, edges, u_max: float) -> float:
    """1/kappa of a binned, truncated 1-D kurtosis, continued through the Maxwellian.

    Same convention as kappa_eff.signed_inverse_kappa: above the Maxwellian
    value the binned relation is inverted; below it the value continues
    linearly with the slope at the Maxwellian (negative = flatter), and above
    the hardest tail of the domain it saturates at 1/KAPPA_MIN_1D.
    """
    if not np.isfinite(K):
        return float("nan")
    edge = binned_K(KAPPA_MAX, edges, u_max)
    if K <= edge:
        slope = (edge - binned_K_maxwellian(edges, u_max)) * KAPPA_MAX
        return 1.0 / KAPPA_MAX + (K - edge) / slope
    hard = binned_K(KAPPA_MIN_1D, edges, u_max)
    if K >= hard:
        return 1.0 / KAPPA_MIN_1D
    kappa = optimize.brentq(lambda k: binned_K(k, edges, u_max) - K,
                            KAPPA_MIN_1D, KAPPA_MAX, xtol=1e-8, rtol=1e-10)
    return 1.0 / float(kappa)


def binned_kurtosis(density, edges, n: float, u_max: float) -> tuple[float, float]:
    """(K, standard error) of a standardised histogram cut at |u| < u_max.

    ``density`` is per unit u (any normalisation); n the number of
    independent samples in the histogram (all bins). The error is the
    influence function of m4/m2^2 over the samples inside the cut.
    """
    density = np.asarray(density, dtype=float)
    c = _centres(edges)
    p = density * np.diff(np.asarray(edges, dtype=float))
    finite = np.isfinite(p)
    keep = (np.abs(c) < u_max) & finite
    total_all = np.sum(p[finite])
    p, x = p[keep], c[keep] ** 2
    total = np.sum(p)
    if total <= 0 or not n or n < 100:
        return float("nan"), float("nan")
    n_kept = n * total / total_all        # samples inside the cut
    p = p / total
    m2, m4 = np.sum(p * x), np.sum(p * x * x)
    K = m4 / (m2 * m2)
    influence = (x * x - m4) / m2 ** 2 - 2.0 * m4 * (x - m2) / m2 ** 3
    return float(K), float(np.sqrt(np.sum(p * influence ** 2) / n_kept))


def directional_index(density, edges, n: float, u_max: float = 6.0) -> dict:
    """Signed 1/kappa of one velocity component, with its statistical error."""
    K, se = binned_kurtosis(density, edges, n, u_max)
    inv = signed_inverse_kappa_binned(K, edges, u_max)
    lo = signed_inverse_kappa_binned(K - se, edges, u_max)
    hi = signed_inverse_kappa_binned(K + se, edges, u_max)
    return {"K": K, "K_se": se, "inv": inv, "err": float(0.5 * (hi - lo))}


def directional_series(shape: dict, truncations=TRUNCATIONS) -> dict | None:
    """kappa_par and kappa_perp in time from vdf_shape_series.npz.

    Returns, per direction, t, the index at the widest cut (``inv``), its
    statistical error (``err``) and the envelope over the cuts
    (``sys_lo``/``sys_hi``), plus the index at every cut (``by_cut``).
    """
    if not shape or "par_density" not in shape:
        return None
    edges = np.asarray(shape["edges"], dtype=float)
    cuts = [u for u in truncations if u <= edges[-1] + 1e-9]
    ref = max(cuts)
    t = np.asarray(shape["t"], dtype=float)
    out = {"t": t, "cuts": cuts, "reference_cut": ref}
    for name, n_scale in (("par", 1.0), ("perp", 0.5)):
        dens = np.asarray(shape[f"{name}_density"], dtype=float)
        counts = np.asarray(shape[f"{name}_counts"], dtype=float)
        by_cut = {}
        for u in cuts:
            vals = [directional_index(d, edges, n_scale * np.sum(c), u)
                    for d, c in zip(dens, counts)]
            by_cut[u] = {"inv": np.array([v["inv"] for v in vals]),
                         "err": np.array([v["err"] for v in vals]),
                         "K": np.array([v["K"] for v in vals])}
        stack = np.vstack([by_cut[u]["inv"] for u in cuts])
        out[name] = {"inv": by_cut[ref]["inv"], "err": by_cut[ref]["err"],
                     "K": by_cut[ref]["K"],
                     "sys_lo": np.nanmin(stack, axis=0), "sys_hi": np.nanmax(stack, axis=0),
                     "by_cut": by_cut}
    return out


# ── Self-test ────────────────────────────────────────────────────────────────

def self_test(verbose: bool = True) -> bool:
    ok = True
    edges = np.linspace(-6.0, 6.0, 97)
    rng = np.random.default_rng(7)

    # Moya closure: R(kappa) round trip and its identity with the whitened kurtosis.
    for kap in (3.0, 5.0, 12.0):
        good = abs(1.0 / inverse_kappa_from_moya_ratio(moya_ratio(kap)) - kap) < 1e-10
        good &= abs(ke.untruncated_K(kap) - 5.0 / 3.0 * moya_ratio(kap)) < 1e-12
        ok &= good
        if verbose:
            print(f"  R({kap:g}) = {moya_ratio(kap):.4f}, K_w = 5/3 R  {'OK' if good else 'FAIL'}")

    # Moya estimator on an anisotropic bi-kappa with kappa > 9/2 (error defined).
    v = ke.sample_bikappa(1_000_000, 8.0, 1.0, np.sqrt(2.0), rng=rng)
    res = moya_kappa_from_velocities(*v)
    good = abs(res["inv_kappa"] - 1 / 8.0) < 4 * res["inv_kappa_err"] + 0.004
    ok &= good
    if verbose:
        print(f"  Moya kappa (true 8, A=2) = {res['kappa']:.2f} +- "
              f"{res['inv_kappa_err'] * res['kappa'] ** 2:.2f}  {'OK' if good else 'FAIL'}")

    # 1-D binned inversion: monotonic, round trip, and recovery on particles.
    for u in TRUNCATIONS:
        grid = np.array([binned_K(k, edges, u) for k in np.geomspace(KAPPA_MIN_1D, KAPPA_MAX, 80)])
        mono = bool(np.all(np.diff(grid) < 0))
        ok &= mono
        if verbose:
            print(f"  binned K monotonic in kappa at |u| < {u:g}: {'OK' if mono else 'FAIL'}")
    for kap in (3.0, 5.0):
        v = ke.sample_bikappa(600_000, kap, 1.0, np.sqrt(2.0), rng=rng)
        for comp, label in ((v[0], "par"), (v[1], "perp")):
            u = (comp - comp.mean()) / comp.std()
            dens, _ = np.histogram(u, bins=edges, density=False)
            idx = directional_index(dens / np.diff(edges), edges, comp.size)
            good = abs(1.0 / idx["inv"] - kap) < 0.15 * kap
            ok &= good
            if verbose:
                print(f"  kappa_{label} (true {kap:g}) = {1 / idx['inv']:.3f}  {'OK' if good else 'FAIL'}")
    return ok


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        print("kappa_kurtosis self-test:")
        passed = self_test()
        print("PASSED" if passed else "FAILED")
        return 0 if passed else 1
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
