#!/usr/bin/env python3
"""
vdf_spatial.py — spatially resolved VDF inside the prt window
=============================================================
The rest of the pipeline averages the VDF over the whole particle window, so a
magnetic hole and the background plasma end up mixed into the same histogram.
This module uses the positions PSC does write to the prt files (`hdf5_prt`:
x, y, z, px, py, pz, q, m, w) and that
`PICDataReader.read_particles_snapshot` discards.

Four diagnostics:

  1. **Anisotropy map per macro-cell.** The prt window is split into
     `--macrocells` x `--macrocells` blocks; T_par, T_perp and A are computed
     from the particles in each. This is independent of `moment_thermal_maps`,
     which gets them from the grid moments, so the two can be cross-checked.

  2. **VDF conditioned on the local |B|.** Particles are classified by the |B|
     of their cell into `hole` (low percentile), `ambient` and `peak` (high
     percentile), and f(v_par) and f(v_perp) are compared across populations.
     This is the magnetic-hole question: if the anisotropy is regulated
     locally, the VDF inside the hole is not the background one. Each
     population also carries its kappa_eff (the truncated, whitened estimator
     from `kappa_eff.py`).

  3. **Trapped/passing split and b-binned profiles.** Every particle is
     labelled with b = |B|_local/B_ref and with the adiabatic criterion
     sin^2(alpha) > b, then binned in b: n(b), T_perp/T_par(b), trapped
     fraction(b) and kappa_eff(b), per snapshot and aggregated (a superposed
     epoch in field space). This is the profile the Liouville closures predict
     (`liouville_kappa.py`) and the central figure of the paper.

  4. **2D VDF with the trapping boundary.** f(v_par, v_perp) for the three
     populations of item 2, on a common grid and colour scale, with the
     sin^2(alpha) = b boundary drawn on top. It is the velocity-plane version
     of what item 3 measures integrated: where the domain sits that the
     adiabatic mapping cannot fill.

Axis convention (verified against `rho_i`, corr = 0.81 vs 0.01 for the
transpose): field and moment arrays arrive as (Nz, Ny), axis 0 = Z,
axis 1 = Y. Particle positions come in code units (d_e) with the origin at the
centre of the domain, hence `cell = (coord + DOMAIN_DE/2) / dx_code`.

The anisotropy is measured against the **local field** b = B/|B|, not against
global z: inside a hole the field bends, and projecting onto z mixes the
components. Both are reported so they can be compared.

Typical use:
    python vdf_spatial.py --data-dir ../corridas_locales/mi_prueba --outdir out
    python vdf_spatial.py --data-dir /path/to/run --steps 600000 900000
    python vdf_spatial.py --data-dir /path/to/run --species electron --macrocells 12
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

import plot_style as ps

ps.apply()

import kappa_eff as ke
import kappa_kurtosis as kk
from vdf_validation import mixture_tail_budget
from data_reader import PICDataReader
from psc_units import (
    B0, DOMAIN_DE, DOMAIN_DI_Y, DOMAIN_DI_Z, KAPPA, N_GRID_Y, N_GRID_Z, PROFILE_LABEL,
    VA, step_to_omegaci,
)

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "figure.titlesize": 18,
})

DPI = 200
DX_CODE = DOMAIN_DE / N_GRID_Y          # cell size in code units


# ── Reading ──────────────────────────────────────────────────────────────────

def load_particles(path: str, species: str, max_particles: int) -> dict:
    """Particles of one species with their (iy, iz) cell already computed."""
    data = PICDataReader.read_particles_with_positions(path, max_particles)
    mask = data["q"] > 0 if species == "ion" else data["q"] < 0
    if not np.any(mask):
        raise ValueError(f"No '{species}' particles in {path}")

    out = {k: data[k][mask] for k in ("y", "z", "px", "py", "pz", "w", "m")}
    out["iy"] = np.floor((out["y"] + DOMAIN_DE / 2.0) / DX_CODE).astype(int)
    out["iz"] = np.floor((out["z"] + DOMAIN_DE / 2.0) / DX_CODE).astype(int)
    np.clip(out["iy"], 0, N_GRID_Y - 1, out=out["iy"])
    np.clip(out["iz"], 0, N_GRID_Z - 1, out=out["iz"])
    out["mass"] = float(np.abs(np.average(out["m"], weights=out["w"])))
    return out


def load_b_field(field_file: str) -> dict:
    """(Bx, By, Bz) as 2D (Nz, Ny) arrays, plus |B| and its fluctuation."""
    fields = PICDataReader.read_multiple_fields_3d(
        field_file, "jeh", ["hx_fc/p0/3d", "hy_fc/p0/3d", "hz_fc/p0/3d"])
    bx = PICDataReader.flatten_2d_slice(fields["hx_fc/p0/3d"]).astype(float)
    by = PICDataReader.flatten_2d_slice(fields["hy_fc/p0/3d"]).astype(float)
    bz = PICDataReader.flatten_2d_slice(fields["hz_fc/p0/3d"]).astype(float)
    bmag = np.sqrt(bx**2 + by**2 + bz**2)
    return {"bx": bx, "by": by, "bz": bz, "bmag": bmag,
            "delta_b_over_b0": (bmag - B0) / B0}


# ── Local frame and moments ──────────────────────────────────────────────────

def local_frame_velocities(part: dict, bfield: dict) -> dict:
    """Project the velocities onto each particle's *local* field.

    Returns v_par and the two perpendicular components (v_perp1, v_perp2) in an
    orthonormal basis tied to b = B/|B|, plus the global version (z as the
    parallel axis) for comparison. PSC stores u = gamma v (c = 1); the
    velocities are converted here, so every VDF of this module is f(v).
    Temperatures m Var(v) differ from the initialisation's m Var(u) by
    O(T/mc^2): negligible for ions, a few per cent for heated electrons.
    """
    iz, iy = part["iz"], part["iy"]
    bx = bfield["bx"][iz, iy]
    by = bfield["by"][iz, iy]
    bz = bfield["bz"][iz, iy]
    bmag = np.sqrt(bx**2 + by**2 + bz**2)
    bmag = np.where(bmag > 1e-30, bmag, 1e-30)
    ux, uy, uz = bx / bmag, by / bmag, bz / bmag

    # Reference vector for building the perpendicular basis; the axis is
    # swapped where b is nearly parallel to z, so the cross product does not
    # degenerate.
    near_z = np.abs(uz) > 0.9
    rx = np.where(near_z, 1.0, 0.0)
    ry = np.zeros_like(ux)
    rz = np.where(near_z, 0.0, 1.0)

    e1x, e1y, e1z = ry * uz - rz * uy, rz * ux - rx * uz, rx * uy - ry * ux
    norm = np.sqrt(e1x**2 + e1y**2 + e1z**2)
    norm = np.where(norm > 1e-30, norm, 1e-30)
    e1x, e1y, e1z = e1x / norm, e1y / norm, e1z / norm
    e2x, e2y, e2z = uy * e1z - uz * e1y, uz * e1x - ux * e1z, ux * e1y - uy * e1x

    gamma = np.sqrt(1.0 + part["px"]**2 + part["py"]**2 + part["pz"]**2)
    vx, vy, vz = part["px"] / gamma, part["py"] / gamma, part["pz"] / gamma
    return {
        "v_par": vx * ux + vy * uy + vz * uz,
        "v_perp1": vx * e1x + vy * e1y + vz * e1z,
        "v_perp2": vx * e2x + vy * e2y + vz * e2z,
        "v_par_global": vz,
        "v_perp1_global": vx,
        "v_perp2_global": vy,
        "bmag_local": bmag,
    }


def _wvar(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0 or np.sum(weights) <= 0:
        return float("nan")
    mean = np.average(values, weights=weights)
    return float(np.average((values - mean) ** 2, weights=weights))


def anisotropy_noise_floor(count: int) -> float:
    """Expected relative error of A from sampling noise with N particles.

    For a variance estimator with N independent samples,
    Var(s^2)/sigma^4 ~ 2/N. T_par uses one component (2/N) and T_perp averages
    two (1/N), so sigma_A / A ~ sqrt(3/N). Without this floor, the colour scale
    of an A map turns PIC noise into apparent structure.
    """
    if count <= 0:
        return float("nan")
    return float(np.sqrt(3.0 / count))


def anisotropy_from(v_par, v_p1, v_p2, weights, mass) -> dict:
    """T_par, T_perp and A of a subset of particles."""
    tpar = mass * _wvar(v_par, weights)
    tperp = 0.5 * mass * (_wvar(v_p1, weights) + _wvar(v_p2, weights))
    if not np.isfinite(tpar) or tpar <= 0:
        return {"T_parallel": tpar, "T_perp": tperp, "A": float("nan"),
                "count": int(v_par.size)}
    return {"T_parallel": float(tpar), "T_perp": float(tperp),
            "A": float(tperp / tpar), "count": int(v_par.size)}


# ── Diagnostic 1: map per macro-cell ─────────────────────────────────────────

def macrocell_map(part: dict, vel: dict, lo, hi, nblocks: int) -> dict:
    """Anisotropy per spatial block inside the prt window."""
    y0, y1 = int(lo[1]), int(hi[1])
    z0, z1 = int(lo[2]), int(hi[2])
    edges_y = np.linspace(y0, y1, nblocks + 1)
    edges_z = np.linspace(z0, z1, nblocks + 1)

    by = np.clip(np.digitize(part["iy"], edges_y) - 1, 0, nblocks - 1)
    bz = np.clip(np.digitize(part["iz"], edges_z) - 1, 0, nblocks - 1)
    inside = ((part["iy"] >= y0) & (part["iy"] < y1) &
              (part["iz"] >= z0) & (part["iz"] < z1))

    a_map = np.full((nblocks, nblocks), np.nan)      # [block_z, block_y]
    tpar_map = np.full((nblocks, nblocks), np.nan)
    tperp_map = np.full((nblocks, nblocks), np.nan)
    count_map = np.zeros((nblocks, nblocks), dtype=int)

    flat = bz * nblocks + by
    order = np.argsort(flat[inside], kind="stable")
    idx_inside = np.flatnonzero(inside)[order]
    keys = flat[idx_inside]
    bounds = np.searchsorted(keys, np.arange(nblocks * nblocks + 1))

    for cell in range(nblocks * nblocks):
        sel = idx_inside[bounds[cell]:bounds[cell + 1]]
        if sel.size < 200:                      # PIC noise: block too sparse
            continue
        stats = anisotropy_from(vel["v_par"][sel], vel["v_perp1"][sel],
                                vel["v_perp2"][sel], part["w"][sel],
                                part["mass"])
        jz, jy = divmod(cell, nblocks)
        a_map[jz, jy] = stats["A"]
        tpar_map[jz, jy] = stats["T_parallel"]
        tperp_map[jz, jy] = stats["T_perp"]
        count_map[jz, jy] = stats["count"]

    return {"A": a_map, "T_parallel": tpar_map, "T_perp": tperp_map,
            "count": count_map, "edges_y": edges_y, "edges_z": edges_z,
            "nblocks": nblocks}


# ── Diagnostic 2: VDF conditioned on the local |B| ───────────────────────────

def condition_on_field(part: dict, vel: dict, lo, hi, percentile: float,
                       s_max: float = ke.DEFAULT_S_MAX,
                       n_boot: int = 0) -> dict:
    """Split into hole / ambient / peak by each particle's local |B|."""
    y0, y1 = int(lo[1]), int(hi[1])
    z0, z1 = int(lo[2]), int(hi[2])
    inside = ((part["iy"] >= y0) & (part["iy"] < y1) &
              (part["iz"] >= z0) & (part["iz"] < z1))
    b_local = vel["bmag_local"]
    b_in = b_local[inside]
    if b_in.size == 0:
        return {}

    b_lo = np.percentile(b_in, percentile)
    b_hi = np.percentile(b_in, 100.0 - percentile)

    groups = {
        "hole": inside & (b_local <= b_lo),
        "ambient": inside & (b_local > b_lo) & (b_local < b_hi),
        "peak": inside & (b_local >= b_hi),
        "all": inside,
    }

    out = {"thresholds": {"b_lo_over_B0": float(b_lo / B0),
                          "b_hi_over_B0": float(b_hi / B0),
                          "percentile": percentile}}
    for name, sel in groups.items():
        idx = np.flatnonzero(sel)
        if idx.size < 200:
            continue
        stats = anisotropy_from(vel["v_par"][idx], vel["v_perp1"][idx],
                                vel["v_perp2"][idx], part["w"][idx],
                                part["mass"])
        glob = anisotropy_from(vel["v_par_global"][idx],
                               vel["v_perp1_global"][idx],
                               vel["v_perp2_global"][idx],
                               part["w"][idx], part["mass"])
        stats["A_global_z"] = glob["A"]
        stats["b_mean_over_B0"] = float(np.mean(b_local[idx]) / B0)
        stats["idx"] = idx
        # kappa_eff of the population (truncated + whitened): the hole vs peak
        # comparison is the two-point version of fig. 7.
        if idx.size >= 2000:
            res = ke.kappa_eff_from_velocities(
                vel["v_par"][idx], vel["v_perp1"][idx], vel["v_perp2"][idx],
                weights=part["w"][idx], s_max=s_max, n_boot=n_boot)
            stats["kappa_eff"] = res["kappa"]
            stats["kappa_err"] = res["kappa_err"]
            stats["inv_kappa_signed"] = res["inv_kappa_signed"]
            stats["inv_kappa_signed_err"] = res["inv_kappa_signed_err"]
            # Total-kurtosis index of Moya et al. (A&A 707, A78), untruncated.
            moya = kk.moya_kappa_from_velocities(
                vel["v_par"][idx], vel["v_perp1"][idx], vel["v_perp2"][idx], part["w"][idx])
            stats["inv_kappa_moya"] = moya["inv_kappa"]
            stats["inv_kappa_moya_err"] = moya["inv_kappa_err"]
            stats["moya_R"] = moya["R"]
        else:
            stats["kappa_eff"] = float("nan")
            stats["kappa_err"] = float("nan")
            stats["inv_kappa_signed"] = float("nan")
            stats["inv_kappa_signed_err"] = float("nan")
            stats["inv_kappa_moya"] = float("nan")
            stats["inv_kappa_moya_err"] = float("nan")
            stats["moya_R"] = float("nan")
        out[name] = stats
    return out


def vdf_profiles(part: dict, vel: dict, groups: dict, nbins: int = 120) -> dict:
    """Normalised f(v_par) and f(v_perp) on a grid common to the 3 groups."""
    present = [g for g in ("hole", "ambient", "peak") if g in groups]
    if not present:
        return {}
    all_idx = np.concatenate([groups[g]["idx"] for g in present])
    vpar_all = vel["v_par"][all_idx]
    vperp_all = np.sqrt(vel["v_perp1"][all_idx]**2 + vel["v_perp2"][all_idx]**2)
    vpar_max = float(np.percentile(np.abs(vpar_all), 99.5))
    vperp_max = float(np.percentile(vperp_all, 99.5))
    if not (vpar_max > 0 and vperp_max > 0):
        return {}

    par_edges = np.linspace(-vpar_max, vpar_max, nbins + 1)
    perp_edges = np.linspace(0.0, vperp_max, nbins + 1)
    profiles = {"v_par_centers": 0.5 * (par_edges[:-1] + par_edges[1:]),
                "v_perp_centers": 0.5 * (perp_edges[:-1] + perp_edges[1:])}

    for name in present:
        idx = groups[name]["idx"]
        w = part["w"][idx]
        vperp = np.sqrt(vel["v_perp1"][idx]**2 + vel["v_perp2"][idx]**2)
        # Normalised by the whole population, not by the plotted range.
        h_par, _ = np.histogram(vel["v_par"][idx], bins=par_edges, weights=w)
        h_par = h_par / (np.sum(w) * np.diff(par_edges))
        h_perp, _ = np.histogram(vperp, bins=perp_edges, weights=w)
        # f(v_perp) per unit area in the perpendicular plane
        area = np.pi * (perp_edges[1:]**2 - perp_edges[:-1]**2)
        h_perp = h_perp / (np.sum(w) * area)
        profiles[f"{name}_par"] = h_par
        profiles[f"{name}_perp"] = h_perp
    return profiles


# ── Diagnostic 3: trapped/passing split and b-binned profiles ────────────────
#
# A superposed epoch in field space: every particle is labelled with
# b = |B|_local / B_ref (B_ref = a high percentile of |B| over the window
# cells, i.e. the "peak" field the trapped particles bounce against), it is
# classified trapped/passing with the adiabatic criterion sin^2(alpha) > b, and
# then binned in b. Per bin: density, T_perp/T_par, trapped fraction and the
# truncated, whitened kappa_eff — the profile the Liouville closures predict.
#
# The physical decisions, stated explicitly:
#   * Pitch angles are measured in the frame of the mean window drift
#     (weighted, in the local b frame). Subtracting the drift cell by cell
#     would be dominated by PIC noise at nicell ~ 1e3; the window mean is the
#     stable compromise, and in these periodic runs the drift is ~0.
#   * B_ref comes from the field cells of the SAME snapshot, so secular changes
#     of the background field (e.g. numerical heating) do not leak into b as a
#     spurious time evolution.
#   * A particle with b >= 1 cannot satisfy sin^2(alpha) > b: it is passing
#     automatically, with no special case needed.


def trapping_classification(part: dict, vel: dict, bfield: dict, lo, hi,
                            b_ref_percentile: float) -> dict:
    """Label every particle with b = |B|/B_ref and trapped/passing."""
    y0, y1 = int(lo[1]), int(hi[1])
    z0, z1 = int(lo[2]), int(hi[2])
    inside = ((part["iy"] >= y0) & (part["iy"] < y1) &
              (part["iz"] >= z0) & (part["iz"] < z1))

    b_cells = bfield["bmag"][z0:z1, y0:y1].ravel()
    b_ref = float(np.percentile(b_cells, b_ref_percentile))

    w = part["w"]
    w_in = w[inside]
    drift = [np.average(vel[k][inside], weights=w_in)
             for k in ("v_par", "v_perp1", "v_perp2")]
    dv_par = vel["v_par"] - drift[0]
    dv_p1 = vel["v_perp1"] - drift[1]
    dv_p2 = vel["v_perp2"] - drift[2]

    v2 = dv_par**2 + dv_p1**2 + dv_p2**2
    v2 = np.where(v2 > 1e-60, v2, 1e-60)
    sin2a = (dv_p1**2 + dv_p2**2) / v2

    b = vel["bmag_local"] / b_ref
    return {"inside": inside, "b": b, "b_ref": b_ref,
            "b_ref_over_B0": b_ref / B0,
            "trapped": sin2a > b, "sin2a": sin2a,
            "dv_par": dv_par, "dv_p1": dv_p1, "dv_p2": dv_p2,
            "cell_b": b_cells / b_ref, "drift": drift}


def _wquantile(values: np.ndarray, weights: np.ndarray, q) -> np.ndarray:
    """Weighted quantiles, interpolated over the cumulative CDF."""
    q = np.atleast_1d(np.asarray(q, dtype=float))
    if values.size == 0 or np.sum(weights) <= 0:
        return np.full(q.shape, np.nan)
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cdf = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return np.interp(q, cdf, v)


def trapping_boundary(b, v_perp):
    """The sin^2(alpha) = b boundary, as v_par(v_perp) rather than v_perp(v_par).

    Solving, v_par = +- v_perp sqrt((1-b)/b): the trapped domain is the wedge
    |v_par| < v_perp sqrt((1-b)/b) around the perpendicular axis.
    It is parametrised by v_perp and not by v_par because as b -> 1 the
    boundary closes onto the v_perp axis; in this form the limiting case comes
    out on its own (v_par -> 0, empty trapped domain) instead of an infinite
    slope.
    """
    b = float(b)
    if not np.isfinite(b) or b <= 0.0:
        return np.full_like(np.asarray(v_perp, dtype=float), np.nan)
    if b >= 1.0:
        return np.zeros_like(np.asarray(v_perp, dtype=float))
    return np.asarray(v_perp, dtype=float) * np.sqrt((1.0 - b) / b)


def vdf2d_by_group(part: dict, trap: dict, groups: dict, nbins: int = 90,
                   min_counts: int = 8) -> dict:
    """f(v_par, v_perp) per population, on a grid common to all three.

    It uses the drift-subtracted velocities produced by
    `trapping_classification`, NOT those in `vel`: the sin^2(alpha) = b
    boundary is drawn on this same plane and each particle's pitch angle is
    defined in that frame. Mixing the two frames would shift the boundary
    relative to the particles it is meant to separate.

    What is plotted is the phase-space density f(v_par, v_perp), i.e. the
    weighted histogram divided by the 2 pi v_perp Jacobian of the gyrotropic
    annulus — the same convention `vdf_profiles` already uses for f(v_perp).
    Without that division the v_perp -> 0 edge looks empty for geometric and
    not physical reasons, exactly where the trapping boundary closes.

    Bins holding fewer than `min_counts` *raw* particles are masked: the
    (v_par, v_perp) rectangle has nearly empty corners where the weighted
    density is pure shot noise. This is the same criterion as `plot_vdf2d` in
    `physical_diagnostics.py`.
    """
    present = [g for g in ("hole", "ambient", "peak") if g in groups]
    if not present:
        return {}

    all_idx = np.concatenate([groups[g]["idx"] for g in present])
    vpar_all = trap["dv_par"][all_idx]
    vperp_all = np.hypot(trap["dv_p1"][all_idx], trap["dv_p2"][all_idx])
    vpar_max = float(np.percentile(np.abs(vpar_all), 99.5))
    vperp_max = float(np.percentile(vperp_all, 99.5))
    if not (vpar_max > 0 and vperp_max > 0):
        return {}

    par_edges = np.linspace(-vpar_max, vpar_max, nbins + 1)
    perp_edges = np.linspace(0.0, vperp_max, nbins + 1)
    perp_centers = 0.5 * (perp_edges[:-1] + perp_edges[1:])
    d_par = float(par_edges[1] - par_edges[0])
    d_perp = float(perp_edges[1] - perp_edges[0])
    cell_volume = 2.0 * np.pi * perp_centers * d_perp * d_par

    out = {"v_par_edges": par_edges, "v_perp_edges": perp_edges,
           "min_counts": min_counts, "groups": {}}
    for name in present:
        idx = groups[name]["idx"]
        w = part["w"][idx]
        vpar = trap["dv_par"][idx]
        vperp = np.hypot(trap["dv_p1"][idx], trap["dv_p2"][idx])

        hist, _, _ = np.histogram2d(vpar, vperp, bins=(par_edges, perp_edges),
                                    weights=w)
        counts, _, _ = np.histogram2d(vpar, vperp,
                                      bins=(par_edges, perp_edges))
        w_tot = float(np.sum(w))
        if w_tot <= 0:
            continue
        f = hist / (w_tot * cell_volume[None, :])
        f = np.where((counts >= min_counts) & (f > 0), f, np.nan)

        b_q = _wquantile(trap["b"][idx], w, [0.16, 0.5, 0.84])
        b_med = float(b_q[1])
        out["groups"][name] = {
            "f": f, "count": int(idx.size),
            "b_lo": float(b_q[0]), "b_med": b_med, "b_hi": float(b_q[2]),
            "trapped_fraction": float(
                np.average(trap["trapped"][idx], weights=w)),
            # geometric reference: the same isotropic f gives sqrt(1-b)
            "trapped_fraction_iso": float(
                np.sqrt(1.0 - min(max(b_med, 0.0), 1.0))),
        }
    return out


def bin_by_b(part: dict, trap: dict, edges: np.ndarray, s_max: float,
             n_boot: int, min_count: int = 200,
             min_count_kappa: int = 2000) -> list[dict]:
    """n, A, trapped-fraction and kappa_eff profiles per b bin."""
    inside = trap["inside"]
    w = part["w"]
    nbins = len(edges) - 1

    # density: particles per window cell, normalised to the mean
    cell_hist, _ = np.histogram(trap["cell_b"], bins=edges)
    w_all = float(np.sum(w[inside]))
    n_cells_win = trap["cell_b"].size
    mean_w_per_cell = w_all / n_cells_win if n_cells_win else float("nan")

    idx_all = np.flatnonzero(inside)
    which = np.digitize(trap["b"][idx_all], edges) - 1

    rows = []
    for j in range(nbins):
        sel = idx_all[which == j]
        row = {
            "b_lo": float(edges[j]), "b_hi": float(edges[j + 1]),
            "b_center": float(0.5 * (edges[j] + edges[j + 1])),
            "count": int(sel.size), "n_cells": int(cell_hist[j]),
            "b_mean": float("nan"), "n_over_mean": float("nan"),
            "T_parallel": float("nan"), "T_perp": float("nan"),
            "A": float("nan"), "A_err": float("nan"),
            "trapped_fraction": float("nan"),
            "trapped_fraction_iso": float("nan"),
            "kappa_eff": float("nan"), "kappa_err": float("nan"),
            "kappa_lo": float("nan"), "kappa_hi": float("nan"),
            "inv_kappa_signed": float("nan"), "inv_kappa_signed_err": float("nan"),
        }
        if sel.size < min_count or cell_hist[j] == 0:
            rows.append(row)
            continue

        wj = w[sel]
        row["b_mean"] = float(np.average(trap["b"][sel], weights=wj))
        row["n_over_mean"] = float(
            np.sum(wj) / cell_hist[j] / mean_w_per_cell)
        stats = anisotropy_from(trap["dv_par"][sel], trap["dv_p1"][sel],
                                trap["dv_p2"][sel], wj, part["mass"])
        row["T_parallel"], row["T_perp"] = stats["T_parallel"], stats["T_perp"]
        row["A"] = stats["A"]
        row["A_err"] = stats["A"] * anisotropy_noise_floor(sel.size) \
            if np.isfinite(stats["A"]) else float("nan")
        row["trapped_fraction"] = float(
            np.average(trap["trapped"][sel], weights=wj))
        # geometric reference: trapped fraction of an isotropic f
        b_clip = min(max(row["b_mean"], 0.0), 1.0)
        row["trapped_fraction_iso"] = float(np.sqrt(1.0 - b_clip))

        if sel.size >= min_count_kappa:
            res = ke.kappa_eff_from_velocities(
                trap["dv_par"][sel], trap["dv_p1"][sel], trap["dv_p2"][sel],
                weights=wj, s_max=s_max, n_boot=n_boot)
            row["kappa_eff"] = res["kappa"]
            row["kappa_err"] = res["kappa_err"]
            row["kappa_lo"], row["kappa_hi"] = res["kappa_lo"], res["kappa_hi"]
            row["inv_kappa_signed"] = res["inv_kappa_signed"]
            row["inv_kappa_signed_err"] = res["inv_kappa_signed_err"]
        rows.append(row)
    return rows


def aggregate_b_rows(per_step: dict[int, list[dict]]) -> list[dict]:
    """Combine the b profiles of several snapshots (shared bins).

    Moments and fractions are combined weighting by the bin's particle count at
    each step; kappa_eff is combined as a particle-weighted mean and its error
    as the spread between steps (the steps are the statistically independent
    unit, not the particles).
    """
    if not per_step:
        return []
    steps = sorted(per_step)
    nbins = len(per_step[steps[0]])
    out = []
    for j in range(nbins):
        rows = [per_step[s][j] for s in steps]
        counts = np.array([r["count"] for r in rows], dtype=float)
        base = {"b_lo": rows[0]["b_lo"], "b_hi": rows[0]["b_hi"],
                "b_center": rows[0]["b_center"],
                "count": int(counts.sum()),
                "n_cells": int(sum(r["n_cells"] for r in rows)),
                "n_steps": len(steps)}

        def wmean(key):
            vals = np.array([r[key] for r in rows], dtype=float)
            good = np.isfinite(vals) & (counts > 0)
            if not np.any(good):
                return float("nan"), float("nan"), 0
            mean = float(np.average(vals[good], weights=counts[good]))
            if good.sum() > 1:
                spread = float(np.sqrt(np.average(
                    (vals[good] - mean) ** 2, weights=counts[good])
                    / (good.sum() - 1)))
            else:
                spread = float("nan")
            return mean, spread, int(good.sum())

        for key, err_key in (("b_mean", None), ("n_over_mean", "n_err"),
                             ("A", "A_err"), ("T_parallel", None),
                             ("T_perp", None),
                             ("trapped_fraction", "trapped_fraction_err"),
                             ("trapped_fraction_iso", None)):
            mean, spread, _ = wmean(key)
            base[key] = mean
            if err_key:
                base[err_key] = spread

        # kappa is aggregated in 1/kappa: the Maxwellian limit (kappa = inf) is
        # a legitimate datum, not a gap, and in 1/kappa it is exactly 0.
        inv = np.array([1.0 / r["kappa_eff"] if np.isfinite(r["kappa_eff"])
                        else (0.0 if np.isinf(r["kappa_eff"]) else np.nan)
                        for r in rows])
        good = np.isfinite(inv) & (counts > 0)
        if np.any(good):
            inv_mean = float(np.average(inv[good], weights=counts[good]))
            if good.sum() > 1:
                inv_spread = float(np.sqrt(np.average(
                    (inv[good] - inv_mean) ** 2, weights=counts[good])
                    / (good.sum() - 1)))
            else:
                inv_spread = float("nan")
            base["kappa_eff"] = 1.0 / inv_mean if inv_mean > 0 else float("inf")
            base["kappa_err"] = (inv_spread / inv_mean ** 2
                                 if inv_mean > 0 and np.isfinite(inv_spread)
                                 else float("nan"))
            base["kappa_n_steps"] = int(good.sum())
        else:
            base["kappa_eff"] = float("nan")
            base["kappa_err"] = float("nan")
            base["kappa_n_steps"] = 0
        out.append(base)
    return out


def plot_b_profiles(agg: list[dict], per_step: dict[int, list[dict]],
                    b_ref_info: dict, outdir: Path, prefix: str):
    """Fig. 7-style figure: n, A, trapped fraction and kappa_eff vs b."""
    good = [r for r in agg if r["count"] > 0]
    if not good:
        return None
    b = np.array([r["b_mean"] for r in good])
    steps = sorted(per_step)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), sharex=True)
    fig.subplots_adjust(hspace=0.12, wspace=0.28)

    def faint_curves(ax, key):
        for s in steps:
            rows = per_step[s]
            bb = np.array([r["b_mean"] for r in rows])
            vv = np.array([r[key] for r in rows])
            m = np.isfinite(bb) & np.isfinite(vv)
            if m.sum() > 1:
                ax.plot(bb[m], vv[m], color="0.65", lw=0.8, alpha=0.6,
                        zorder=1)

    # (a) densidad
    ax = axes[0, 0]
    faint_curves(ax, "n_over_mean")
    v = np.array([r["n_over_mean"] for r in good])
    e = np.array([r.get("n_err", np.nan) for r in good])
    ax.errorbar(b, v, yerr=e, color=ps.c("#1f77b4"), lw=2.0, marker="o",
                ms=4, capsize=2, zorder=3)
    ax.axhline(1.0, color="0.4", lw=0.8, ls=":")
    ax.set_ylabel(r"$n \, / \, \langle n \rangle_{\rm window}$")
    ax.set_title("Density")

    # (b) anisotropy
    ax = axes[0, 1]
    faint_curves(ax, "A")
    v = np.array([r["A"] for r in good])
    e = np.array([r.get("A_err", np.nan) for r in good])
    ax.errorbar(b, v, yerr=e, color=ps.c("#d62728"), lw=2.0, marker="o",
                ms=4, capsize=2, zorder=3)
    ax.set_ylabel(r"$A = T_\perp / T_\parallel$")
    ax.set_title("Anisotropy")

    # (c) trapped fraction
    ax = axes[1, 0]
    faint_curves(ax, "trapped_fraction")
    v = np.array([r["trapped_fraction"] for r in good])
    e = np.array([r.get("trapped_fraction_err", np.nan) for r in good])
    ax.errorbar(b, v, yerr=e, color=ps.c("#2ca02c"), lw=2.0, marker="o",
                ms=4, capsize=2, zorder=3, label="measured")
    iso = np.array([r["trapped_fraction_iso"] for r in good])
    order = np.argsort(b)
    ax.plot(b[order], iso[order], color="0.3", lw=1.4, ls="--",
            label=r"isotropic $f$: $\sqrt{1-b}$")
    ax.set_xlabel(r"$b = |B| / B_{\rm ref}$")
    ax.set_ylabel("trapped weight fraction")
    ax.set_title(r"Trapped domain ($\sin^2\alpha > b$)")
    ax.legend(framealpha=0.9)

    # (d) kappa_eff. The axis is capped: kappa = inf (Maxwellian-consistent)
    # and huge values with huge errors are the SAME physical statement ("no
    # resolvable tail"), and both are drawn as bounds: a triangle at the top.
    ax = axes[1, 1]
    cap = 3.0 * KAPPA if KAPPA is not None else 20.0
    v = np.array([r["kappa_eff"] for r in good])
    e = np.array([r.get("kappa_err", np.nan) for r in good])
    m = np.isfinite(v) & (v <= cap)
    ax.errorbar(b[m], v[m], yerr=np.clip(e[m], 0.0, cap), color=ps.c("#9467bd"),
                lw=2.0, marker="o", ms=4, capsize=2, zorder=3,
                label="measured")
    bound = (np.isinf(v)) | (np.isfinite(v) & (v > cap))
    if np.any(bound):
        ax.plot(b[bound], np.full(bound.sum(), 0.97 * cap), marker="^",
                ls="none", ms=7, color=ps.c("#9467bd"), alpha=0.7,
                zorder=3, label=r"Maxwellian-consistent ($\kappa\to\infty$)")
    ax.set_ylim(0.0, cap)
    if not np.any(m) and not np.any(bound):
        ax.text(0.5, 0.5, "no resolvable tail in any |B| bin", transform=ax.transAxes,
                ha="center", va="center", fontsize=11, color=ps.MUTED_CLR)
    if KAPPA is not None:
        ax.axhline(KAPPA, color=ps.c("#ff7f0e"), lw=1.4, ls="--",
                   label=rf"adiabatic invariance: $\kappa_0 = {KAPPA:g}$")
    ax.set_xlabel(r"$b = |B| / B_{\rm ref}$")
    ax.set_ylabel(r"$\kappa_{\rm eff}$ (truncated moments)")
    ax.set_title(r"Spectral index")
    ax.legend(framealpha=0.9)

    n_steps = len(steps)
    fig.suptitle(
        rf"Superposed-epoch profiles in $b$ — {PROFILE_LABEL}, "
        rf"{n_steps} snapshot{'s' if n_steps != 1 else ''}, "
        rf"$B_{{\rm ref}} = {b_ref_info['b_ref_over_B0']:.3f}\,B_0$ "
        rf"(p{b_ref_info['percentile']:g} of window $|B|$)", y=0.97)
    out = outdir / f"{prefix}vdf_b_profiles.png"
    ps.save(fig, out)
    plt.close(fig)
    return out


def plot_vdf2d_trapping(vdf2d: dict, b_ref_info: dict, step: int,
                        outdir: Path, prefix: str):
    """f(v_par, v_perp) de hueco / fondo / pico con la frontera de atrapamiento.

    The three populations share a grid and a colour scale, which is the only
    way for the comparison to be visual rather than an artefact of independent
    normalisation. Each panel carries the sin^2(alpha) = b boundary evaluated
    at that population's weighted median b, with a band between its 16th and
    84th percentiles: within a group b is not a single number, and drawing one
    clean line would suggest a precision the |B| percentile cut does not have.
    """
    groups = vdf2d.get("groups", {})
    present = [g for g in ("hole", "ambient", "peak") if g in groups]
    if not present:
        return None

    # Displayed in units of v_A; f is then a probability per v_A^3.
    par_edges = np.asarray(vdf2d["v_par_edges"]) / VA
    perp_edges = np.asarray(vdf2d["v_perp_edges"]) / VA
    fields = {g: np.asarray(groups[g]["f"]) * VA**3 for g in present}
    finite = np.concatenate([fields[g][np.isfinite(fields[g])] for g in present])
    if finite.size == 0:
        return None
    vmax = float(np.nanmax(finite))
    vmin = max(float(np.nanpercentile(finite, 1.0)), vmax * 1e-5)
    if not (vmax > vmin > 0):
        return None

    labels = {"hole": r"hole (low $|B|$)", "ambient": "ambient",
              "peak": r"peak (high $|B|$)"}
    toci = step_to_omegaci(step)
    fig, axes = plt.subplots(1, len(present), figsize=(6.1 * len(present), 5.6),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    cmap = plt.get_cmap(ps.CMAP_SEQUENTIAL).copy()
    cmap.set_bad(ps.PANEL_BG)
    edge = ps.c("#ff4444")
    perp_line = np.linspace(0.0, perp_edges[-1], 200)
    pcm = None
    for ax, name in zip(axes, present):
        g = groups[name]
        pcm = ax.pcolormesh(par_edges, perp_edges, fields[name].T, cmap=cmap,
                            norm=LogNorm(vmin=vmin, vmax=vmax), shading="auto")

        # the trapped wedge of the median b, with p16/p84 as dotted lines
        par_b = trapping_boundary(g["b_med"], perp_line)
        ax.fill_betweenx(perp_line, -par_b, par_b, color=edge, alpha=0.16,
                         lw=0, label="trapped domain")
        ax.plot(par_b, perp_line, color=edge, lw=2.0)
        ax.plot(-par_b, perp_line, color=edge, lw=2.0,
                label=r"$\sin^2\alpha = b_{\rm med}$")
        for j, b_edge in enumerate((g["b_lo"], g["b_hi"])):
            par_e = trapping_boundary(b_edge, perp_line)
            ax.plot(par_e, perp_line, color=edge, lw=1.0, ls=":", alpha=0.9,
                    label=r"$b$ percentiles 16 / 84 of the population" if j == 0 else None)
            ax.plot(-par_e, perp_line, color=edge, lw=1.0, ls=":", alpha=0.9)

        # Numbers under the panel title, not on the distribution.
        ax.set_xlim(par_edges[0], par_edges[-1])
        ax.set_ylim(0.0, perp_edges[-1])
        ax.set_xlabel(r"$(v_\parallel - \langle v_\parallel \rangle)/v_A$")
        ax.set_title(labels[name] + "\n" + rf"$b = {g['b_med']:.3f}$, trapped $= {g['trapped_fraction']:.3f}$"
                     rf" (iso. ref. ${g['trapped_fraction_iso']:.3f}$)", fontsize=12)
    axes[0].set_ylabel(r"$v_\perp/v_A$")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3,
               frameon=False, fontsize=11)

    cb = fig.colorbar(pcm, ax=list(axes), pad=0.015, fraction=0.035)
    cb.set_label(r"$f(v_\parallel, v_\perp)$  [probability per $v_A^3$]", labelpad=4)

    fig.suptitle(
        rf"VDF and trapped domain — {PROFILE_LABEL}, step {step}, "
        rf"$t\Omega_{{ci}} = {toci:.1f}$,  "
        rf"$B_{{\rm ref}} = {b_ref_info['b_ref_over_B0']:.3f}\,B_0$",
        y=1.03, fontsize=15)
    out = outdir / f"{prefix}vdf_2d_trapping_step{step:09d}.png"
    ps.save(fig, out)
    return out


def write_b_profile_csv(rows: list[dict], step, outdir: Path,
                        prefix: str) -> Path:
    tag = "aggregate" if step is None else f"step{step:09d}"
    out = outdir / f"{prefix}vdf_b_profile_{tag}.csv"
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


# ── Figuras ──────────────────────────────────────────────────────────────────

def plot_overview(bfield, mac, window, groups, profiles, step, outdir, prefix):
    """Snapshot of the saved region + per-macro-cell anisotropy + VDFs."""
    toci = step_to_omegaci(step)
    fig = plt.figure(figsize=(18.5, 12.0))
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.6)

    z0, z1 = window["z_di"]
    y0, y1 = window["y_di"]

    # (a) full domain in field fluctuation, with the prt window marked
    ax = fig.add_subplot(gs[0, 0])
    db = bfield["delta_b_over_b0"]
    lim = float(np.percentile(np.abs(db), 99))
    im = ax.imshow(db.T, origin="lower", cmap=ps.CMAP_DIVERGING, vmin=-lim, vmax=lim,
                   aspect="equal", extent=[0, DOMAIN_DI_Z, 0, DOMAIN_DI_Y])
    ax.add_patch(Rectangle((z0, y0), z1 - z0, y1 - y0, fill=False,
                           edgecolor=ps.c("#00ff00"), lw=2.4, ls="--"))
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"$\delta |B| / B_0$", labelpad=2)
    ps.spatial_axes(ax)
    ax.set_title("Full domain\n(green = prt window)")

    # (b) zoom into the prt window, same quantity
    ax = fig.add_subplot(gs[0, 1])
    iz0, iz1 = window["cells_z"]
    iy0, iy1 = window["cells_y"]
    db_win = db[iz0:iz1, iy0:iy1]
    lim_w = float(np.percentile(np.abs(db_win), 99))
    im = ax.imshow(db_win.T, origin="lower", cmap=ps.CMAP_DIVERGING,
                   vmin=-lim_w, vmax=lim_w, aspect="equal",
                   extent=[z0, z1, y0, y1])
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"$\delta |B| / B_0$", labelpad=2)
    for e in mac["edges_z"]:
        ax.axvline(e * DOMAIN_DI_Z / N_GRID_Z, color="k", lw=0.4, alpha=0.35)
    for e in mac["edges_y"]:
        ax.axhline(e * DOMAIN_DI_Y / N_GRID_Y, color="k", lw=0.4, alpha=0.35)
    ps.spatial_axes(ax, parallel_note=False)
    ax.set_title("prt window: what is saved\n(grid = macro-cells)")

    # (c) anisotropy per macro-cell, from the particles.
    # The scale is set in multiples of the sampling noise, so that a flat map
    # looks flat instead of amplifying PIC noise.
    ax = fig.add_subplot(gs[0, 2])
    a = mac["A"]
    if np.any(np.isfinite(a)):
        amid = float(np.nanmedian(a))
        typical_n = int(np.median(mac["count"][mac["count"] > 0])) \
            if np.any(mac["count"] > 0) else 0
        sigma = amid * anisotropy_noise_floor(typical_n) if typical_n else np.nan
        observed = float(np.nanstd(a))
        span = 3.0 * sigma if np.isfinite(sigma) and sigma > 0 else \
            (float(np.nanstd(a)) or 0.1)
        im = ax.imshow(a.T, origin="lower", cmap=ps.CMAP_SEQUENTIAL, aspect="equal",
                       extent=[z0, z1, y0, y1],
                       vmin=amid - span, vmax=amid + span)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(r"$A = T_\perp / T_\parallel$", labelpad=2)
        ratio = observed / sigma if np.isfinite(sigma) and sigma > 0 else np.nan
        ax.set_title(r"$A$ per macro-cell ($\hat{b}$ frame)"
                     "\n" + rf"scale $\pm 3\sigma_{{\rm noise}}$, "
                     rf"spread/noise = {ratio:.1f}", fontsize=14)
    else:
        ax.set_title(r"$A$ per macro-cell ($\hat{b}$ frame)", fontsize=14)
        ax.text(0.5, 0.5, "no macro-cell holds the 200 particles\nneeded for a noise-limited $A$",
                transform=ax.transAxes, ha="center", va="center", fontsize=11, color=ps.MUTED_CLR)
        ax.set_xlim(z0, z1)
        ax.set_ylim(y0, y1)
    ps.spatial_axes(ax, parallel_note=False)

    # (d) f(v_par) per population
    ax = fig.add_subplot(gs[1, 0])
    colors = {"hole": ps.c("#1f77b4"), "ambient": ps.c("#7f7f7f"), "peak": ps.c("#d62728")}
    labels = {"hole": "hole (low $|B|$)", "ambient": "ambient",
              "peak": "peak (high $|B|$)"}
    if profiles:
        for name, color in colors.items():
            key = f"{name}_par"
            if key in profiles:
                ax.semilogy(profiles["v_par_centers"] / VA, profiles[key] * VA,
                            color=color, lw=1.8, label=labels[name])
    ax.set_xlabel(r"$v_\parallel/v_A$")
    ax.set_ylabel(r"$f(v_\parallel)$  [per $v_A$]")
    ax.set_title(r"Parallel VDF conditioned on local $|B|$")
    # Below the panel: the three populations overlap everywhere inside it.
    ax.legend(framealpha=0.9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
              frameon=False, fontsize=10)

    # (e) f(v_perp) per population
    ax = fig.add_subplot(gs[1, 1])
    if profiles:
        for name, color in colors.items():
            key = f"{name}_perp"
            if key in profiles:
                ax.semilogy(profiles["v_perp_centers"] / VA, profiles[key] * VA**2,
                            color=color, lw=1.8, label=labels[name])
    ax.set_xlabel(r"$v_\perp/v_A$")
    ax.set_ylabel(r"$f(v_\perp)$  [per $v_A^2$ of the $\perp$ plane]")
    ax.set_title(r"Perpendicular VDF conditioned on local $|B|$")
    ax.legend(framealpha=0.9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
              frameon=False, fontsize=10)

    # (f) numerical summary
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    lines = [f"{PROFILE_LABEL}", f"step {step}   " +
             rf"$t\Omega_{{ci}} = {toci:.1f}$", ""]
    thr = groups.get("thresholds", {})
    if thr:
        lines.append(rf"cut: percentile {thr['percentile']:.0f} / "
                     rf"{100 - thr['percentile']:.0f}")
        lines.append(rf"$|B|_{{\rm hole}} \leq {thr['b_lo_over_B0']:.3f}\,B_0$")
        lines.append(rf"$|B|_{{\rm peak}} \geq {thr['b_hi_over_B0']:.3f}\,B_0$")
        lines.append("")
    for name in ("hole", "ambient", "peak", "all"):
        g = groups.get(name)
        if not g:
            continue
        err = g["A"] * anisotropy_noise_floor(g["count"])
        kap = g.get("kappa_eff", float("nan"))
        kap_txt = (r"$\kappa$=inf" if np.isinf(kap)
                   else rf"$\kappa$={kap:.2f}" if np.isfinite(kap) else "")
        lines.append(
            rf"{labels.get(name, name):<18s} A={g['A']:.4f}$\pm${err:.4f}   "
            rf"$A_z$={g['A_global_z']:.4f}   {kap_txt}   N={g['count']:,}")

    # The magnetic-hole question: A inside the hole vs at the peak, measured
    # against the sampling noise of both populations.
    hole, peak = groups.get("hole"), groups.get("peak")
    if hole and peak:
        diff = hole["A"] - peak["A"]
        err = np.sqrt((hole["A"] * anisotropy_noise_floor(hole["count"]))**2 +
                      (peak["A"] * anisotropy_noise_floor(peak["count"]))**2)
        nsig = diff / err if err > 0 else np.nan
        verdict = ("SIGNIFICANT" if abs(nsig) >= 3 else "consistent with noise")
        lines += ["", rf"$A_{{\rm hole}} - A_{{\rm peak}}$ = {diff:+.4f} "
                      rf"$\pm$ {err:.4f}",
                  rf"   = {nsig:+.1f}$\sigma$  ->  {verdict}"]
    ax.text(0.02, 0.97, "\n".join(lines), transform=ax.transAxes,
            va="top", ha="left", fontsize=12, family="monospace")

    fig.suptitle(
        rf"Spatially resolved VDF — {PROFILE_LABEL}, step {step}, "
        rf"$t\Omega_{{ci}} = {toci:.1f}$", y=0.98)
    out = outdir / f"{prefix}vdf_spatial_step{step:09d}.png"
    ps.save(fig, out)
    plt.close(fig)
    return out


# ── Salidas tabulares ────────────────────────────────────────────────────────

def write_macrocell_csv(mac, window, step, outdir, prefix) -> Path:
    out = outdir / f"{prefix}vdf_macrocells_step{step:09d}.csv"
    dy = DOMAIN_DI_Y / N_GRID_Y
    dz = DOMAIN_DI_Z / N_GRID_Z
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "omega_ci_t", "block_z", "block_y", "z_center_di",
                    "y_center_di", "T_parallel", "T_perp", "A", "count"])
        n = mac["nblocks"]
        for jz in range(n):
            zc = 0.5 * (mac["edges_z"][jz] + mac["edges_z"][jz + 1]) * dz
            for jy in range(n):
                yc = 0.5 * (mac["edges_y"][jy] + mac["edges_y"][jy + 1]) * dy
                w.writerow([step, f"{step_to_omegaci(step):.6f}", jz, jy,
                            f"{zc:.4f}", f"{yc:.4f}",
                            f"{mac['T_parallel'][jz, jy]:.8g}",
                            f"{mac['T_perp'][jz, jy]:.8g}",
                            f"{mac['A'][jz, jy]:.6g}",
                            int(mac["count"][jz, jy])])
    return out


def summary_rows(groups: dict, mac: dict, step: int) -> list[dict]:
    thr = groups.get("thresholds", {})
    hole, peak = groups.get("hole"), groups.get("peak")
    if hole and peak:
        diff = hole["A"] - peak["A"]
        diff_err = np.sqrt(
            (hole["A"] * anisotropy_noise_floor(hole["count"]))**2 +
            (peak["A"] * anisotropy_noise_floor(peak["count"]))**2)
        diff_sigma = diff / diff_err if diff_err > 0 else float("nan")
    else:
        diff = diff_err = diff_sigma = float("nan")

    finite = mac["count"][mac["count"] > 0]
    typical_n = int(np.median(finite)) if finite.size else 0
    mac_noise = (float(np.nanmedian(mac["A"])) *
                 anisotropy_noise_floor(typical_n)) if typical_n else float("nan")

    # Spatial-mixture control of the window tail: only the whole-window
    # population averages the macro-cells that the map resolves.
    whole = groups.get("all") or {}
    mixture = mixture_tail_budget(mac["T_parallel"], mac["T_perp"], mac["count"],
                                  whole.get("kappa_eff", float("nan")),
                                  whole.get("T_parallel", float("nan")),
                                  whole.get("T_perp", float("nan")),
                                  kappa_upper=whole.get("kappa_eff", np.nan) + 2 * whole.get("kappa_err", np.inf)
                                  ) if whole else {}
    mixture_keys = ("kappa_mixture", "mixture_fraction_of_tail", "mixture_verdict")

    rows = []
    for name in ("hole", "ambient", "peak", "all"):
        g = groups.get(name)
        if not g:
            continue
        rows.append({
            "step": step,
            "omega_ci_t": step_to_omegaci(step),
            "population": name,
            "b_mean_over_B0": g["b_mean_over_B0"],
            "T_parallel": g["T_parallel"],
            "T_perp": g["T_perp"],
            "A_local_b": g["A"],
            "A_local_b_error": g["A"] * anisotropy_noise_floor(g["count"]),
            "A_global_z": g["A_global_z"],
            "kappa_eff": g.get("kappa_eff", float("nan")),
            "kappa_eff_error": g.get("kappa_err", float("nan")),
            "inv_kappa_signed": g.get("inv_kappa_signed", float("nan")),
            "inv_kappa_signed_error": g.get("inv_kappa_signed_err", float("nan")),
            "count": g["count"],
            "b_lo_over_B0": thr.get("b_lo_over_B0", float("nan")),
            "b_hi_over_B0": thr.get("b_hi_over_B0", float("nan")),
            "A_hole_minus_peak": diff,
            "A_hole_minus_peak_error": diff_err,
            "A_hole_minus_peak_sigma": diff_sigma,
            "A_macrocell_median": float(np.nanmedian(mac["A"])),
            "A_macrocell_std": float(np.nanstd(mac["A"])),
            "A_macrocell_noise": mac_noise,
            "A_macrocell_p10": float(np.nanpercentile(mac["A"], 10)),
            "A_macrocell_p90": float(np.nanpercentile(mac["A"], 90)),
            **{k: (mixture.get(k, float("nan")) if name == "all" else float("nan"))
               for k in mixture_keys},
        })
    return rows


# ── Kappa at every particle snapshot (no figures) ────────────────────────────

#: Bins of the standardised velocity u = (v - <v>)/sigma of the shape series.
SHAPE_EDGES = np.linspace(-6.0, 6.0, 97)


def standardised_histogram(v: np.ndarray, w: np.ndarray, edges: np.ndarray = SHAPE_EDGES):
    """Density per unit u of u = (v - <v>)/sigma, the raw counts, and sigma.

    Measured in its own standard deviation, a distribution is compared by
    shape alone: heating and the relaxation of the anisotropy change sigma,
    not the density of u.
    """
    mean = np.average(v, weights=w)
    sigma = float(np.sqrt(np.average((v - mean) ** 2, weights=w)))
    u = (v - mean) / sigma
    density, _ = np.histogram(u, bins=edges, weights=w)
    counts, _ = np.histogram(u, bins=edges)
    return density / (np.sum(w) * np.diff(edges)), counts, sigma


def kappa_time_series(series: dict, fields: dict, lo, hi, args) -> tuple[list[dict], list[dict], dict]:
    """kappa_eff of the window, of the hole / ambient / peak populations and per b bin
    at every prt snapshot.

    The figures of main() are thinned to --max-snapshots; kappa_dynamics.py
    follows the index against the fluctuation energy and needs it at the
    cadence of the particle output. Without figures and bootstrap (the error is
    the influence-function one, kappa_eff._K_standard_error) a snapshot costs
    one read.
    """
    field_steps = np.array(sorted(fields))
    steps = sorted(series)
    if args.series_max_snapshots and len(steps) > args.series_max_snapshots:
        pick = np.linspace(0, len(steps) - 1, args.series_max_snapshots)
        steps = [steps[i] for i in dict.fromkeys(pick.round().astype(int))]
    b_edges = np.linspace(args.b_min, args.b_max, args.b_bins + 1)
    rows, b_rows = [], []
    shape = {key: [] for key in ("t", "par_density", "par_counts", "par_sigma_vA",
                                 "perp_density", "perp_counts", "perp_sigma_vA")}
    for step in steps:
        near = int(field_steps[np.argmin(np.abs(field_steps - step))])
        if abs(near - step) > args.max_step_mismatch:
            continue
        part = load_particles(series[step], args.species, args.max_particles)
        bfield = load_b_field(fields[near])
        vel = local_frame_velocities(part, bfield)
        groups = condition_on_field(part, vel, lo, hi, args.percentile,
                                    s_max=args.s_max, n_boot=0)
        toci = step_to_omegaci(step)
        whole = groups.get("all")
        if whole:
            # Shape of f(v_par) and of the pooled perpendicular components in
            # units of their own sigma (kappa_dynamics.plot_shape_evolution).
            idx, w = whole["idx"], part["w"][whole["idx"]]
            d, c, sig = standardised_histogram(vel["v_par"][idx], w)
            dp, cp, sigp = standardised_histogram(
                np.concatenate([vel["v_perp1"][idx], vel["v_perp2"][idx]]), np.concatenate([w, w]))
            for key, value in (("t", toci), ("par_density", d), ("par_counts", c),
                               ("par_sigma_vA", sig / VA), ("perp_density", dp),
                               ("perp_counts", cp), ("perp_sigma_vA", sigp / VA)):
                shape[key].append(value)
        for name in ("all", "hole", "ambient", "peak"):
            g = groups.get(name)
            if not g:
                continue
            rows.append({"step": step, "omega_ci_t": toci, "population": name,
                         "count": g["count"], "b_mean_over_B0": g["b_mean_over_B0"],
                         "A_local_b": g["A"], "T_parallel": g["T_parallel"],
                         "T_perp": g["T_perp"], "kappa_eff": g["kappa_eff"],
                         "inv_kappa_signed": g["inv_kappa_signed"],
                         "inv_kappa_signed_error": g["inv_kappa_signed_err"],
                         "inv_kappa_moya": g["inv_kappa_moya"],
                         "inv_kappa_moya_error": g["inv_kappa_moya_err"],
                         "moya_R": g["moya_R"],
                         # model-free tail content of v_par (local field): a
                         # kappa tail raises it, a flattened core lowers it
                         "tail_fraction_par_3sigma": _tail_fraction(vel["v_par"][g["idx"]],
                                                                    part["w"][g["idx"]])})
        trap = trapping_classification(part, vel, bfield, lo, hi, args.b_ref_percentile)
        for r in bin_by_b(part, trap, b_edges, args.s_max, n_boot=0):
            if r["count"]:
                b_rows.append({"step": step, "omega_ci_t": toci,
                               "b_ref_over_B0": trap["b_ref_over_B0"],
                               **{k: r[k] for k in ("b_center", "b_mean", "count", "A",
                                                    "trapped_fraction", "kappa_eff",
                                                    "inv_kappa_signed", "inv_kappa_signed_err")}})
        print(f"  kappa series: step {step:>9}  t Omega_ci = {toci:6.1f}  "
              f"1/kappa = {groups.get('all', {}).get('inv_kappa_signed', float('nan')):+.4f}")
    return rows, b_rows, {k: np.asarray(v) for k, v in shape.items()}


def _tail_fraction(v: np.ndarray, w: np.ndarray, nsigma: float = 3.0) -> float:
    """Weighted fraction beyond nsigma measured standard deviations (0.27 % for a Gaussian)."""
    if v.size < 100 or np.sum(w) <= 0:
        return float("nan")
    mean = np.average(v, weights=w)
    sigma = np.sqrt(np.average((v - mean) ** 2, weights=w))
    return float(np.sum(w[np.abs(v - mean) > nsigma * sigma]) / np.sum(w))


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ── Driver ───────────────────────────────────────────────────────────────────

def describe_window(lo, hi) -> dict:
    ny, nz = int(hi[1] - lo[1]), int(hi[2] - lo[2])
    dy = DOMAIN_DI_Y / N_GRID_Y
    dz = DOMAIN_DI_Z / N_GRID_Z
    return {
        "cells_y": [int(lo[1]), int(hi[1])],
        "cells_z": [int(lo[2]), int(hi[2])],
        "n_cells_y": ny, "n_cells_z": nz,
        "y_di": [lo[1] * dy, hi[1] * dy],
        "z_di": [lo[2] * dz, hi[2] * dz],
        "size_di": [ny * dy, nz * dz],
        "fraction_of_area": (ny / N_GRID_Y) * (nz / N_GRID_Z),
    }


def main() -> int:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    outputs = PICDataReader.discover_outputs(args.data_dir)
    fields = outputs["fields"]
    particles = outputs["particles"]
    if not fields or not particles:
        print(f"ERROR: missing pfd.* or prt_*.* in {args.data_dir}")
        return 1
    series = next(iter(particles.values()))

    prt_steps = sorted(series)
    if args.steps:
        prt_steps = [s for s in args.steps if s in series]
        missing = sorted(set(args.steps) - set(series))
        if missing:
            print(f"[WARN] steps with no prt file: {missing}")
    elif args.max_snapshots and len(prt_steps) > args.max_snapshots:
        pick = np.linspace(0, len(prt_steps) - 1, args.max_snapshots)
        prt_steps = [prt_steps[i] for i in dict.fromkeys(pick.round().astype(int))]
    if not prt_steps:
        print("ERROR: no step selected.")
        return 1

    field_steps = np.array(sorted(fields))
    lo, hi = PICDataReader.read_prt_window(series[prt_steps[0]])
    window = describe_window(lo, hi)

    print(f"Profile:         {PROFILE_LABEL}")
    print(f"prt window:      cells Y [{window['cells_y'][0]}, {window['cells_y'][1]}), "
          f"Z [{window['cells_z'][0]}, {window['cells_z'][1]})")
    print(f"                 {window['size_di'][0]:.2f} x {window['size_di'][1]:.2f} d_i "
          f"({100 * window['fraction_of_area']:.1f} % of the area)")
    print(f"Macro-cells:     {args.macrocells} x {args.macrocells}")
    print(f"Steps:           {len(prt_steps)}")

    b_edges = np.linspace(args.b_min, args.b_max, args.b_bins + 1)
    all_rows: list[dict] = []
    b_rows_by_step: dict[int, list[dict]] = {}
    b_ref_info: dict = {}
    for step in prt_steps:
        # the field snapshot closest to the particle one
        near = int(field_steps[np.argmin(np.abs(field_steps - step))])
        if abs(near - step) > args.max_step_mismatch:
            print(f"[WARN] step {step}: closest field at {near}, "
                  f"offset {abs(near - step)} > {args.max_step_mismatch}; skipped.")
            continue

        part = load_particles(series[step], args.species, args.max_particles)
        bfield = load_b_field(fields[near])
        vel = local_frame_velocities(part, bfield)
        mac = macrocell_map(part, vel, lo, hi, args.macrocells)
        groups = condition_on_field(part, vel, lo, hi, args.percentile,
                                    s_max=args.s_max, n_boot=args.kappa_boot)
        profiles = vdf_profiles(part, vel, groups)

        trap = trapping_classification(part, vel, bfield, lo, hi,
                                       args.b_ref_percentile)
        b_rows = bin_by_b(part, trap, b_edges, args.s_max, args.kappa_boot)
        b_rows_by_step[step] = b_rows
        b_ref_info = {"b_ref_over_B0": trap["b_ref_over_B0"],
                      "percentile": args.b_ref_percentile}
        write_b_profile_csv(b_rows, step, outdir, args.prefix)

        vdf2d = vdf2d_by_group(part, trap, groups, nbins=args.vdf2d_bins,
                               min_counts=args.vdf2d_min_counts)
        plot_vdf2d_trapping(vdf2d, b_ref_info, step, outdir, args.prefix)

        png = plot_overview(bfield, mac, window, groups, profiles, step,
                            outdir, args.prefix)
        csv_path = write_macrocell_csv(mac, window, step, outdir, args.prefix)
        all_rows.extend(summary_rows(groups, mac, step))

        hole = groups.get("hole", {})
        peak = groups.get("peak", {})
        if hole and peak and all_rows:
            sigma = all_rows[-1]["A_hole_minus_peak_sigma"]
            print(f"  step {step:>9} (field {near}): "
                  f"A_hole={hole['A']:.4f}  A_peak={peak['A']:.4f}  "
                  f"diff={sigma:+.1f}sigma  -> {png.name}")
        else:
            print(f"  step {step:>9} (field {near}): {png.name}  |  {csv_path.name}")

    if b_rows_by_step:
        agg = aggregate_b_rows(b_rows_by_step)
        if agg:
            write_b_profile_csv(agg, None, outdir, args.prefix)
            png = plot_b_profiles(agg, b_rows_by_step, b_ref_info, outdir,
                                  args.prefix)
            if png:
                print(f"b profiles:      {png}")

    if all_rows:
        summary = outdir / f"{args.prefix}vdf_hole_vs_peak_summary.csv"
        with open(summary, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Summary: {summary}")

    if args.kappa_series:
        k_rows, kb_rows, shape = kappa_time_series(series, fields, lo, hi, args)
        _write_rows(outdir / f"{args.prefix}vdf_kappa_series.csv", k_rows)
        _write_rows(outdir / f"{args.prefix}vdf_kappa_b_series.csv", kb_rows)
        if shape["t"].size:
            np.savez_compressed(outdir / f"{args.prefix}vdf_shape_series.npz",
                                edges=SHAPE_EDGES, species=args.species, **shape)
        print(f"Kappa series:    {len({r['step'] for r in k_rows})} snapshots")

    meta = outdir / f"{args.prefix}vdf_spatial_metadata.json"
    with open(meta, "w") as fh:
        json.dump({"profile": PROFILE_LABEL, "species": args.species,
                   "prt_window": window, "macrocells": args.macrocells,
                   "percentile": args.percentile,
                   "b_bins": args.b_bins, "b_range": [args.b_min, args.b_max],
                   "b_ref_percentile": args.b_ref_percentile,
                   "b_ref_over_B0": b_ref_info.get("b_ref_over_B0"),
                   "kappa_s_max": args.s_max, "kappa_boot": args.kappa_boot,
                   "vdf2d_bins": args.vdf2d_bins,
                   "vdf2d_min_counts": args.vdf2d_min_counts,
                   "steps": [int(s) for s in prt_steps]}, fh, indent=2)
    return 0


def parse_args():
    p = argparse.ArgumentParser(
        description="Spatially resolved VDF inside the prt window.")
    p.add_argument("--data-dir", default="../build/src")
    p.add_argument("--outdir", default="vdf_spatial_plots")
    p.add_argument("--prefix", default="")
    p.add_argument("--species", choices=["ion", "electron"], default="ion")
    p.add_argument("--steps", nargs="*", type=int)
    # 24 snapshots (every ~6.6 Omega_ci^-1 over 158): the local-field kappa_eff
    # is the one the paper quotes (the global-B0 fit of kappa_evolution.py
    # misreads the saturated state), and 6 points could not place the tail
    # erosion relative to the linear phase.
    p.add_argument("--max-snapshots", type=int, default=24)
    p.add_argument("--macrocells", type=int, default=8,
                   help="number of blocks per axis inside the prt window")
    p.add_argument("--percentile", type=float, default=15.0,
                   help="|B| percentile that defines hole and peak")
    p.add_argument("--max-particles", type=int, default=4_000_000)
    p.add_argument("--max-step-mismatch", type=int, default=3000,
                   help="largest allowed offset between the prt and field snapshots")
    p.add_argument("--b-bins", type=int, default=10,
                   help="number of bins in b = |B|/B_ref")
    p.add_argument("--b-min", type=float, default=0.60,
                   help="lower edge of the b binning")
    p.add_argument("--b-max", type=float, default=1.05,
                   help="upper edge of the b binning")
    p.add_argument("--b-ref-percentile", type=float, default=98.0,
                   help="|B| percentile over the window that defines B_ref "
                        "(the 'peak' field trapped particles bounce against)")
    p.add_argument("--s-max", type=float, default=ke.DEFAULT_S_MAX,
                   help="truncation radius of the kappa_eff estimator "
                        "(whitened units)")
    p.add_argument("--kappa-boot", type=int, default=24,
                   help="bootstrap replicas for the kappa_eff error "
                        "(0 = influence-function error only)")
    p.add_argument("--kappa-series", action=argparse.BooleanOptionalAction, default=True,
                   help="also write kappa_eff at every prt snapshot (vdf_kappa_series.csv, "
                        "vdf_kappa_b_series.csv; no figures) for kappa_dynamics.py")
    p.add_argument("--series-max-snapshots", type=int, default=0,
                   help="thin the kappa series to this many snapshots (0 = all)")
    p.add_argument("--vdf2d-bins", type=int, default=90,
                   help="bins per axis of the 2D VDF (v_par, v_perp)")
    p.add_argument("--vdf2d-min-counts", type=int, default=8,
                   help="minimum raw particles per 2D-VDF bin; below this the "
                        "bin is masked as shot noise")
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
