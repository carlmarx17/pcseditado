"""Mode-identification figure of the ion-cyclotron article (beta_par_i = 5, A_i = 2).

(a) real frequency of the parallel ion-cyclotron branch (LEOPARD) and the frequency measured
    in the PIC runs at the dominant box mode k_par d_i = 0.314;
(b) growth rate of the parallel ion-cyclotron branch and of the mirror branch at 45 deg
    (LEOPARD), with the PIC growth rates of the ion-cyclotron mode (1,0) and of the
    compressive mode (1,1);
(c) transverse and compressive rms fluctuations of the runs and of the stable isotropic
    controls;
(d) compressive amplitude |delta|B|| of box mode (1,1) in the runs.

Inputs: LEOPARD curves from leopard/mode_id_curves.py and the per-run analysis outputs
(04_spectra, 07_structures, 09_physical_diagnostics).

Usage: python fig_mode_identification.py RUNS_DIR LEOPARD_NPZ OUTDIR
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as ps

RUNS = (  # tag, label, colour, run folder, control folder (or None)
    ("max", "Bi-Maxwellian", "#0072B2",
     "psc_mirror_bimaxwellian_moderate_11596993/mirror_bimaxwellian_moderate",
     "psc_mirror_bimaxwellian_isotropic_12075007/mirror_bimaxwellian_isotropic"),
    ("k5", r"$\kappa_0 = 5$", "#D55E00",
     "psc_mirror_bikappa5_moderate_12063822/mirror_bikappa5_moderate",
     "psc_mirror_bikappa5_isotropic_12075008/mirror_bikappa5_isotropic"),
    ("k3", r"$\kappa_0 = 3$", "#009E73",
     "psc_mirror_bikappa3_moderate_11618877/mirror_bikappa3_moderate", None),
)
K1 = 2 * np.pi / 20.0                      # box fundamental, d_i^-1
NOISE_SETTLING_TRANSITS = 2.0              # as psc_units.noise_settling_time


def settle_time(k_di, beta_par, a_i):
    """Quiet-start noise build-up time of a mode (psc_units.noise_settling_time), per run."""
    vth = np.sqrt(beta_par * max(1.0, a_i) / 2.0)
    return NOISE_SETTLING_TRANSITS / (k_di * vth)


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def pic_ic_mode(run_dir):
    r = rows(os.path.join(run_dir, "04_spectra", "dispersion_modes_yz_total.csv"))[0]
    return (float(r["k_d_i"]), abs(float(r["omega_over_omega_ci"])),
            float(r["omega_resolution_over_omega_ci"]), float(r["gamma_over_omega_ci"]))


def pic_mode11_gamma(run_dir):
    for r in rows(os.path.join(run_dir, "04_spectra", "growth_rate_map_yz_parallel.csv")):
        if (abs(float(r["kpar_di"]) - K1) < 1e-4 and abs(float(r["kperp_di"]) - K1) < 1e-4
                and r["growth_fit_ok"] == "1"):
            return float(r["gamma_oci"])
    return np.nan


def fluctuations(run_dir):
    d = rows(os.path.join(run_dir, "09_physical_diagnostics", "field_fluctuation_table.csv"))
    t = np.array([float(r["omega_ci_t"]) for r in d])
    perp = np.array([float(r["prt_delta_B_perp_rms_over_B0"]) for r in d])
    par = np.array([float(r["prt_delta_B_parallel_rms_over_B0"]) for r in d])
    return t, perp, par


def mode11_amplitude(run_dir):
    d = rows(os.path.join(run_dir, "07_structures", "attribution_modes.csv"))
    acc = {}
    for r in d:
        if int(r["n_parallel"]) == 1 and abs(int(r["n_perp_signed"])) == 1:
            t = float(r["omega_ci_t"])
            a2 = float(r["B_over_B0_re"]) ** 2 + float(r["B_over_B0_im"]) ** 2
            acc[t] = acc.get(t, 0.0) + a2
    t = np.array(sorted(acc))
    return t, np.sqrt([acc[x] for x in t])


def main(runs_dir, npz, outdir):
    ps.apply()
    lp = np.load(npz)
    fig, axs = plt.subplots(2, 2, figsize=(10.0, 7.6))
    (ax_w, ax_g), (ax_f, ax_m) = axs

    for tag, label, col, run, ctrl in RUNS:
        rd = os.path.join(runs_dir, run)
        ic = lp[f"ic_{tag}"]
        mi = lp[f"mirror45_{tag}"]
        k, w, dw, g = pic_ic_mode(rd)
        g11 = pic_mode11_gamma(rd)

        # (a) real frequency
        ax_w.plot(ic[:, 0], ic[:, 1], color=col, lw=1.6, label=label)
        dx = {"max": -0.012, "k5": 0.0, "k3": 0.012}[tag]
        ax_w.errorbar(k + dx, w, yerr=dw / 2, fmt="o", color=col, ms=6, capsize=2.5, elinewidth=0.9,
                      mec="k", mew=0.6)

        # (b) growth rates
        ax_g.plot(ic[:, 0], ic[:, 2], color=col, lw=1.6)
        # mirror branch up to its first stable point (beyond it the root finder jumps branches)
        stable = np.where(mi[:, 2] < 1e-3)[0]
        n_ok = stable[0] if len(stable) else len(mi)
        ax_g.plot(mi[:n_ok, 0], mi[:n_ok, 2], color=col, lw=1.4, ls="--")
        ax_g.plot(k + dx, g, "o", color=col, ms=6, mec="k", mew=0.6)
        if np.isfinite(g11):
            ax_g.plot(np.sqrt(2) * K1 + dx, g11, "s", color=col, ms=6, mec="k", mew=0.6)

        # (c) rms fluctuations, runs and controls
        t, perp, par = fluctuations(rd)
        s = ps.measured_fluctuation(t, settle_time(K1, 5.0, 2.0))
        ax_f.semilogy(t[s], perp[s], color=col, lw=1.6)
        ax_f.semilogy(t[s], par[s], color=col, lw=1.2, ls="--")
        if ctrl:
            tc, pc, qc = fluctuations(os.path.join(runs_dir, ctrl))
            sc = ps.measured_fluctuation(tc, settle_time(K1, 25.0 / 3.0, 1.0))
            ax_f.semilogy(tc[sc], pc[sc], color=col, lw=1.0, alpha=0.45)
            ax_f.semilogy(tc[sc], qc[sc], color=col, lw=1.0, ls="--", alpha=0.45)

        # (d) compressive mode (1,1)
        tm, am = mode11_amplitude(rd)
        sm = ps.measured_fluctuation(tm, settle_time(np.sqrt(2) * K1, 5.0, 2.0))
        ax_m.semilogy(tm[sm], am[sm], color=col, lw=1.4)

    for x in (K1, 2 * K1):
        ax_w.axvline(x, color=ps.GRID_CLR, lw=0.9, ls=":")
        ax_g.axvline(x, color=ps.GRID_CLR, lw=0.9, ls=":")
    ax_g.axvline(np.sqrt(2) * K1, color=ps.MUTED_CLR, lw=0.9, ls="-.")
    ax_g.axhline(0, color=ps.MUTED_CLR, lw=0.8)
    ax_g.set_ylim(-0.01, 0.14)
    ax_g.set_xlim(0.1, 0.8)
    ax_w.set_xlim(0.1, 0.8)

    ax_w.set_xlabel(r"$k\,d_i$")
    ax_w.set_ylabel(r"$\omega_r/\Omega_{ci}$")
    ax_w.set_title("(a)", loc="left")
    ax_g.set_xlabel(r"$k\,d_i$")
    ax_g.set_ylabel(r"$\gamma/\Omega_{ci}$")
    ax_g.set_title("(b)", loc="left")
    ax_f.set_xlabel(r"$t\,\Omega_{ci}$")
    ax_f.set_ylabel(r"$\delta B_{\rm rms}/B_0$")
    ax_f.set_title("(c)", loc="left")
    ax_m.set_xlabel(r"$t\,\Omega_{ci}$")
    ax_m.set_ylabel(r"$|\delta|B||_{(1,\pm1)}/B_0$")
    ax_m.set_title("(d)", loc="left")
    for ax in axs.flat:
        ps.style_axes(ax)
    ps.plain_log_axis(ax_f, "y")
    ps.plain_log_axis(ax_m, "y")

    from matplotlib.lines import Line2D
    style = [
        Line2D([], [], color=c, lw=1.8, label=l) for _, l, c, _, _ in RUNS
    ] + [
        Line2D([], [], color=ps.TEXT_CLR, lw=1.6, label=r"(a,b) ion-cyclotron, $\theta = 0^\circ$, theory; (c) $\delta B_\perp$"),
        Line2D([], [], color=ps.TEXT_CLR, lw=1.4, ls="--", label=r"(b) mirror, $\theta = 45^\circ$, theory; (c) $\delta B_\parallel$"),
        Line2D([], [], color=ps.TEXT_CLR, lw=1.0, alpha=0.45, label="isotropic control"),
        Line2D([], [], color=ps.TEXT_CLR, marker="o", ls="", label="PIC, mode (1,0)"),
        Line2D([], [], color=ps.TEXT_CLR, marker="s", ls="", label="PIC, mode (1,1)"),
    ]
    fig.legend(handles=style, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.07), fontsize=9)
    ax_f.text(0.98, 0.03, r"quiet-start noise build-up ($t\,\Omega_{ci} \lesssim 3$) not shown",
              transform=ax_f.transAxes, ha="right", va="bottom", fontsize=7, color=ps.MUTED_CLR)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(outdir, exist_ok=True)
    ps.save(fig, os.path.join(outdir, "fig_mode_identification.png"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
