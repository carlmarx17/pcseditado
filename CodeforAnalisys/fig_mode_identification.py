"""Mode-identification figure of the ion-cyclotron article (beta_par_i = 5, A_i = 2).

(a) real frequency of the parallel ion-cyclotron branch (LEOPARD) and the frequency measured
    in the PIC runs at the dominant box mode k_par d_i = 0.314;
(b) growth rate of the parallel ion-cyclotron branch and of the mirror branch at 45 deg
    (LEOPARD), with the PIC growth rates of the ion-cyclotron mode (1,0) and of the
    compressive mode (1,1).

The PIC frequency comes from a linear fit to the unwrapped phase of the mode over the whole
fit window (dispersion_modes.py), so it is not limited to the FFT bin 2 pi / T; no FFT-bin
bar is drawn.

Inputs: LEOPARD curves from leopard/mode_id_curves.py and the per-run analysis outputs
(04_spectra).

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

RUNS = (  # tag, label, colour, run folder
    ("max", "Bi-Maxwellian", "#0072B2",
     "psc_mirror_bimaxwellian_moderate_11596993/mirror_bimaxwellian_moderate"),
    ("k5", r"$\kappa_0 = 5$", "#D55E00",
     "psc_mirror_bikappa5_moderate_12063822/mirror_bikappa5_moderate"),
    ("k3", r"$\kappa_0 = 3$", "#009E73",
     "psc_mirror_bikappa3_moderate_11618877/mirror_bikappa3_moderate"),
)
K1 = 2 * np.pi / 20.0                      # box fundamental, d_i^-1


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def pic_ic_mode(run_dir):
    r = rows(os.path.join(run_dir, "04_spectra", "dispersion_modes_yz_total.csv"))[0]
    return float(r["k_d_i"]), abs(float(r["omega_over_omega_ci"])), float(r["gamma_over_omega_ci"])


def pic_mode11_gamma(run_dir):
    for r in rows(os.path.join(run_dir, "04_spectra", "growth_rate_map_yz_parallel.csv")):
        if (abs(float(r["kpar_di"]) - K1) < 1e-4 and abs(float(r["kperp_di"]) - K1) < 1e-4
                and r["growth_fit_ok"] == "1"):
            return float(r["gamma_oci"])
    return np.nan


def main(runs_dir, npz, outdir):
    ps.apply()
    lp = np.load(npz)
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.9))
    ax_w, ax_g = axs

    for tag, label, col, run in RUNS:
        rd = os.path.join(runs_dir, run)
        ic = lp[f"ic_{tag}"]
        mi = lp[f"mirror45_{tag}"]
        k, w, g = pic_ic_mode(rd)
        g11 = pic_mode11_gamma(rd)

        # (a) real frequency
        ax_w.plot(ic[:, 0], ic[:, 1], color=col, lw=1.6, label=label)
        dx = {"max": -0.012, "k5": 0.0, "k3": 0.012}[tag]
        ax_w.plot(k + dx, w, "o", color=col, ms=6, mec="k", mew=0.6)

        # (b) growth rates
        ax_g.plot(ic[:, 0], ic[:, 2], color=col, lw=1.6)
        # mirror branch up to its first stable point (beyond it the root finder jumps branches)
        stable = np.where(mi[:, 2] < 1e-3)[0]
        n_ok = stable[0] if len(stable) else len(mi)
        ax_g.plot(mi[:n_ok, 0], mi[:n_ok, 2], color=col, lw=1.4, ls="--")
        ax_g.plot(k + dx, g, "o", color=col, ms=6, mec="k", mew=0.6)
        if np.isfinite(g11):
            ax_g.plot(np.sqrt(2) * K1 + dx, g11, "s", color=col, ms=6, mec="k", mew=0.6)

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
    for ax in axs.flat:
        ps.style_axes(ax)

    from matplotlib.lines import Line2D
    style = [
        Line2D([], [], color=c, lw=1.8, label=l) for _, l, c, _ in RUNS
    ] + [
        Line2D([], [], color=ps.TEXT_CLR, lw=1.6, label=r"ion-cyclotron, $\theta = 0^\circ$ (theory)"),
        Line2D([], [], color=ps.TEXT_CLR, lw=1.4, ls="--", label=r"mirror, $\theta = 45^\circ$ (theory)"),
        Line2D([], [], color=ps.TEXT_CLR, marker="o", ls="", label="PIC, mode (1,0)"),
        Line2D([], [], color=ps.TEXT_CLR, marker="s", ls="", label="PIC, mode (1,1)"),
    ]
    fig.legend(handles=style, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.12), fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(outdir, exist_ok=True)
    ps.save(fig, os.path.join(outdir, "fig_mode_identification.png"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
