#!/usr/bin/env python3
"""Kappa of ions and electrons in the numerical-heating tests.

For every run directory it reads the particle snapshots (t Omega_ci = 0, 3.96
and 7.92), all particles of the output window, and measures per species

* ``total``: the 3-D index, from the whitened kurtosis cut at 6 sigma
  (kappa_eff.kappa_eff_from_velocities);
* ``par``: the index of the component along B0 (z), from the binned kurtosis
  cut at 6 sigma (kappa_kurtosis.directional_index);
* the temperature relative to t = 0 and the anisotropy T_perp/T_par.

The index is given as 1/kappa: 0.2 is the loaded kappa = 5, 0 a Maxwellian and
a negative value a distribution flatter than a Maxwellian. Like the loader, it
uses the momentum u = gamma v. The plasma of these tests is stable, so B0
stands for the local field and any change of kappa is numerical.

Usage (with numpy, scipy and h5py):
    python measure_kappa.py                       # $HOME/psc_runs/heating/test*_*
    python measure_kappa.py RUN_DIR [RUN_DIR ...] --csv kappa_tests.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "CodeforAnalisys"))
import kappa_eff as ke  # noqa: E402
import kappa_kurtosis as kk  # noqa: E402
from data_reader import PICDataReader  # noqa: E402

WPE_PER_OMEGA_CI = 2500.0  # (m_i/m_e) (wpe/Omega_ce) = 200 x 12.5
EDGES = np.linspace(-6.0, 6.0, 97)
FIELDS = ("run", "test", "step", "t_Omega_ci", "species", "n", "T_over_T0", "A",
          "inv_kappa_total", "err_total", "inv_kappa_par", "err_par")


def read_dt(run: Path) -> float:
    """Time step in wpe^-1: the one the code printed, else the expected one."""
    text = (run / "run_info.txt").read_text()
    for pattern in (r"^cfl = \S+ dt = (\S+)", r"^dt_expected=(\S+)"):
        if match := re.search(pattern, text, re.MULTILINE):
            return float(match.group(1))
    raise ValueError(f"no dt in {run / 'run_info.txt'}")


def measure(u_par, u_p1, u_p2, w) -> dict:
    """Indices and temperature (variance of u) of one species."""
    total = ke.kappa_eff_from_velocities(u_par, u_p1, u_p2, w)
    mean = np.average(u_par, weights=w)
    counts, _ = np.histogram((u_par - mean) / np.sqrt(total["var_par"]),
                             bins=EDGES, weights=w)
    n_eff = np.sum(w) ** 2 / np.sum(w * w) * np.sum(counts) / np.sum(w)
    par = kk.directional_index(counts / np.diff(EDGES), EDGES, n_eff)
    return {"n": u_par.size, "T": (total["var_par"] + 2 * total["var_perp"]) / 3,
            "A": total["var_perp"] / total["var_par"],
            "inv_kappa_total": total["inv_kappa_signed"],
            "err_total": total["inv_kappa_signed_err"],
            "inv_kappa_par": par["inv"], "err_par": par["err"]}


def analyse_run(run: Path, max_particles: int) -> list[dict]:
    dt = read_dt(run)
    test = re.sub(r"^test([A-Z]+)_.*", r"\1", run.name)
    rows, t0 = [], {}
    for path in sorted(run.glob("prt_*.h5")):
        step = int(path.name.split(".")[-2])
        try:
            q, _, ux, uy, uz, w = PICDataReader.read_particles_snapshot(
                str(path), max_particles)
        except (OSError, KeyError) as error:
            print(f"  skipped {path.name}: {error}", file=sys.stderr)
            continue
        for species, chosen in (("ion", q > 0), ("electron", q < 0)):
            row = measure(uz[chosen], ux[chosen], uy[chosen], w[chosen])
            temperature = row.pop("T")
            if step == 0:
                t0[species] = temperature
            rows.append({"run": run.name, "test": test, "step": step,
                         "t_Omega_ci": step * dt / WPE_PER_OMEGA_CI,
                         "species": species,
                         "T_over_T0": temperature / t0.get(species, np.nan), **row})
    return rows


def print_tables(rows: list[dict]) -> None:
    for species in ("ion", "electron"):
        print(f"\n{species}: 1/kappa (loaded 0.2000); d = change since t = 0")
        print(f"{'test':4} {'t':>5} {'N':>10} {'T/T0':>7} {'A':>6} "
              f"{'total':>16} {'d total':>16} {'par':>16} {'d par':>16}")
        for test in dict.fromkeys(row["run"] for row in rows):
            runs = [r for r in rows if r["run"] == test and r["species"] == species]
            first = next((r for r in runs if r["step"] == 0), None)
            for r in runs:
                cells = []
                for name in ("total", "par"):
                    value, err = r[f"inv_kappa_{name}"], r[f"err_{name}"]
                    cells.append(f"{value:8.4f}+-{err:.4f}")
                    if first is None or r is first:
                        cells.append(f"{'-':>16}")
                    else:
                        change = value - first[f"inv_kappa_{name}"]
                        cells.append(f"{change:+8.4f}+-{np.hypot(err, first[f'err_{name}']):.4f}")
                print(f"{r['test']:4} {r['t_Omega_ci']:5.2f} {r['n']:10d} "
                      f"{r['T_over_T0']:7.4f} {r['A']:6.3f} " + " ".join(cells))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path,
                        help="run directories (default: $HOME/psc_runs/heating/test*_*)")
    parser.add_argument("--csv", type=Path, default=Path("kappa_tests.csv"))
    parser.add_argument("--max-particles", type=int, default=10**9,
                        help="random subsample per snapshot, both species together")
    args = parser.parse_args()
    runs = args.runs or sorted((Path.home() / "psc_runs/heating").glob("test*_*"))
    rows = []
    for run in runs:
        print(f"reading {run} ...", file=sys.stderr, flush=True)
        rows += analyse_run(run, args.max_particles)
    if not rows:
        print("no particle snapshots found", file=sys.stderr)
        return 1
    print_tables(rows)
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwritten: {args.csv.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
