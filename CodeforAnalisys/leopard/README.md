# LEOPARD drivers: mirror versus ion-cyclotron growth

These scripts run [LEOPARD](https://github.com/pastfalk/LEOPARD) (Astfalk & Jenko 2017,
commit `08c3a6f`) on the plasma of the mirror moderate runs. LEOPARD solves the full linear
Vlasov–Maxwell dispersion relation at any propagation angle, which `linear_theory.py` (parallel
only) cannot. They answer one question: does the oblique mirror mode compete with the parallel
ion-cyclotron (IC) wave that actually grows in the runs?

## Build

```bash
git clone https://github.com/pastfalk/LEOPARD ~/opt/LEOPARD_nt
cd ~/opt/LEOPARD_nt
# in makefile: options = -fdefault-real-8 -O2 -g -fcheck=bounds   (no -ffpe-trap)
make
```

With the default floating-point traps the oblique runs die with SIGILL. Point `LEOPARD_EXE` at
the executable if it is not in `~/opt/LEOPARD_nt/dsolve`.

## Scripts

| Script | What it does |
|---|---|
| `lp.py` | Writes `input.dat`, runs `dsolve` in a temporary directory, returns rows (k, ω_r, γ). Fixes v_A/c = 1/176.8 and m_i/m_e = 200. |
| `mkdist.py` | Writes the ion distribution file for LEOPARD's arbitrary-distribution mode, bi-Maxwellian or bi-κ with the PSC second-moment convention. Running it writes the three initial states. |
| `validate.py` | Parallel IC check against `linear_theory.py`. |
| `grid.py` | Largest non-propagating (mirror) γ on a (k, θ) grid. Several Muller seeds per point, because a single continuation jumps between branches when γ is small. |
| `box_modes.py` | Mirror γ at the wavevectors that fit in the 20 d_i box, k = 0.314 √(n² + m²), θ = atan(m/n). |

Examples:

```bash
python validate.py
python mkdist.py                                     # dist_{max,k5,k3}_init.dat
python grid.py --bpar 5 --A 2 --bpe 1 --Ae 1         # bi-Maxwellian ions
python grid.py --bpar 5 --A 2 --bpe 1 --Ae 1 --distr dist_k5_init.dat
python box_modes.py 5 2 1 1 init_max
python box_modes.py 5.589 1.298 7.889 0.974 final_max  # measured final state
```

A root counts as mirror when |ω_r| < 10⁻³ Ω_ci and γ > 10⁻⁴ Ω_ci.

## Results (2026-12-11)

Validation: the parallel IC at k d_i = 0.314 gives γ = 0.1238 (bi-Maxwellian, mode 0) and
0.1235 / 0.1193 / 0.1130 (bi-Maxwellian / κ₀ = 5 / κ₀ = 3 from distribution files), the values
of `linear_theory.py`.

| γ / Ω_ci | bi-Max | κ₀ = 5 | κ₀ = 3 |
|---|---|---|---|
| IC, parallel, k d_i = 0.314 | 0.124 | 0.119 | 0.113 |
| Mirror, initial state, unrestricted maximum (θ ≈ 55°, k d_i ≈ 0.35) | 0.084 | 0.076 | 0.067 |
| Mirror, initial state, box mode (1,1) (θ = 45°, k d_i = 0.444) | 0.052 | 0.047 | 0.036 |
| Mirror, measured final state | ≤ 0.003 | ≈ 0.005–0.006 | ≈ 0.005–0.008 |

- Mode (1,1) is the only unstable box mode; all others are stable.
- Along the measured bi-Maxwellian history, γ of mode (1,1) falls 0.052 (t Ω_ci = 0) → 0.046 (30)
  → 0.036 (50) → 0.020 (60) and is stable by t Ω_ci ≈ 70, once A_i falls below about 1.75.
- In the final states the remaining mirror growth sits at k d_i ≤ 0.35 and θ = 55–85°. At those
  angles the box only holds k d_i ≥ 0.74, where the mirror is stable.

The mirror is linearly unstable at the start but grows 2.4–3 times slower than the IC wave in
this box (about 1.5 times slower without the box restriction), and it is stabilized as the IC
wave relaxes A_i. A larger box would admit the faster mirror modes.
