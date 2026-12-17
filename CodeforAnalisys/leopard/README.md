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

`mode_id_curves.py` writes the ion-cyclotron and 45° mirror curves of the article's
mode-identification figure (`../fig_mode_identification.py`) for the three initial states.

## What LEOPARD reads and writes

LEOPARD takes a plasma (β∥, β⊥ and the shape of the distribution of each species), one angle θ
and a range of k. For each k it returns one complex root ω = ω_r + iγ of the linear
Vlasov–Maxwell dispersion relation. It does not evolve anything in time: it says which waves
grow and how fast. Units: k in 1/d_i, ω and γ in Ω_ci, velocities in v_A.

### Input

`lp.py` writes `input.dat` and, for the ions, `distribution/distribution1.dat` in a temporary
directory, runs `dsolve` there and reads `omega.dat`.

| `input.dat` block | What it sets | Value in our calculations |
|---|---|---|
| `&wavenumber` | k range (`kstart`, `kend`) and number of points `nk` | 0.15–0.90, 31 points (IC); one k at a time, 0.10–0.70, for the mirror |
| `&setup` | Angle θ between k and B₀ (degrees), number of species, `delta` = Ω_ci/ω_pi = v_A/c | θ = 0.5° (IC) or 45° (mirror); 2 species; δ = 1/176.8 |
| `&initial_guess` | Starting ω (real, imaginary) of the Muller iteration at the first k, and its increment per k step | (0.25, 0.08) for the IC; seeds γ = 0.01, 0.03, 0.06, 0.09 with ω_r ≈ 0 for the mirror |
| `&accuracy` | Tolerances of the Muller iteration (`rf_error`, `eps_error`) | 10⁻³, 10⁻⁶ |
| `&species` (ions) | Charge, mass, density, drift, β∥, β⊥; `mode_in` 0 = analytic bi-Maxwellian, 1 = distribution read from a table | q = 1, m = 1, n = 1, no drift, β∥ = 5, β⊥ = 10; mode 1 |
| `&species` (electrons) | The same | q = −1, m_i/m_e = 200, n = 1, no drift, β = 1 isotropic; mode 0 |

The ion table (`mkdist.py`) has three columns, `v∥  v⊥  f(v∥, v⊥)`, velocities in v_A, f
normalized to 1 in 3-D. It is the initial distribution of each run (bi-Maxwellian, bi-κ₀ = 5,
bi-κ₀ = 3) with the PSC second-moment convention, so all three have the same β∥ and β⊥. The
grid is 255 × 128 points up to 20 v_A, and 301 × 151 up to 30 v_A for κ = 3, whose tail would
otherwise be cut. LEOPARD interpolates the table with splines, so the same route accepts any
gyrotropic f, including one measured in a run.

### Output

`omega.dat`, one row per k at which the iteration converged:

```
k d_i     ω_r/Ω_ci    γ/Ω_ci
0.3194    0.4321      0.1244
```

ω_r ≠ 0 is a propagating wave (IC), ω_r ≈ 0 a non-propagating one (mirror); γ > 0 means
unstable. Each call returns a single root, the one Muller reaches from the initial guess.
A branch is therefore followed by continuation (the root at one k is the guess for the next).
For the mirror, where γ is small and one seed can jump branches, several seeds are tried at each
k and the non-propagating root (|ω_r| < 10⁻³) with the largest γ is kept.

## Which k and θ: the box modes

Neither θ nor k is chosen by hand: the periodic box fixes them, and the runs show which of the
allowed modes dominates.

The runs are 2-D in (y, z) with B₀ along z and a periodic box of side L = 20 d_i. A Fourier mode
fits only with a whole number of wavelengths in each direction:

    k∥ = 2π n∥ / L,   k⊥ = 2π n⊥ / L,   2π/L = 0.314 d_i⁻¹

    k = 0.314 √(n∥² + n⊥²),   θ = atan(n⊥ / n∥)

| Mode (n∥, n⊥) | θ | k d_i | Linear theory, initial bi-Maxwellian |
|---|---|---|---|
| (1,0) | 0° | 0.314 | IC, γ = 0.123 |
| (2,0) | 0° | 0.628 | IC, γ = 0.049 |
| (1,1) | 45° | 0.444 | mirror, γ = 0.052 |
| (2,1) | 26.6° | 0.702 | mirror stable |
| (1,2) | 63.4° | 0.702 | mirror stable |

- **IC.** It propagates along B₀, so n⊥ = 0 and θ = 0 (0.5° in LEOPARD, parallel for practical
  purposes). Its growth peaks at k d_i ≈ 0.37 (γ = 0.127 / 0.122 / 0.116), between the box
  modes n = 1 and n = 2. Mode (1,0) grows only 2–3 % slower than the peak and 2.6 times faster
  than (2,0), so it wins. The runs confirm it: `dispersion_modes.py` ranks the Fourier modes by
  power, and `power_rank = 1` in `04_spectra/dispersion_modes_yz_total.csv` is
  k∥ d_i = 0.314, k⊥ = 0 (96.6 % of the magnetic power in the bi-Maxwellian run). A box of
  L = 2π/0.37 ≈ 17 d_i would hold the peak itself.
- **Mirror.** It needs k⊥ ≠ 0. Its unrestricted maximum (θ ≈ 55°, k d_i ≈ 0.35) is not a box
  mode; of the oblique box modes only (1,1) is unstable (`box_modes.py`).

The LEOPARD curves in the figure are computed for continuous k to show the whole branch; the
PIC points can only sit on box modes: circles at (1,0), squares at (1,1).

## How ω_r of the PIC runs is measured

The PIC frequency compared with LEOPARD comes from `characterize_modes` in
`../dispersion_modes.py`:

1. **Spatial FFT.** Each field snapshot (one every 0.066 Ω_ci⁻¹) is Fourier transformed in
   (y, z), giving the complex amplitude B̂(k, t) of every box mode.
2. **Pick the mode.** Modes are ranked by time-averaged power; the first is k∥ d_i = 0.314.
3. **Fit the phase.** A pure mode evolves as B̂ ∝ e^{(γ − iω)t}, so its phase is a straight line
   in time. The phase is unwrapped (`np.unwrap(np.angle(...))`) and fitted with a line:
   ω = −slope. The modulus |B̂| gives γ the same way (slope of ln|B̂|).
4. **Validate.** The result is accepted only if the phase follows the line (coherence ≥ 0.85)
   and every field component carrying ≥ 5 % of the mode's power gives the same ω.

This is the slope of the phase over the ~590 snapshots of the fit window, not the peak of a time
FFT, so it is much more precise than the FFT bin 2π/T ≈ 0.16 Ω_ci. The sign of ω only gives the
propagation direction along z; the figure uses |ω|. No Doppler correction is applied (the runs
have no bulk flow).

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
