# Numerical-heating tests on the Graz cluster

Short runs of the κ = 5 isotropic control (`psc_mirror_bikappa5_isotropic`,
10 d_i box, A_i = 1, β_i∥ = 25/3, β_e∥ = 1, m_i/m_e = 200, ω_pe/Ω_ce = 12.5)
that separate the three numerical sources of the electron heating seen in
every mirror run: the time step, the cell size and the number of
macro-particles. The plasma is stable, so any heating is numerical.

All tests end at t Ω_ci = 7.92. At that time the original COSMA control
(job 12075008, 288², 1000 ppc, CFL 0.95) had heated its electrons by 19.6 %.

## The matrix

| Test | Grid | ppc | CFL | dt [ω_pe⁻¹] | dx/λ_De | Particles | Ranks | Isolates |
|---|---|---:|---:|---:|---:|---:|---:|---|
| R | 288² | 1000 | 0.95 | 0.330 | 8.68 | 1.7×10⁸ | 36 | reference, rerun on this machine |
| A | 288² | 1000 | 0.475 | 0.165 | 8.68 | 1.7×10⁸ | 36 | dt/2 alone |
| B | 288² | 4000 | 0.95 | 0.330 | 8.68 | 6.6×10⁸ | 72 | 4× particles alone |
| C | 288² | 4000 | 0.475 | 0.165 | 8.68 | 6.6×10⁸ | 144 | 4× particles at dt/2 |
| D | 576² | 1000 | 0.95 | 0.165 | 4.34 | 6.6×10⁸ | 144 | dx/2 (dt/2 by CFL) |
| E | 576² | 250 | 0.95 | 0.165 | 4.34 | 1.7×10⁸ | 36 | dx/2 at the particle count of A |
| F | 576² | 125 | 0.95 | 0.165 | 4.34 | 8.3×10⁷ | 18 | dx/2 at half the particle count |

The comparisons that answer the question:

- **R → A**: effect of dt alone.
- **R → B**: effect of the particle count alone.
- **C ↔ D**: same dt and the same total number of particles; only dx (and so
  the particles per cell) differs. This is the cleanest test of the grid.
- **A ↔ E**: the same comparison with 4 times fewer particles.
- **E → F**: whether halving the particles again undoes the gain of the grid.

R reruns the COSMA reference here, so every comparison is between runs of the
same machine, compiler and output format. Comparing R with job 12075008 also
shows the run-to-run scatter.

## Physical-time cadences

Runs at half dt (A, C, D, E, F) double every interval counted in steps, so
all tests share the same cadence in time:

| Quantity | dt = 0.330 (R, B) | dt = 0.165 (A, C–F) | In Ω_ci⁻¹ |
|---|---:|---:|---:|
| `PSC_NMAX` | 60 000 | 120 000 | 7.92 |
| `PSC_ENERGIES_EVERY` (`diag.asc`) | 500 | 1 000 | 0.066 |
| `PSC_FIELDS_EVERY` (fields and moments) | 5 000 | 10 000 | 0.66 |
| `PSC_PARTICLES_EVERY` | 30 000 | 60 000 | 3.96 (t = 0, 3.96, 7.92) |
| `PSC_CONTINUITY_EVERY` | 5 000 | 10 000 | 0.66 |
| `PSC_MARDER_INTERVAL` | 100 | 200 | 0.013 |
| `PSC_BALANCE_INTERVAL` | 2 500 | 5 000 | 0.33 |

The Marder cleaning matters: it was fixed at 100 steps, which at half dt
would clean twice as often and change the test. Checkpoints are off
(`PSC_CHECKPOINT_EVERY=0`): the runs are short and are restarted from t = 0 if
they fail. The particle window is the default central 0.4–0.6 of the box, as
in the reference.

## Resources

One patch per MPI rank, ranks chosen so that every test takes about the same
time: ~24 h at the per-core speed measured on COSMA7 (6.5×10⁶ particle
pushes per second and core). 486 cores in all. Memory is ~0.25 GB per rank
plus ~70 B per particle; 3 GB per core is requested, several times more than
needed. Output: ~20 GB for all seven tests.

## How to run

Once per checkout, build the executable (parallel HDF5 in
`$HOME/sw/hdf5-1.14.6-ompi503`, no ADIOS2):

```bash
cd $HOME/pcseditado && git pull
module purge && module load gcc/13.4.0 mpi/gcc/5.0.3
export HDF5_ROOT=$HOME/sw/hdf5-1.14.6-ompi503 PATH=$HOME/sw/hdf5-1.14.6-ompi503/bin:$PATH LD_LIBRARY_PATH=$HOME/sw/hdf5-1.14.6-ompi503/lib:$LD_LIBRARY_PATH
cmake -S . -B build-graz -DCMAKE_BUILD_TYPE=Release -DPSC_USE_ADIOS2=OFF -DBUILD_TESTING=OFF
cmake --build build-graz -j 8 --target psc_mirror_bikappa5_isotropic
```

Then submit all tests, or only some:

```bash
cd $HOME/pcseditado/graz_jobs/heating_tests
./submit_heating_tests.sh
./submit_heating_tests.sh A D
```

Each run writes to `$HOME/psc_runs/heating/test<X>_<jobid>/` (override with
`RUN_ROOT`), with `psc.log`, `diag.asc`, `pfd*`, `prt_*` and `run_info.txt`
(test, commit, executable checksum, every `PSC_*` variable, the dt printed by
the code and the exit code). Check that the `cfl = …, dt = …` line matches
`dt_expected`.

If `mpirun` refuses to bind ("binding more processes than cpus"), resubmit with
`PSC_BIND=none ./submit_heating_tests.sh …`.

## What to measure

- Electron temperature T_e(t)/T_e0 from `diag.asc` (electron kinetic energy;
  the plasma has no bulk flow) and from the moments, at t = 0.66 … 7.92.
- Total energy drift, from `diag.asc`.
- The ion and electron VDFs at t = 3.96 and 7.92 (κ from the particles).

A test counts as an improvement if it halves the heating of R at t = 7.92.

## Measuring kappa

`measure_kappa.py` reads every particle of the `prt_*` snapshots and prints,
for ions and electrons, 1/κ (total and along B0), its change since t = 0, the
temperature and the anisotropy; it also writes `kappa_tests.csv`. Loaded value:
1/κ = 0.2; 0 is a Maxwellian. It needs numpy, scipy and h5py, about 4 GB of
memory for B, and only reads the runs. Once:

```bash
python3 -m venv $HOME/sw/venv-psc && $HOME/sw/venv-psc/bin/pip install numpy scipy h5py
```

Then, on a compute node:

```bash
cd $HOME/pcseditado/graz_jobs/heating_tests
sbatch -p hpc -n 1 --mem=8G -t 01:00:00 -J kappa -o kappa_%j.out --wrap "$HOME/sw/venv-psc/bin/python measure_kappa.py"
```

The quoted errors are statistical; on synthetic samples the true scatter is
at most 7 % larger. For one test they are about 0.0005 (total) and 0.001
(parallel) with 3.3×10⁶ particles per species.
