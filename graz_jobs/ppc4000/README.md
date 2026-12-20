# κ = 3 mirror-moderate run with 4000 particles per cell (Graz)

The heating tests (`../heating_tests`) showed that the electron heating and the
drift of the ion κ follow 1/ppc, not the cell size or the time step. These two
runs repeat the κ = 3 mirror-moderate plasma and its isotropic control with
4 times the particles of production, and the same dx, dt and box.

| CASE | Executable | Box, grid | Ranks | Memory | Time to t Ω_ci = 73.9 |
|---|---|---|---:|---:|---:|
| `moderate` | `psc_mirror_bikappa3_moderate` | 20 d_i, 576² | 288 | ~175 GB | ~6.3 days |
| `isotropic` | `psc_mirror_bikappa3_isotropic` | 10 d_i, 288² | 72 | ~45 GB | ~6.3 days |

Times and memory are scaled from heating test B, which has the same particles
per rank (72 ranks, 60 000 steps in 16.3 h, 43 GB). Output of `moderate`:
~120 GB plus up to three checkpoints (two are kept), estimated at ~100 GB each.

## 1. Build (once)

Installs ADIOS2, needed for checkpoints, and builds in `build-graz-adios2`:

```bash
cd $HOME/pcseditado && git pull && graz_jobs/ppc4000/build_graz_adios2.sh
```

## 2. Test the restart before the long runs

Two short segments with 20 particles per cell; the second resumes the first:

```bash
cd $HOME/pcseditado/graz_jobs/ppc4000
T=CASE=moderate,RUN_TAG=smoke,PSC_NICELL=20,PSC_NP_Y=6,PSC_NP_Z=6,PSC_CHECKPOINT_EVERY=200,PSC_PARTICLES_EVERY=200,PSC_FIELDS_EVERY=200,PSC_ENERGIES_EVERY=50
J=$(sbatch --parsable -n 36 -t 01:00:00 --export=ALL,$T,PSC_NMAX=400 mirror_k3_ppc4000.sbatch)
sbatch -n 36 -t 01:00:00 -d afterok:$J --export=ALL,$T,PSC_NMAX=600,PSC_RESTART=latest mirror_k3_ppc4000.sbatch
```

Both segments must end with `exit=0` in
`$HOME/psc_runs/ppc4000/psc_mirror_bikappa3_moderate_ppc20_smoke/run_info.txt`,
and the second log must read `checkpoint_400.bp` and finish at step 600.

## 3. Production

```bash
sbatch -n 72 --export=ALL,CASE=isotropic mirror_k3_ppc4000.sbatch
sbatch -n 288 --export=ALL,CASE=moderate mirror_k3_ppc4000.sbatch
```

`moderate` needs a node with 288 free cores (IT010150 has 288). To resume a
run, add `RUN_TAG=<job id of the first segment>,PSC_RESTART=latest` to
`--export` and keep the number of ranks.
