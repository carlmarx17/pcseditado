#!/bin/bash
#
# =====================================================================
#  Numerical-heating test of the kappa = 5 isotropic control
#  (psc_mirror_bikappa5_isotropic, 10 d_i box) on the Graz HPC cluster.
#
#  One script for every test: TEST selects a row of the table below.
#  Submit through submit_heating_tests.sh, which sets the number of MPI
#  ranks of each test; see README.md in this folder for the design.
#
#  Every test ends at t Omega_ci = 7.92, where the original COSMA control
#  (job 12075008) already heated its electrons by 19.6 %. Output cadences,
#  the Marder cleaning and the load balance are given in physical time,
#  so a run at half dt uses twice as many steps for each of them.
# =====================================================================
#SBATCH -p hpc
#SBATCH --hint=nomultithread
#SBATCH --mem-per-cpu=3G
#SBATCH -t 3-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

: "${TEST:?set TEST to one of R A B C D E F}"
PSC_DIR="${PSC_DIR:-$HOME/pcseditado}"
RUN_ROOT="${RUN_ROOT:-$HOME/psc_runs/heating}"
EXE="$PSC_DIR/build-graz/src/psc_mirror_bikappa5_isotropic"
HDF5_ROOT="${HDF5_ROOT:-$HOME/sw/hdf5-1.14.6-ompi503}"
PSC_BIND="${PSC_BIND:-core}"

# test: grid, particles per cell, CFL, patches y x z, half dt (1) or not (0)
case "$TEST" in
  R) NGRID=288; NICELL=1000; CFL=0.95;  NPY=6;  NPZ=6;  HALF=0 ;;  # reference, rerun here
  A) NGRID=288; NICELL=1000; CFL=0.475; NPY=6;  NPZ=6;  HALF=1 ;;  # dt/2 only
  B) NGRID=288; NICELL=4000; CFL=0.95;  NPY=8;  NPZ=9;  HALF=0 ;;  # 4x particles only
  C) NGRID=288; NICELL=4000; CFL=0.475; NPY=12; NPZ=12; HALF=1 ;;  # 4x particles, dt/2
  D) NGRID=576; NICELL=1000; CFL=0.95;  NPY=12; NPZ=12; HALF=1 ;;  # dx/2 (dt/2 by CFL), = C in particles
  E) NGRID=576; NICELL=250;  CFL=0.95;  NPY=6;  NPZ=6;  HALF=1 ;;  # dx/2, = A in particles
  F) NGRID=576; NICELL=125;  CFL=0.95;  NPY=3;  NPZ=6;  HALF=1 ;;  # dx/2, half the particles of A
  *) echo "ERROR: unknown TEST=$TEST" >&2; exit 1 ;;
esac

if [ "$HALF" = 1 ]; then
  # dt = 0.16493 wpe^-1 = 6.597e-5 Omega_ci^-1
  NMAX=120000; ENERGIES=1000; FIELDS=10000; PARTICLES=60000
  CONTINUITY=10000; MARDER=200; BALANCE=5000; DT_EXPECTED=0.164931
else
  # dt = 0.32986 wpe^-1 = 1.3194e-4 Omega_ci^-1
  NMAX=60000; ENERGIES=500; FIELDS=5000; PARTICLES=30000
  CONTINUITY=5000; MARDER=100; BALANCE=2500; DT_EXPECTED=0.329861
fi

NPATCH=$((NPY * NPZ))
if [ "$SLURM_NTASKS" -gt "$NPATCH" ]; then
  echo "ERROR: $SLURM_NTASKS ranks but only $NPATCH patches" >&2
  exit 1
fi
test -x "$EXE" || { echo "ERROR: executable not found: $EXE" >&2; exit 1; }

RUN_DIR="$RUN_ROOT/test${TEST}_${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"
cp "$EXE" .

module purge
module load gcc/13.4.0 mpi/gcc/5.0.3
export LD_LIBRARY_PATH="$HDF5_ROOT/lib:${LD_LIBRARY_PATH:-}"

export PSC_NGRID=$NGRID PSC_NICELL=$NICELL PSC_CFL=$CFL
export PSC_NP_Y=$NPY PSC_NP_Z=$NPZ PSC_NMAX=$NMAX
export PSC_ENERGIES_EVERY=$ENERGIES PSC_FIELDS_EVERY=$FIELDS
export PSC_PARTICLES_EVERY=$PARTICLES PSC_CONTINUITY_EVERY=$CONTINUITY
export PSC_MARDER_INTERVAL=$MARDER PSC_BALANCE_INTERVAL=$BALANCE
export PSC_CHECKPOINT_EVERY=0
unset PSC_RESTART

{
  echo "test=$TEST job=$SLURM_JOB_ID ranks=$SLURM_NTASKS nodes=$SLURM_JOB_NODELIST"
  echo "date=$(date -Is)"
  echo "commit=$(git -C "$PSC_DIR" rev-parse HEAD)"
  echo "exe_md5=$(md5sum "$EXE" | cut -d' ' -f1)"
  echo "dt_expected=$DT_EXPECTED t_end_Omega_ci=7.917"
  env | grep '^PSC_' | sort
} > run_info.txt

status=0
mpirun --bind-to "$PSC_BIND" -n "$SLURM_NTASKS" ./psc_mirror_bikappa5_isotropic > psc.log 2>&1 || status=$?
echo "exit=$status date=$(date -Is)" >> run_info.txt
grep -m1 '^cfl' psc.log >> run_info.txt || true
exit $status
