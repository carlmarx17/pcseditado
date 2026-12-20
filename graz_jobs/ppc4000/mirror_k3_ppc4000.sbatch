#!/bin/bash
#
# =====================================================================
#  kappa = 3 mirror-moderate plasma with 4000 particles per cell on the
#  Graz cluster, and its isotropic control. CASE selects the run:
#
#    CASE=moderate   psc_mirror_bikappa3_moderate,  20 d_i, 576^2, 288 ranks
#    CASE=isotropic  psc_mirror_bikappa3_isotropic, 10 d_i, 288^2,  72 ranks
#
#  dx, dt, ppc, Marder cleaning, load balance and output cadence are the same
#  in both: change none of them in one run only. 560 000 steps reach
#  t Omega_ci = 73.9. See README.md in this folder.
#
#  Submit:  sbatch -n 288 --export=ALL,CASE=moderate mirror_k3_ppc4000.sbatch
#  Resume:  add RUN_TAG=<job id of the first segment>,PSC_RESTART=latest
# =====================================================================
#SBATCH -J k3_4000ppc
#SBATCH -p hpc
#SBATCH -N 1
#SBATCH --hint=nomultithread
#SBATCH --mem-per-cpu=2G
#SBATCH -t 10-00:00:00
#SBATCH --no-requeue
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }

PSC_DIR="${PSC_DIR:-$HOME/pcseditado}"
BUILD_DIR="${BUILD_DIR:-$PSC_DIR/build-graz-adios2}"
RUN_ROOT="${RUN_ROOT:-$HOME/psc_runs/ppc4000}"
HDF5_ROOT="${HDF5_ROOT:-$HOME/sw/hdf5-1.14.6-ompi503}"
ADIOS2_DIR="${ADIOS2_DIR:-$HOME/sw/adios2-2.12.0-ompi503}"
PSC_BIND="${PSC_BIND:-none}" # core binding fails on this cluster
KEEP_CHECKPOINTS="${KEEP_CHECKPOINTS:-2}"

case "${CASE:?set CASE to moderate or isotropic}" in
  moderate)  NGRID=576; NPY=16; NPZ=18 ;;
  isotropic) NGRID=288; NPY=8;  NPZ=9 ;;
  *) die "unknown CASE=$CASE" ;;
esac
TARGET="psc_mirror_bikappa3_$CASE"
EXE="$BUILD_DIR/src/$TARGET"
[ -x "$EXE" ] || die "executable not found: $EXE (run build_graz_adios2.sh)"

export PSC_NGRID=$NGRID PSC_CFL=0.95
export PSC_NP_Y="${PSC_NP_Y:-$NPY}" PSC_NP_Z="${PSC_NP_Z:-$NPZ}"
export PSC_NICELL="${PSC_NICELL:-4000}" PSC_NMAX="${PSC_NMAX:-560000}"
export PSC_ENERGIES_EVERY="${PSC_ENERGIES_EVERY:-500}"
export PSC_FIELDS_EVERY="${PSC_FIELDS_EVERY:-1000}"
export PSC_PARTICLES_EVERY="${PSC_PARTICLES_EVERY:-40000}"
export PSC_CONTINUITY_EVERY="${PSC_CONTINUITY_EVERY:-5000}"
export PSC_CHECKPOINT_EVERY="${PSC_CHECKPOINT_EVERY:-80000}"
export PSC_MARDER_INTERVAL=100 PSC_BALANCE_INTERVAL=2500

((PSC_NGRID % PSC_NP_Y == 0 && PSC_NGRID % PSC_NP_Z == 0)) ||
  die "PSC_NP_Y and PSC_NP_Z must divide $PSC_NGRID"
((SLURM_NTASKS <= PSC_NP_Y * PSC_NP_Z)) ||
  die "$SLURM_NTASKS ranks but only $((PSC_NP_Y * PSC_NP_Z)) patches"
if ((PSC_CHECKPOINT_EVERY > 0)); then
  grep -q '^#define PSC_HAVE_ADIOS2' "$BUILD_DIR/src/include/PscConfig.h" ||
    die "this build has no ADIOS2: the first checkpoint would abort the run"
fi

RUN_TAG="${RUN_TAG:-$SLURM_JOB_ID}"
RUN_DIR="$RUN_ROOT/${TARGET}_ppc${PSC_NICELL}_${RUN_TAG}"
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"

# Complete checkpoints, oldest first: one cut off while writing has no md.idx.
checkpoints() {
  find . -maxdepth 2 -path './checkpoint_*.bp/md.idx' |
    sed 's|^\./checkpoint_\([0-9]*\)\.bp/md\.idx$|\1|' | sort -n
}

# Settings that a restart must keep.
settings="TARGET=$TARGET NGRID=$PSC_NGRID NICELL=$PSC_NICELL NP=${PSC_NP_Y}x${PSC_NP_Z} CFL=$PSC_CFL ranks=$SLURM_NTASKS"
if [ -n "${PSC_RESTART:-}" ]; then
  if [ "$PSC_RESTART" = latest ]; then
    step=$(checkpoints | tail -n 1)
    [ -n "$step" ] || die "no complete checkpoint in $RUN_DIR"
    PSC_RESTART="checkpoint_$step.bp"
  fi
  [ -f "$PSC_RESTART/md.idx" ] || die "incomplete or missing checkpoint: $PSC_RESTART"
  [ "$(cat settings.txt)" = "$settings" ] ||
    die "settings differ from the first segment: '$(cat settings.txt)' vs '$settings'"
  export PSC_RESTART
  # The code starts a new diag.asc: keep the one of the earlier segment.
  [ ! -f diag.asc ] || mv diag.asc "diag.before_$SLURM_JOB_ID.asc"
else
  unset PSC_RESTART
  [ ! -e settings.txt ] || die "$RUN_DIR already holds a run; resume it with PSC_RESTART=latest"
  echo "$settings" > settings.txt
  cp "$EXE" .
  [ ! -f "$PSC_DIR/adios2cfg.xml" ] || cp "$PSC_DIR/adios2cfg.xml" .
fi

module purge
module load gcc/13.4.0 mpi/gcc/5.0.3
export LD_LIBRARY_PATH="$ADIOS2_DIR/lib:$ADIOS2_DIR/lib64:$HDF5_ROOT/lib:${LD_LIBRARY_PATH:-}"

{
  echo "--- segment job=$SLURM_JOB_ID ranks=$SLURM_NTASKS nodes=$SLURM_JOB_NODELIST"
  echo "date=$(date -Is) commit=$(git -C "$PSC_DIR" rev-parse HEAD)"
  echo "exe_md5=$(md5sum "$TARGET" | cut -d' ' -f1) dt_expected=0.329861"
  env | grep '^PSC_' | sort
} >> run_info.txt

# Each checkpoint holds every particle: keep only the newest complete ones.
prune() {
  while sleep "${PRUNE_SECONDS:-600}"; do
    checkpoints | sort -nr | tail -n "+$((KEEP_CHECKPOINTS + 1))" |
      while read -r old; do rm -r "checkpoint_$old.bp"; done
  done
}
prune_pid=
if ((PSC_CHECKPOINT_EVERY > 0 && KEEP_CHECKPOINTS > 0)); then
  prune &
  prune_pid=$!
fi

status=0
mpirun --bind-to "$PSC_BIND" -n "$SLURM_NTASKS" "./$TARGET" \
  > "psc_$SLURM_JOB_ID.log" 2>&1 || status=$?
[ -z "$prune_pid" ] || kill "$prune_pid" 2>/dev/null || true
grep -m1 '^cfl' "psc_$SLURM_JOB_ID.log" >> run_info.txt || true
echo "exit=$status date=$(date -Is)" >> run_info.txt
exit $status
