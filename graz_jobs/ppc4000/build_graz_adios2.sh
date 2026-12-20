#!/bin/bash
# Install ADIOS2 in the user's account on the Graz cluster (once) and build the
# kappa = 3 executables with checkpoint support in build-graz-adios2.
# The build of the heating tests (build-graz, without ADIOS2) is not touched.
set -euo pipefail

PSC_DIR="${PSC_DIR:-$HOME/pcseditado}"
HDF5_ROOT="${HDF5_ROOT:-$HOME/sw/hdf5-1.14.6-ompi503}"
ADIOS2_VERSION="${ADIOS2_VERSION:-2.12.0}"
ADIOS2_DIR="${ADIOS2_DIR:-$HOME/sw/adios2-$ADIOS2_VERSION-ompi503}"
JOBS="${JOBS:-8}"
BUILD_DIR="$PSC_DIR/build-graz-adios2"

type module >/dev/null 2>&1 || source /usr/share/modules/init/bash
module purge
module load gcc/13.4.0 mpi/gcc/5.0.3
export HDF5_ROOT PATH="$HDF5_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$HDF5_ROOT/lib:${LD_LIBRARY_PATH:-}"

if [ ! -x "$ADIOS2_DIR/bin/adios2-config" ]; then
  src="$HOME/sw/src"
  mkdir -p "$src"
  cd "$src"
  [ -f "adios2-$ADIOS2_VERSION.tar.gz" ] || {
    curl -fL "https://github.com/ornladios/ADIOS2/archive/refs/tags/v$ADIOS2_VERSION.tar.gz" \
      -o "adios2-$ADIOS2_VERSION.tar.gz.part"
    mv "adios2-$ADIOS2_VERSION.tar.gz.part" "adios2-$ADIOS2_VERSION.tar.gz"
  }
  tar -xzf "adios2-$ADIOS2_VERSION.tar.gz"
  cmake -S "ADIOS2-$ADIOS2_VERSION" -B "adios2-$ADIOS2_VERSION-build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ADIOS2_DIR" \
    -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
    -DADIOS2_USE_MPI=ON -DADIOS2_USE_HDF5=OFF -DADIOS2_USE_Fortran=OFF \
    -DADIOS2_USE_Python=OFF -DADIOS2_USE_SST=OFF \
    -DADIOS2_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
  cmake --build "adios2-$ADIOS2_VERSION-build" -j "$JOBS" --target install
fi

# lib or lib64, depending on the distribution
adios2_cmake=$(find "$ADIOS2_DIR" -type f -iname 'adios2-config.cmake' | head -n 1)
[ -n "$adios2_cmake" ] || { echo "ERROR: no ADIOS2 CMake package in $ADIOS2_DIR" >&2; exit 1; }

cd "$PSC_DIR"
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DPSC_USE_ADIOS2=ON -DADIOS2_DIR="$(dirname "$adios2_cmake")"
cmake --build "$BUILD_DIR" -j "$JOBS" \
  --target psc_mirror_bikappa3_moderate psc_mirror_bikappa3_isotropic

grep '^#define PSC_HAVE_ADIOS2' "$BUILD_DIR/src/include/PscConfig.h"
grep '^#define HAVE_HDF5_PARALLEL' "$BUILD_DIR/src/libmrc/include/mrc_config.h"
echo "OK: $BUILD_DIR"
