# usage: sh compile.sh app.c

#APP=$1
CLANG=/global/home/users/mbenito/scratch/odos/ODOS/install/bin/clang 


OMPI=/global/home/users/mbenito/scratch/odos/ompi-x86_64/install

CC=${OMPI}/bin/mpicc
INC=${OMPI}/include

#OUT=${APP%.c*}

NX=16384
NZ=8192
DATA_SPEC="DATA_SPEC_THERMAL"                                         
SIM_TIME=1
OUT_FREQ=-1

MACROS="-D_NX=${NX} -D_NZ=${NZ} -D_SIM_TIME=${SIM_TIME} -D_OUT_FREQ=${OUT_FREQ} -D_DATA_SPEC=${DATA_SPEC}"

export BLUEFIELD_SYSROOT=/global/software/centos-8.x86_64/modules/tools/gcc-arm/8.3/aarch64-linux-gnu/libc
export BLUEFIELD_GCC_TOOLCHAIN=/global/software/centos-8.x86_64/modules/tools/gcc-arm/8.3

PARALLEL_NETCDF=/global/home/users/mbenito/opt/pnetcdf-x86_64

set -x
OMPI_CC=$CLANG $CC ${MACROS} -I${INC} miniWeather_mpi_odos_omp.c -o miniWeather_mpi_odos_omp -fopenmp -fopenmp-targets=aarch64-unknown-linux \
	-I${PARALLEL_NETCDF}/include -L${PARALLEL_NETCDF}/lib -lpnetcdf  -lm
OMPI_CC=$CLANG $CC ${MACROS} -I${INC} miniWeather_mpi_omp.c -o miniWeather_mpi_omp -fopenmp \
	-I${PARALLEL_NETCDF}/include -L${PARALLEL_NETCDF}/lib -lpnetcdf -lm

set +x
