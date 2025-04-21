# usage: sh compile.sh app.c

APP=$1
CLANG=/global/scratch/users/uthmanhere/odos_old/odos/bin/clang-16
#CLANG=/global/scratch/users/uthmanhere/odos_old/odos/bin/clang++
#CC=`pwd`/../bin/mpicc
#INC=`pwd`/../include/

CC=/global/scratch/users/uthmanhere/ompi_remote_x86_64/install/bin/mpicc
#CC=/global/scratch/users/uthmanhere/ompi_remote_x86_64/install/bin/mpicxx
INC=/global/scratch/users/uthmanhere/ompi_remote_x86_64/install/include

OUT=${APP%.c*}

NX=1024                                                               
NZ=512                                                                
DATA_SPEC="DATA_SPEC_THERMAL"                                         
SIM_TIME=10                                                           
OUT_FREQ=1                                                            

MACROS="-D_NX=${NX} -D_NZ=${NZ} -D_SIM_TIME=${SIM_TIME} -D_OUT_FREQ=${OUT_FREQ} -D_DATA_SPEC=${DATA_SPEC}"

export BLUEFIELD_SYSROOT=/global/software/centos-8.x86_64/modules/tools/gcc-arm/8.3/aarch64-linux-gnu/libc
export BLUEFIELD_GCC_TOOLCHAIN=/global/software/centos-8.x86_64/modules/tools/gcc-arm/8.3

PARALLEL_NETCDF=$HOME/opt/pnetcdf/

set -x
OMPI_CC=$CLANG $CC ${MACROS} -I${INC} $APP -o $OUT -fopenmp -fopenmp-targets=aarch64-unknown-linux \
	-I${PARALLEL_NETCDF}/include -L${PARALLEL_NETCDF}/lib -lpnetcdf  -lm
OMPI_CC=$CLANG $CC ${MACROS} -I${INC} $APP -o ${OUT}_plain -fopenmp \
	-I${PARALLEL_NETCDF}/include -L${PARALLEL_NETCDF}/lib -lpnetcdf -lm

set +x
