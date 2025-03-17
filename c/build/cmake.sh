#!/bin/bash

# source cmake.sh 

./cmake_clean.sh

PARALLEL_NETCDF=$HOME/opt/pnetcdf/

export BLUEFIELD_SYSROOT=/global/software/centos-8.x86_64/modules/tools/gcc-arm/8.3/aarch64-linux-gnu/libc
export BLUEFIELD_GCC_TOOLCHAIN=/global/software/centos-8.x86_64/modules/tools/gcc-arm/8.3

CLANGLIB=/global/scratch/users/uthmanhere/odos_old/odos/lib/
export OMPI_CXX=/global/scratch/users/uthmanhere/odos_old/odos/bin/clang++



cmake -DCMAKE_CXX_COMPILER=/global/scratch/users/uthmanhere/ompi_remote_x86_64/install/bin/mpicxx \
      -DCXXFLAGS="-O3 -DNO_INFORM -I$PARALLEL_NETCDF/include -g"              \
      -DLDFLAGS="-L$PARALLEL_NETCDF/lib -lpnetcdf -L $CLANGLIB -lomp -lomptarget" \
      -DOPENMP_FLAGS="-O3   -fopenmp  -DNO_INFORM -I$PARALLEL_NETCDF/include" \
      -DOPENMP45_FLAGS="-O3 -fopenmp  -DNO_INFORM -I$PARALLEL_NETCDF/include" \
      -DNX=1024                                                               \
      -DNZ=512                                                                \
      -DDATA_SPEC="DATA_SPEC_THERMAL"                                         \
      -DSIM_TIME=10                                                           \
      -DOUT_FREQ=1                                                            \
	  -DODOS_FLAGS="-fopenmp -fopenmp-targets=aarch64-unknown-linux"          \
      ..

