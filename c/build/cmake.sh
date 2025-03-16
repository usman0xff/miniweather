#!/bin/bash

./cmake_clean.sh

PARALLEL_NETCDF=$HOME/opt/pnetcdf/

cmake -DCMAKE_CXX_COMPILER=mpicxx                                             \
      -DCXXFLAGS="-O3 -DNO_INFORM -I$PARALLEL_NETCDF/include -g"              \
      -DLDFLAGS="-L$PARALLEL_NETCDF/lib -lpnetcdf"                            \
      -DOPENMP_FLAGS="-O3   -fopenmp  -DNO_INFORM -I$PARALLEL_NETCDF/include" \
      -DOPENMP45_FLAGS="-O3 -fopenmp  -DNO_INFORM -I$PARALLEL_NETCDF/include" \
      -DNX=1024                                                               \
      -DNZ=512                                                                \
      -DDATA_SPEC="DATA_SPEC_THERMAL"                                         \
      -DSIM_TIME=100                                                          \
      -DOUT_FREQ=1                                                            \
      ..

