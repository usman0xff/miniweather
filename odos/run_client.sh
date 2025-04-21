#!/bin/bash

WAIT=3s
CLIENT_READY="client_ready"
CLIENT_END="client_end"

declare -a NXs=("32768")  #("2048" "4096" "8192") # "16384")
declare -a DRs=("0.2" "0.3" "0.325" "0.35" "0.4")

echo "Started at "
date
for NX in ${NXs[@]}
do
	NZ=$(($NX / 2))
	case $NX in
		2048)
			TIME="100"
		;;
		4096)
			TIME=10
		;;
		8192)
			TIME=2
		;;
		16384)
			TIME=1
		;;
		32768)
			TIME=0.1
		;;
	esac
	date
	echo "Change values to NX=$NX NZ=$NZ and TIME=$TIME and recompile"
	sed -i -e "s/^NX=.*$/NX=$NX/g" -e "s/^NZ=.*$/NZ=$NZ/g" -e "s/^SIM_TIME=.*$/SIM_TIME=$TIME/g" compile_omp.sh
	./compile_omp.sh
	sleep $WAIT
	# Execute references
	for exec in {1..5}
	do
		echo "Executing reference $exec"
		touch $CLIENT_READY
		while [ -f $CLIENT_READY ];
		do
			echo "Server not ready"
			sleep $WAIT
		done
		echo "Server ready"
		mpirun -np 4 -H rome005,rome006,rome007,rome008 ./miniWeather_mpi_omp > output/mw_refe_${NX}_NODRATIO_${exec}.out
		touch $CLIENT_END
	    while [ -f $CLIENT_END ];
		do
			echo "Server not finished"
			sleep $WAIT
		done	
	done
	date
	# Iterate over dratios
	for (( d=0; d<${#DRs[@]}; d++ ))
	do
		DR=${DRs[$d]}
		echo "Change DRATIO to $DR"
		sed -i -e "s/const float dratio  = 0.\([0-9]*\);      \/\/dpu-to-host ratio/const float dratio  = $DR;      \/\/dpu-to-host ratio/g" miniWeather_mpi_odos_omp.c
		./compile_omp.sh
		sleep $WAIT
		# Execute accelerated miniweather
		for exec in {1..5}
		do
			echo "Executing accelerated $exec"
	    	touch $CLIENT_READY
	       	while [ -f $CLIENT_READY ];
	       	do
	        	sleep $WAIT
	      	done
	      	mpirun -q -np 4 -H rome005,rome006,rome007,rome008 -x OMP_NUM_THREADS=55 ./miniWeather_mpi_odos_omp > output/mw_odos_${NX}_${DR}_${exec}.out
	       	sleep $WAIT
	       	touch $CLIENT_END
			while [ -f $CLIENT_END ];
	        do
    	        echo "Server not finished"
        	    sleep $WAIT
        	done
		done
	done
	date
done 
