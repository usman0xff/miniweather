#!/bin/bash
# Execute the doca-omp-service during N minutes and restart again

TIME=30s
WAIT=5s

CLIENT_READY="client_ready"
CLIENT_END="client_end"

while [ 1 -eq  1 ]
do
	while [ ! -f $CLIENT_READY ];
	do
		echo "client not ready wait..."
		sleep $TIME
	done
	echo "Client ready"
	mpirun -q -np 4 -H romebf3a005,romebf3a006,romebf3a007,romebf3a008 doca-omp-service 2>&1 &
	PID=$!
	echo "Server with PID $PID"
	sleep $WAIT
	rm $CLIENT_READY
	while [ ! -f $CLIENT_END ];
	do
		sleep $TIME
	done
	echo "Fisnish server $PID"
	kill -SIGINT $PID
	sleep $WAIT
	rm $CLIENT_END
done
