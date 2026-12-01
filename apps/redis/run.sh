#!/bin/sh
# PID 1 of the Redis container. redis-server runs as a child so the container
# cgroup outlives an OOM-killed server (final memory.events stay readable,
# D29); docker stop is forwarded to the server. Extra arguments are
# redis-server flags from the run's app_config (e.g. --maxmemory 400mb).
redis-server --save "" --appendonly no --protected-mode no --dir /data "$@" &
child=$!
trap 'kill -TERM "$child" 2>/dev/null' TERM INT
wait "$child"
rc=$?
while kill -0 "$child" 2>/dev/null; do
    wait "$child"
    rc=$?
done
echo "psi-supervisor: redis-server exited rc=$rc"
sleep 3
exit "$rc"
