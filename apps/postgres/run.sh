#!/bin/sh
# PID 1 of the PostgreSQL container. The official entrypoint (initdb, then
# postgres) runs as a child so the container cgroup outlives an OOM kill
# (D29); docker stop is forwarded. Arguments come in "--name value" pairs
# from the run's app_config and become "-c name=value" server settings.
set -- "$@"
settings="-c listen_addresses=127.0.0.1 -c fsync=off -c synchronous_commit=off -c full_page_writes=off"
while [ $# -ge 2 ]; do
    name=$(echo "${1#--}" | tr - _)
    settings="$settings -c $name=$2"
    shift 2
done
# shellcheck disable=SC2086
docker-entrypoint.sh postgres $settings &
child=$!
trap 'kill -TERM "$child" 2>/dev/null' TERM INT
wait "$child"
rc=$?
while kill -0 "$child" 2>/dev/null; do
    wait "$child"
    rc=$?
done
echo "psi-supervisor: postgres exited rc=$rc"
sleep 3
exit "$rc"
