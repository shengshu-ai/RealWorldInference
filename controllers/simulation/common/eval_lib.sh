#!/usr/bin/env bash
# Shared helpers for controllers/simulation/<sim>/run_eval.sh (source, do not execute).
#
# Policy servers are not part of the simulation package. Either start one
# policy server per worker yourself (worker i uses ws://$POLICY_HOST:$((BASE_PORT+i)))
# or pass --policy-cmd with a command template; {port} and {gpu} are substituted
# and the command runs with CUDA_VISIBLE_DEVICES={gpu}.

RWI_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="$RWI_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

_rwi_children=()

rwi_log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
rwi_die() { rwi_log "ERROR: $*"; exit 2; }

rwi_cleanup() {
    local pid
    for pid in "${_rwi_children[@]:-}"; do
        [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}

rwi_track() { _rwi_children+=("$1"); }

# rwi_wait_port HOST PORT TIMEOUT_S [PID]: wait until a TCP port accepts connections.
rwi_wait_port() {
    local host=$1 port=$2 timeout=$3 pid=${4:-} waited=0
    while (( waited < timeout )); do
        if (exec 3<>"/dev/tcp/$host/$port") 2>/dev/null; then
            return 0
        fi
        if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
            rwi_log "process $pid exited before $host:$port opened"
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
    done
    rwi_log "timed out after ${timeout}s waiting for $host:$port"
    return 1
}

# rwi_start_policy_servers TEMPLATE NUM BASE_PORT GPU_OFFSET LOG_DIR DRY_RUN
rwi_start_policy_servers() {
    local template=$1 num=$2 base_port=$3 gpu_offset=$4 log_dir=$5 dry_run=$6 i
    [[ -z "$template" ]] && return 0
    [[ "$dry_run" == 1 ]] || mkdir -p "$log_dir"
    for (( i = 0; i < num; i++ )); do
        local port=$((base_port + i)) gpu=$((gpu_offset + i)) cmd
        cmd=${template//\{port\}/$port}
        cmd=${cmd//\{gpu\}/$gpu}
        if [[ "$dry_run" == 1 ]]; then
            rwi_log "[dry-run] CUDA_VISIBLE_DEVICES=$gpu $cmd > $log_dir/policy$i.log"
            continue
        fi
        rwi_log "policy server $i: gpu=$gpu port=$port"
        CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "$log_dir/policy$i.log" 2>&1 &
        rwi_track $!
        _rwi_policy_pids[$i]=$!
    done
}
declare -a _rwi_policy_pids=()

# rwi_wait_policy_servers HOST NUM BASE_PORT TIMEOUT_S
rwi_wait_policy_servers() {
    local host=$1 num=$2 base_port=$3 timeout=$4 i
    for (( i = 0; i < num; i++ )); do
        rwi_wait_port "$host" $((base_port + i)) "$timeout" "${_rwi_policy_pids[$i]:-}" \
            || rwi_die "policy server $i on port $((base_port + i)) is not reachable"
    done
}
