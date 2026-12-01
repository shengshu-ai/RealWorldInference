#!/usr/bin/env bash
# Evaluate a policy server on RoboTwin 2.0 tasks with one or more parallel workers.
# Run with -h for usage; see README.md in this directory for setup.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/eval_lib.sh
source "$SCRIPT_DIR/../common/eval_lib.sh"

usage() {
    cat <<'EOF'
Usage: run_eval.sh [options]

Tasks and episodes
  --tasks a,b,c            Comma-separated RoboTwin tasks (default: all 50).
  --task NAME              A single task (same as --tasks NAME).
  --num-episodes N         Episodes per task (default: 50; 1 with --sim-only).
  --action-type qpos|eef   Action/state contract (default: qpos).
  --task-config NAME       File in $ROBOTWIN_DIR/task_config/ without .yml
                           (default: config.yaml, i.e. demo_clean).
  --max-seed-attempts N    Cap on expert seeds tried per reset (default: unlimited,
                           like RoboTwin's eval_policy.py).

Workers and policy servers
  --num-workers N          Parallel simulator workers, one GPU each (default: 1).
  --gpu-offset N           Worker i uses GPU (offset + i) (default: 0).
  --policy-url URL         Policy server for the single worker (needs --num-workers 1).
  --base-port P            Worker i connects to ws://127.0.0.1:(P + i) (default: 8765).
  --policy-cmd TEMPLATE    Start one policy server per worker; {port} and {gpu} are
                           substituted and it runs with CUDA_VISIBLE_DEVICES={gpu}.
  --policy-timeout S       Seconds to wait for policy servers (default: 1800).

Output and misc
  --output-dir DIR         Default: outputs/sim/robotwin/<timestamp>.
  --save-video             Save per-episode rollout videos.
  --sim-only               Only run reset_smoke for each task (no policy needed).
  --set KEY=VALUE          Override a config.yaml field (repeatable).
  --dry-run                Print the planned commands and exit.
  -h, --help               Show this help.

Environment
  ROBOTWIN_DIR             RoboTwin 2.0 checkout (required unless --dry-run).
  SIM_PYTHON               Interpreter of the RoboTwin environment (default: python).
EOF
}

TASKS=""
NUM_EPISODES=""
ACTION_TYPE="qpos"
TASK_CONFIG=""
MAX_SEED_ATTEMPTS=""
NUM_WORKERS=1
GPU_OFFSET=0
POLICY_URL=""
BASE_PORT=8765
POLICY_CMD=""
POLICY_TIMEOUT=1800
OUTPUT_DIR=""
SAVE_VIDEO=0
SIM_ONLY=0
DRY_RUN=0
SET_ARGS=()
SIM_PYTHON="${SIM_PYTHON:-python}"

need_arg() { [[ $# -ge 2 && -n "$2" ]] || rwi_die "$1 requires a value"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tasks|--task)      need_arg "$@"; TASKS="${TASKS:+$TASKS,}$2"; shift 2 ;;
        --num-episodes)      need_arg "$@"; NUM_EPISODES="$2"; shift 2 ;;
        --action-type)       need_arg "$@"; ACTION_TYPE="$2"; shift 2 ;;
        --task-config)       need_arg "$@"; TASK_CONFIG="$2"; shift 2 ;;
        --max-seed-attempts) need_arg "$@"; MAX_SEED_ATTEMPTS="$2"; shift 2 ;;
        --num-workers)       need_arg "$@"; NUM_WORKERS="$2"; shift 2 ;;
        --gpu-offset)        need_arg "$@"; GPU_OFFSET="$2"; shift 2 ;;
        --policy-url)        need_arg "$@"; POLICY_URL="$2"; shift 2 ;;
        --base-port)         need_arg "$@"; BASE_PORT="$2"; shift 2 ;;
        --policy-cmd)        need_arg "$@"; POLICY_CMD="$2"; shift 2 ;;
        --policy-timeout)    need_arg "$@"; POLICY_TIMEOUT="$2"; shift 2 ;;
        --output-dir)        need_arg "$@"; OUTPUT_DIR="$2"; shift 2 ;;
        --save-video)        SAVE_VIDEO=1; shift ;;
        --sim-only)          SIM_ONLY=1; shift ;;
        --set)               need_arg "$@"; SET_ARGS+=(--set "$2"); shift 2 ;;
        --dry-run)           DRY_RUN=1; shift ;;
        -h|--help)           usage; exit 0 ;;
        *)                   usage >&2; rwi_die "unknown argument: $1" ;;
    esac
done

is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }
if [[ -z "$NUM_EPISODES" ]]; then
    if (( SIM_ONLY )); then NUM_EPISODES=1; else NUM_EPISODES=50; fi
fi
for pair in "num-episodes:$NUM_EPISODES" "num-workers:$NUM_WORKERS" \
            ${MAX_SEED_ATTEMPTS:+"max-seed-attempts:$MAX_SEED_ATTEMPTS"}; do
    is_uint "${pair#*:}" && (( ${pair#*:} >= 1 )) || rwi_die "--${pair%%:*} must be an integer >= 1"
done
for pair in "gpu-offset:$GPU_OFFSET" "base-port:$BASE_PORT" "policy-timeout:$POLICY_TIMEOUT"; do
    is_uint "${pair#*:}" || rwi_die "--${pair%%:*} must be a non-negative integer"
done
[[ "$ACTION_TYPE" == qpos || "$ACTION_TYPE" == eef ]] || rwi_die "--action-type must be qpos or eef"
if [[ -n "$POLICY_URL" ]]; then
    (( NUM_WORKERS == 1 )) || rwi_die "--policy-url only works with --num-workers 1; use --base-port"
    [[ -z "$POLICY_CMD" ]] || rwi_die "--policy-url and --policy-cmd are mutually exclusive"
fi

if [[ "$DRY_RUN" == 1 ]]; then
    ROBOTWIN_DIR="${ROBOTWIN_DIR:-<ROBOTWIN_DIR>}"
else
    : "${ROBOTWIN_DIR:?set ROBOTWIN_DIR to your RoboTwin 2.0 checkout (see README.md)}"
    [[ -d "$ROBOTWIN_DIR/envs" ]] || rwi_die "ROBOTWIN_DIR=$ROBOTWIN_DIR has no envs/ directory"
    ROBOTWIN_DIR="$(cd -- "$ROBOTWIN_DIR" && pwd)"
fi
export ROBOTWIN_DIR

# Validate task names; an empty list means all 50 tasks.
TASK_LIST="$("$SIM_PYTHON" -m controllers.simulation.robotwin.tasks --check "$TASKS")" \
    || rwi_die "invalid --tasks '$TASKS'"
NUM_TASKS="$(grep -c . <<<"$TASK_LIST")"

# Workers run inside $ROBOTWIN_DIR, so the output path must be absolute.
OUTPUT_DIR="${OUTPUT_DIR:-outputs/sim/robotwin/$(date +%Y%m%d_%H%M%S)}"
[[ "$OUTPUT_DIR" == /* ]] || OUTPUT_DIR="$PWD/$OUTPUT_DIR"
LOG_DIR="$OUTPUT_DIR/logs"

COMMON_SET=(--set "action_type=$ACTION_TYPE")
[[ -n "$TASK_CONFIG" ]] && COMMON_SET+=(--set "task_config=$TASK_CONFIG")
COMMON_SET+=("${SET_ARGS[@]}")
# Unset = unlimited (config.yaml: expert_max_seed_attempts: null).
SEED_SET=()
[[ -n "$MAX_SEED_ATTEMPTS" ]] && SEED_SET=(--set "expert_max_seed_attempts=$MAX_SEED_ATTEMPTS")
WORKER_SET=("${SEED_SET[@]}" "${COMMON_SET[@]}")

show_cmd() { local q; q="$(printf '%q ' "$@")"; rwi_log "[dry-run] $q"; }

rwi_log "RoboTwin: tasks=$NUM_TASKS episodes=$NUM_EPISODES action_type=$ACTION_TYPE workers=$NUM_WORKERS"
rwi_log "ROBOTWIN_DIR=$ROBOTWIN_DIR output=$OUTPUT_DIR"

if (( SIM_ONLY )); then
    rc=0
    while read -r task; do
        # CUDA_VISIBLE_DEVICES is set by the shell, not `env`, so a non-standard
        # `env` earlier on PATH cannot swallow the command.
        cmd=("$SIM_PYTHON" -m controllers.simulation.robotwin.reset_smoke
             --task "$task" --num-episodes "$NUM_EPISODES"
             ${MAX_SEED_ATTEMPTS:+--max-seed-attempts "$MAX_SEED_ATTEMPTS"}
             "${COMMON_SET[@]}")
        if [[ "$DRY_RUN" == 1 ]]; then
            show_cmd cd "$ROBOTWIN_DIR"
            show_cmd "CUDA_VISIBLE_DEVICES=$GPU_OFFSET" "${cmd[@]}"
            continue
        fi
        mkdir -p "$LOG_DIR"
        rwi_log "reset smoke: $task"
        if (cd "$ROBOTWIN_DIR" && CUDA_VISIBLE_DEVICES="$GPU_OFFSET" exec "${cmd[@]}") 2>&1 | tee "$LOG_DIR/reset_smoke_$task.log"; then
            rwi_log "reset smoke passed: $task"
        else
            rwi_log "reset smoke FAILED: $task (log: $LOG_DIR/reset_smoke_$task.log)"
            rc=1
        fi
    done <<<"$TASK_LIST"
    exit "$rc"
fi

trap rwi_cleanup EXIT

if [[ "$DRY_RUN" != 1 ]]; then
    mkdir -p "$LOG_DIR"
    printf '%s\n' "$TASK_LIST" > "$OUTPUT_DIR/expected_tasks.txt"
    printf '%s\n' "$TASK_LIST" > "$OUTPUT_DIR/task_queue.txt"
fi

# Policy servers: either started here from --policy-cmd or already running.
if [[ -n "$POLICY_URL" ]]; then
    if [[ "$DRY_RUN" != 1 && "$POLICY_URL" =~ ^wss?://([^:/]+):([0-9]+) ]]; then
        rwi_wait_port "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "$POLICY_TIMEOUT" \
            || rwi_die "policy server $POLICY_URL is not reachable"
    fi
else
    rwi_start_policy_servers "$POLICY_CMD" "$NUM_WORKERS" "$BASE_PORT" "$GPU_OFFSET" "$LOG_DIR" "$DRY_RUN"
    [[ "$DRY_RUN" == 1 ]] || rwi_wait_policy_servers 127.0.0.1 "$NUM_WORKERS" "$BASE_PORT" "$POLICY_TIMEOUT"
fi

VIDEO_ARGS=()
(( SAVE_VIDEO )) && VIDEO_ARGS+=(--save-video)

# RoboTwin raises the open-file limit in its own scripts; many scenes need it.
ulimit -Sn 65536 2>/dev/null || ulimit -Sn "$(ulimit -Hn)" 2>/dev/null || true

worker_pids=()
for (( i = 0; i < NUM_WORKERS; i++ )); do
    url="${POLICY_URL:-ws://127.0.0.1:$((BASE_PORT + i))}"
    gpu=$((GPU_OFFSET + i))
    cmd=("$SIM_PYTHON" -m controllers.simulation.common.worker
         --sim robotwin --policy-url "$url" --queue "$OUTPUT_DIR/task_queue.txt"
         --num-episodes "$NUM_EPISODES" --output "$OUTPUT_DIR/worker$i"
         "${WORKER_SET[@]}" "${VIDEO_ARGS[@]}")
    if [[ "$DRY_RUN" == 1 ]]; then
        show_cmd cd "$ROBOTWIN_DIR"
        show_cmd "CUDA_VISIBLE_DEVICES=$gpu" "${cmd[@]}"
        continue
    fi
    # RoboTwin loads assets/ and task_config/ relative to the working directory.
    (cd "$ROBOTWIN_DIR" && CUDA_VISIBLE_DEVICES="$gpu" exec "${cmd[@]}") > "$LOG_DIR/worker$i.log" 2>&1 &
    worker_pids+=("$!")
    rwi_track "$!"
    rwi_log "worker $i: gpu=$gpu policy=$url log=$LOG_DIR/worker$i.log"
done

merge_cmd=("$SIM_PYTHON" -m controllers.simulation.common.results
           --expected-tasks "$OUTPUT_DIR/expected_tasks.txt" --num-episodes "$NUM_EPISODES"
           --output "$OUTPUT_DIR/results_merged.json")
if [[ "$DRY_RUN" == 1 ]]; then
    show_cmd "${merge_cmd[@]}" "$OUTPUT_DIR/worker*/results.json"
    exit 0
fi

failures=0
for i in "${!worker_pids[@]}"; do
    if ! wait "${worker_pids[$i]}"; then
        rwi_log "worker $i exited with an error (log: $LOG_DIR/worker$i.log)"
        failures=$((failures + 1))
    fi
done

merge_status=0
"${merge_cmd[@]}" "$OUTPUT_DIR"/worker*/results.json || merge_status=$?
rwi_log "merged results: $OUTPUT_DIR/results_merged.json"
if (( failures || merge_status )); then
    rwi_die "incomplete evaluation: worker_failures=$failures merge_status=$merge_status"
fi
rwi_log "done"
