#!/usr/bin/env bash
# RoboCasa365 closed-loop evaluation launcher.
#
# Runs N simulator workers (controllers.simulation.common.worker) that share
# one task queue; worker i talks to the policy server at
# ws://127.0.0.1:$((BASE_PORT + i)) (or --policy-url for a single worker) and
# renders on GPU $((GPU_OFFSET + i)). Per-worker results are merged into
# <output-dir>/results_merged.json at the end.
#
# Policy servers are not part of this package: start them yourself, or pass
# --policy-cmd with a template in which {port} and {gpu} are substituted.
#
# Usage: see --help.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/eval_lib.sh
source "$SCRIPT_DIR/../common/eval_lib.sh"

usage() {
    cat <<'EOF'
Usage: run_eval.sh [options]

Task selection (default: task_set from config.yaml):
  --task-set NAME        TASK_SET_REGISTRY key (target50, atomic_seen, ...)
  --tasks A,B            Explicit comma-separated task names (overrides --task-set)
  --split SPLIT          pretrain | target | all (default: config.yaml)

Run:
  --num-episodes N       Episodes per task (default: 50)
  --num-workers N        Parallel simulator workers (default: 1)
  --gpu-offset N         First GPU index; worker i uses GPU offset+i (default: 0)
  --output-dir DIR       Default: outputs/sim/robocasa365/<timestamp> under the repo
  --save-video           Save one MP4 per episode
  --set KEY=VALUE        Override a config.yaml field (repeatable)
  --dry-run              Print the planned commands and exit

Policy:
  --policy-url URL       Policy server for a single worker (ws://host:port)
  --base-port PORT       Worker i uses ws://127.0.0.1:$((PORT+i)) (default: 8765)
  --policy-cmd TEMPLATE  Launch one policy server per worker; {port} and {gpu}
                         are substituted, CUDA_VISIBLE_DEVICES={gpu} is set
  --policy-timeout SEC   Wait this long for policy servers (default: 1800)

Environment:
  SIM_PYTHON             Simulator interpreter (default: python)
  ROBOCASA365_DIR, ROBOCASA365_ROBOSUITE_DIR
                         Optional robocasa / robosuite checkouts
EOF
}

TASK_SET=""
TASKS=""
SPLIT=""
NUM_EPISODES=50
NUM_WORKERS=1
GPU_OFFSET=0
POLICY_URL=""
BASE_PORT=8765
POLICY_CMD=""
POLICY_TIMEOUT=1800
OUTPUT_DIR=""
SAVE_VIDEO=0
DRY_RUN=0
SET_ARGS=()
SIM_PYTHON="${SIM_PYTHON:-python}"

need_value() { [[ $# -ge 2 && -n "$2" ]] || rwi_die "$1 needs a value"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --task-set)       need_value "$@"; TASK_SET="$2"; shift 2 ;;
        --tasks)          need_value "$@"; TASKS="$2"; shift 2 ;;
        --split)          need_value "$@"; SPLIT="$2"; shift 2 ;;
        --num-episodes)   need_value "$@"; NUM_EPISODES="$2"; shift 2 ;;
        --num-workers)    need_value "$@"; NUM_WORKERS="$2"; shift 2 ;;
        --gpu-offset)     need_value "$@"; GPU_OFFSET="$2"; shift 2 ;;
        --policy-url)     need_value "$@"; POLICY_URL="$2"; shift 2 ;;
        --base-port)      need_value "$@"; BASE_PORT="$2"; shift 2 ;;
        --policy-cmd)     need_value "$@"; POLICY_CMD="$2"; shift 2 ;;
        --policy-timeout) need_value "$@"; POLICY_TIMEOUT="$2"; shift 2 ;;
        --output-dir)     need_value "$@"; OUTPUT_DIR="$2"; shift 2 ;;
        --set)            need_value "$@"; SET_ARGS+=(--set "$2"); shift 2 ;;
        --save-video)     SAVE_VIDEO=1; shift ;;
        --dry-run)        DRY_RUN=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                usage >&2; rwi_die "unknown argument: $1" ;;
    esac
done

is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }
is_uint "$NUM_EPISODES" && (( NUM_EPISODES >= 1 )) || rwi_die "--num-episodes must be >= 1"
is_uint "$NUM_WORKERS" && (( NUM_WORKERS >= 1 )) || rwi_die "--num-workers must be >= 1"
is_uint "$GPU_OFFSET" || rwi_die "--gpu-offset must be a non-negative integer"
is_uint "$BASE_PORT" && (( BASE_PORT >= 1 && BASE_PORT + NUM_WORKERS - 1 <= 65535 )) \
    || rwi_die "--base-port must leave room for $NUM_WORKERS ports below 65536"
is_uint "$POLICY_TIMEOUT" || rwi_die "--policy-timeout must be a non-negative integer"
if [[ -n "$POLICY_URL" ]]; then
    (( NUM_WORKERS == 1 )) || rwi_die "--policy-url only works with --num-workers 1; use --base-port"
    [[ -z "$POLICY_CMD" ]] || rwi_die "--policy-url and --policy-cmd are mutually exclusive"
    [[ "$POLICY_URL" =~ ^wss?://[^/:]+:[0-9]+ ]] || rwi_die "--policy-url must look like ws://host:port"
fi
if [[ -n "$SPLIT" ]]; then
    case "$SPLIT" in
        pretrain|target|all) SET_ARGS+=(--set "split=$SPLIT") ;;
        *) rwi_die "--split must be pretrain, target or all" ;;
    esac
fi

OUTPUT_DIR="${OUTPUT_DIR:-$RWI_ROOT/outputs/sim/robocasa365/$(date +%Y%m%d_%H%M%S)}"
[[ "$OUTPUT_DIR" == /* ]] || OUTPUT_DIR="$PWD/$OUTPUT_DIR"
LOG_DIR="$OUTPUT_DIR/logs"
QUEUE_FILE="$OUTPUT_DIR/task_queue.txt"
EXPECTED_FILE="$OUTPUT_DIR/tasks_expected.txt"
MERGED_FILE="$OUTPUT_DIR/results_merged.json"
LISTER=("$SIM_PYTHON" -m controllers.simulation.robocasa365.task_sets)

# ---------------------------------------------------------------- task list
TASK_LIST=()
if [[ -n "$TASKS" ]]; then
    IFS=',' read -r -a _raw_tasks <<< "$TASKS"
    for t in "${_raw_tasks[@]}"; do
        t="${t//[[:space:]]/}"
        [[ -n "$t" ]] && TASK_LIST+=("$t")
    done
    TASK_LABEL="custom"
elif (( DRY_RUN )); then
    TASK_LABEL="${TASK_SET:-<config task_set>}"
    rwi_log "[dry-run] cd $RWI_ROOT && ${LISTER[*]} --print-tasks ${TASK_SET}"
else
    TASK_LABEL="${TASK_SET:-<config task_set>}"
    # Library imports can print to stdout; keep only TASK<TAB>name lines.
    _listing="$(cd "$RWI_ROOT" && "${LISTER[@]}" --print-tasks ${TASK_SET:+"$TASK_SET"})" \
        || rwi_die "could not expand task set $TASK_LABEL (is robocasa installed for $SIM_PYTHON?)"
    while IFS=$'\t' read -r tag name; do
        [[ "$tag" == "TASK" && -n "$name" ]] && TASK_LIST+=("$name")
    done <<< "$_listing"
fi
if (( ${#TASK_LIST[@]} == 0 )) && [[ -n "$TASKS" || "$DRY_RUN" == 0 ]]; then
    rwi_die "task list is empty"
fi

policy_url_for() {
    if [[ -n "$POLICY_URL" ]]; then
        printf '%s' "$POLICY_URL"
    else
        printf 'ws://127.0.0.1:%d' $((BASE_PORT + $1))
    fi
}

worker_cmd() {
    local i=$1
    WORKER_CMD=(
        /usr/bin/env "CUDA_VISIBLE_DEVICES=$((GPU_OFFSET + i))" MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
        "$SIM_PYTHON" -m controllers.simulation.common.worker
        --sim robocasa365
        --policy-url "$(policy_url_for "$i")"
        --queue "$QUEUE_FILE"
        --num-episodes "$NUM_EPISODES"
        --output "$OUTPUT_DIR/worker$i"
    )
    (( ${#SET_ARGS[@]} )) && WORKER_CMD+=("${SET_ARGS[@]}")
    (( SAVE_VIDEO )) && WORKER_CMD+=(--save-video)
    return 0
}

MERGE_CMD=(
    "$SIM_PYTHON" -m controllers.simulation.common.results
    --expected-tasks "$EXPECTED_FILE"
    --num-episodes "$NUM_EPISODES"
    --extra-summary controllers.simulation.robocasa365.task_sets:subset_summary
    --output "$MERGED_FILE"
)

_ntasks="${#TASK_LIST[@]}"
(( _ntasks )) || _ntasks="?"
rwi_log "RoboCasa365: $_ntasks tasks ($TASK_LABEL), split=${SPLIT:-<config>}, episodes=$NUM_EPISODES, workers=$NUM_WORKERS"
rwi_log "output: $OUTPUT_DIR"

# ---------------------------------------------------------------- dry run
if (( DRY_RUN )); then
    (( ${#TASK_LIST[@]} )) && rwi_log "[dry-run] tasks: ${TASK_LIST[*]}"
    rwi_start_policy_servers "$POLICY_CMD" "$NUM_WORKERS" "$BASE_PORT" "$GPU_OFFSET" "$LOG_DIR" 1
    for (( i = 0; i < NUM_WORKERS; i++ )); do
        worker_cmd "$i"
        rwi_log "[dry-run] $(printf '%q ' "${WORKER_CMD[@]}")> $LOG_DIR/worker$i.log"
    done
    rwi_log "[dry-run] $(printf '%q ' "${MERGE_CMD[@]}")$OUTPUT_DIR/worker*/results.json"
    exit 0
fi

# ---------------------------------------------------------------- run
ulimit -Sn 65536 2>/dev/null || true
mkdir -p "$LOG_DIR"
printf '%s\n' "${TASK_LIST[@]}" > "$QUEUE_FILE"
cp "$QUEUE_FILE" "$EXPECTED_FILE"
trap rwi_cleanup EXIT

rwi_start_policy_servers "$POLICY_CMD" "$NUM_WORKERS" "$BASE_PORT" "$GPU_OFFSET" "$LOG_DIR" 0
if [[ -n "$POLICY_URL" ]]; then
    _hostport="${POLICY_URL#*://}"
    _hostport="${_hostport%%/*}"
    rwi_wait_port "${_hostport%:*}" "${_hostport##*:}" "$POLICY_TIMEOUT" \
        || rwi_die "policy server $POLICY_URL is not reachable"
else
    rwi_wait_policy_servers 127.0.0.1 "$NUM_WORKERS" "$BASE_PORT" "$POLICY_TIMEOUT"
fi

cd "$RWI_ROOT"
WORKER_PIDS=()
for (( i = 0; i < NUM_WORKERS; i++ )); do
    worker_cmd "$i"
    "${WORKER_CMD[@]}" > "$LOG_DIR/worker$i.log" 2>&1 &
    WORKER_PIDS+=("$!")
    rwi_track "$!"
    rwi_log "worker $i: gpu=$((GPU_OFFSET + i)) policy=$(policy_url_for "$i") pid=$! log=$LOG_DIR/worker$i.log"
done

START_TIME=$(date +%s)
FAILURES=0
for i in "${!WORKER_PIDS[@]}"; do
    if ! wait "${WORKER_PIDS[$i]}"; then
        rwi_log "worker $i exited with an error; see $LOG_DIR/worker$i.log"
        FAILURES=$((FAILURES + 1))
    fi
done
rwi_log "workers finished in $(( $(date +%s) - START_TIME ))s"

shopt -s nullglob
RESULT_FILES=("$OUTPUT_DIR"/worker*/results.json)
shopt -u nullglob
(( ${#RESULT_FILES[@]} )) || rwi_die "no worker results under $OUTPUT_DIR; check $LOG_DIR"

MERGE_STATUS=0
"${MERGE_CMD[@]}" "${RESULT_FILES[@]}" || MERGE_STATUS=$?
if [[ -f "$MERGED_FILE" ]]; then
    "${LISTER[@]}" --report "$MERGED_FILE" || true
fi

if (( FAILURES || MERGE_STATUS )); then
    rwi_log "ERROR: incomplete evaluation (worker failures=$FAILURES, merge status=$MERGE_STATUS)"
    exit 1
fi
rwi_log "done: $MERGED_FILE"
