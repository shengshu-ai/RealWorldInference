#!/usr/bin/env bash
# RoboDojo evaluation: RWI policy servers <- bridge servers <- official Isaac Sim clients.
#
# Per worker w (one Isaac client process on GPU ENV_GPU_OFFSET+w):
#   Isaac client --msgpack WS--> bridge (BRIDGE_BASE_PORT+w) --direct WS--> policy server(s)
# Each environment of a worker needs its own RWI policy server because a
# DirectPolicyServer serves one session at a time: worker w / env e uses
# ws://POLICY_HOST:$((POLICY_BASE_PORT + w*NUM_ENVS + e)).
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash controllers/simulation/robodojo/run_eval.sh [options]

Work selection:
  --tasks a,b,c|all        Explicit tasks (default: every runnable official task)
  --dimension a,b          Restrict the inventory to capability dimensions
  --protocol MODE          official (42 tasks, default) or all-configs (54 configs)
  --seeds a,b              Evaluation seeds (default: 0)
  --num-episodes N|native  Episodes per task config (default: native = 50, generalization 25)

Parallelism:
  --num-workers N          Isaac client + bridge pairs (default: 1)
  --num-envs N             Environments per Isaac client: sizes each bridge (N policy servers);
                           passed to the client only if robodojo.sh accepts --num-envs (default: 1)
  --env-gpu-offset N       First Isaac client GPU (default: 0)

Policy servers (NUM_WORKERS * NUM_ENVS of them):
  --policy-url URL[,URL]   Explicit policy URLs, exactly NUM_WORKERS*NUM_ENVS
  --policy-host HOST       Host for computed URLs (default: 127.0.0.1)
  --policy-base-port PORT  First computed policy port (default: 8765)
  --policy-cmd TEMPLATE    Start policy servers; {port} and {gpu} are substituted,
                           worker w's servers run on GPU POLICY_GPU_OFFSET+w
  --policy-gpu-offset N    First policy GPU for --policy-cmd (default: 0)

Bridge / client:
  --bridge-base-port PORT  First bridge port (default: 19000)
  --env-cfg NAME           RoboDojo embodiment config (default: arx_x5)
  --action-type ee|joint   Action representation (default: action_type in config.yaml)
  --view-map-json JSON     RoboDojo camera -> policy view mapping
  --ckpt-label NAME        Checkpoint label recorded in RoboDojo result paths (default: rwi_policy)
  --client-policy-name N   XPolicyLab deploy adapter used by the client (default: demo_policy)
  --save-video             Keep cam_head videos under worker*/exec_videos/
  --server-timeout SEC     Wait limit for policy/bridge servers (default: 900)

Run control:
  --output-dir PATH        Run directory; reusing it skips task/seed pairs with a valid _result.json
  --dry-run                Write the queue and commands without starting processes
  -h, --help               Show this help

Environment:
  ROBODOJO_ROOT            RoboDojo checkout (required unless --dry-run with --tasks)
  ROBODOJO_SIM_ENV         Isaac Sim 5.1 conda env prefix or name (required to run)
  BRIDGE_PYTHON            Python with RWI deps + msgpack + msgpack-numpy (default: python)
  ROBODOJO_ISAAC_RUNTIME   1 = source isaac51_runtime.sh for every client (default: 1)
EOF
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/eval_lib.sh
source "${SCRIPT_DIR}/../common/eval_lib.sh"
trap rwi_cleanup EXIT
trap 'exit 130' INT TERM

need_value() { [[ $# -ge 2 && "$2" != --* ]] || rwi_die "missing value for $1"; }

TASKS=""
DIMENSIONS=""
PROTOCOL="official"
SEEDS="0"
NUM_EPISODES="native"
NUM_WORKERS=1
NUM_ENVS=1
ENV_GPU_OFFSET=0
POLICY_URLS=""
POLICY_HOST="127.0.0.1"
POLICY_BASE_PORT=8765
POLICY_CMD=""
POLICY_GPU_OFFSET=0
BRIDGE_BASE_PORT=19000
ENV_CFG="arx_x5"
ACTION_TYPE=""
VIEW_MAP_JSON=""
CKPT_LABEL="rwi_policy"
CLIENT_POLICY_NAME="demo_policy"
SAVE_VIDEO=0
SERVER_TIMEOUT=900
OUTPUT_DIR=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tasks|--task) need_value "$@"; TASKS="${TASKS:+${TASKS},}$2"; shift 2 ;;
        --dimension) need_value "$@"; DIMENSIONS="${DIMENSIONS:+${DIMENSIONS},}$2"; shift 2 ;;
        --protocol) need_value "$@"; PROTOCOL="$2"; shift 2 ;;
        --seeds) need_value "$@"; SEEDS="$2"; shift 2 ;;
        --num-episodes) need_value "$@"; NUM_EPISODES="$2"; shift 2 ;;
        --num-workers) need_value "$@"; NUM_WORKERS="$2"; shift 2 ;;
        --num-envs) need_value "$@"; NUM_ENVS="$2"; shift 2 ;;
        --env-gpu-offset) need_value "$@"; ENV_GPU_OFFSET="$2"; shift 2 ;;
        --policy-url) need_value "$@"; POLICY_URLS="${POLICY_URLS:+${POLICY_URLS},}$2"; shift 2 ;;
        --policy-host) need_value "$@"; POLICY_HOST="$2"; shift 2 ;;
        --policy-base-port) need_value "$@"; POLICY_BASE_PORT="$2"; shift 2 ;;
        --policy-cmd) need_value "$@"; POLICY_CMD="$2"; shift 2 ;;
        --policy-gpu-offset) need_value "$@"; POLICY_GPU_OFFSET="$2"; shift 2 ;;
        --bridge-base-port) need_value "$@"; BRIDGE_BASE_PORT="$2"; shift 2 ;;
        --env-cfg) need_value "$@"; ENV_CFG="$2"; shift 2 ;;
        --action-type) need_value "$@"; ACTION_TYPE="$2"; shift 2 ;;
        --view-map-json) need_value "$@"; VIEW_MAP_JSON="$2"; shift 2 ;;
        --ckpt-label) need_value "$@"; CKPT_LABEL="$2"; shift 2 ;;
        --client-policy-name) need_value "$@"; CLIENT_POLICY_NAME="$2"; shift 2 ;;
        --save-video) SAVE_VIDEO=1; shift ;;
        --server-timeout) need_value "$@"; SERVER_TIMEOUT="$2"; shift 2 ;;
        --output-dir) need_value "$@"; OUTPUT_DIR="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; rwi_die "unknown argument: $1" ;;
    esac
done

if [[ -z "${ACTION_TYPE}" ]]; then
    ACTION_TYPE="$(sed -n 's/^action_type:[[:space:]]*"\{0,1\}\([a-z]*\)"\{0,1\}.*/\1/p' \
        "${SCRIPT_DIR}/config.yaml")"
fi

is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }
is_uint "${NUM_WORKERS}" && (( NUM_WORKERS > 0 )) || rwi_die "--num-workers must be positive"
is_uint "${NUM_ENVS}" && (( NUM_ENVS > 0 )) || rwi_die "--num-envs must be positive"
for value in "${ENV_GPU_OFFSET}" "${POLICY_GPU_OFFSET}" "${POLICY_BASE_PORT}" \
    "${BRIDGE_BASE_PORT}" "${SERVER_TIMEOUT}"; do
    is_uint "${value}" || rwi_die "expected a non-negative integer, got '${value}'"
done
[[ "${NUM_EPISODES}" == "native" ]] || { is_uint "${NUM_EPISODES}" && (( NUM_EPISODES > 0 )); } \
    || rwi_die "--num-episodes must be a positive integer or native"
[[ "${PROTOCOL}" == "official" || "${PROTOCOL}" == "all-configs" ]] \
    || rwi_die "--protocol must be official or all-configs"
[[ "${ACTION_TYPE}" == "ee" || "${ACTION_TYPE}" == "joint" ]] \
    || rwi_die "--action-type must be ee or joint"
[[ -z "${POLICY_URLS}" || -z "${POLICY_CMD}" ]] \
    || rwi_die "--policy-url and --policy-cmd are mutually exclusive"

BRIDGE_PYTHON="${BRIDGE_PYTHON:-python}"
ROBODOJO_ROOT="${ROBODOJO_ROOT:-}"
ROBODOJO_SIM_ENV="${ROBODOJO_SIM_ENV:-}"
ROBODOJO_ISAAC_RUNTIME="${ROBODOJO_ISAAC_RUNTIME:-1}"
ROBODOJO_SCRIPT="${ROBODOJO_ROOT:+${ROBODOJO_ROOT}/scripts/robodojo.sh}"
HAVE_LAUNCHER=0
[[ -n "${ROBODOJO_SCRIPT}" && -f "${ROBODOJO_SCRIPT}" ]] && HAVE_LAUNCHER=1
# Upstream ``robodojo.sh client`` takes the env count from RoboDojo's sim config
# (scene.num_envs, used only by eval_batch deploy adapters); pass --num-envs
# only to launchers that accept it.
CLIENT_NUM_ENVS_FLAG=0
if (( NUM_ENVS > 1 )) && [[ "${HAVE_LAUNCHER}" -eq 1 ]]; then
    if grep -q -- '--num-envs)' "${ROBODOJO_SCRIPT}"; then
        CLIENT_NUM_ENVS_FLAG=1
    else
        rwi_log "robodojo.sh client has no --num-envs: RoboDojo's sim config sets the env count;" \
            "keep it <= ${NUM_ENVS} and use an eval_batch deploy adapter (--client-policy-name)"
    fi
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
    [[ "${HAVE_LAUNCHER}" -eq 1 ]] \
        || rwi_die "ROBODOJO_ROOT must point to a RoboDojo checkout with scripts/robodojo.sh"
    [[ -n "${ROBODOJO_SIM_ENV}" ]] || rwi_die "ROBODOJO_SIM_ENV must name the Isaac Sim 5.1 env"
fi

# ---------------------------------------------------------------------------
# Policy URLs: one per (worker, env)
# ---------------------------------------------------------------------------
NUM_POLICIES=$((NUM_WORKERS * NUM_ENVS))
declare -a POLICY_URL_LIST=()
if [[ -n "${POLICY_URLS}" ]]; then
    IFS=',' read -r -a POLICY_URL_LIST <<< "${POLICY_URLS}"
    (( ${#POLICY_URL_LIST[@]} == NUM_POLICIES )) || rwi_die \
        "--policy-url needs ${NUM_POLICIES} URL(s) (num-workers x num-envs), got ${#POLICY_URL_LIST[@]}"
else
    for (( k = 0; k < NUM_POLICIES; k++ )); do
        POLICY_URL_LIST+=("ws://${POLICY_HOST}:$((POLICY_BASE_PORT + k))")
    done
fi
worker_policy_urls() {  # worker -> comma-separated URLs of its environments
    local w=$1 e out=""
    for (( e = 0; e < NUM_ENVS; e++ )); do
        out+="${out:+,}${POLICY_URL_LIST[$((w * NUM_ENVS + e))]}"
    done
    printf '%s' "${out}"
}

# ---------------------------------------------------------------------------
# Run directory and task x seed queue
# ---------------------------------------------------------------------------
if [[ -n "${OUTPUT_DIR}" ]]; then
    BENCH_DIR="$(mkdir -p "${OUTPUT_DIR}" && cd "${OUTPUT_DIR}" && pwd)"
else
    BENCH_DIR="${RWI_ROOT}/outputs/robodojo/$(date +%Y%m%d_%H%M%S)"
fi
LOG_DIR="${BENCH_DIR}/logs"
RESULT_ROOT="${BENCH_DIR}/raw_results"
QUEUE_FILE="${BENCH_DIR}/task_seed_queue.tsv"
PENDING_QUEUE="${BENCH_DIR}/task_seed_queue.pending"
MANIFEST="${BENCH_DIR}/official_results.jsonl"
INVENTORY="${BENCH_DIR}/task_inventory.json"
COMMANDS_FILE="${BENCH_DIR}/commands.sh"
mkdir -p "${LOG_DIR}" "${RESULT_ROOT}"
# Stable per run directory: RoboDojo keys its own resume manifest on the run id,
# so ids must not collide across run directories sharing one ROBODOJO_ROOT.
RUN_TAG="rwi$(printf '%s' "${BENCH_DIR}" | cksum | cut -d' ' -f1)"
touch "${MANIFEST}"
printf '#!/usr/bin/env bash\nset -euo pipefail\n' > "${COMMANDS_FILE}"

if [[ "${HAVE_LAUNCHER}" -eq 1 ]]; then
    inventory_args=(tasks --format json --only-runnable)
    [[ -n "${TASKS}" || -z "${DIMENSIONS}" ]] || inventory_args+=(--dimension "${DIMENSIONS}")
    bash "${ROBODOJO_SCRIPT}" "${inventory_args[@]}" > "${INVENTORY}"
elif [[ -n "${TASKS}" && "${TASKS,,}" != "all" ]]; then
    rwi_log "RoboDojo launcher not found; building the queue from --tasks without inventory metadata"
    printf '{"tasks": []}\n' > "${INVENTORY}"
else
    rwi_die "ROBODOJO_ROOT is required to read the official task inventory (or pass --tasks)"
fi

[[ "${TASKS,,}" == "all" ]] && TASKS=""
python3 - "${INVENTORY}" "${QUEUE_FILE}" "${TASKS}" "${SEEDS}" "${NUM_EPISODES}" \
    "${PROTOCOL}" <<'PY'
import json
import re
import sys
from pathlib import Path

inventory_path, queue_path, explicit, seeds_text, episode_text, protocol = sys.argv[1:]
records = json.loads(Path(inventory_path).read_text(encoding="utf-8")).get("tasks", [])
by_name = {record["name"]: record for record in records}


def split_values(value):
    return list(dict.fromkeys(p for p in re.split(r"[\s,]+", value.strip()) if p))


if explicit.strip():
    names = split_values(explicit)
    if by_name:
        unknown = [n for n in names if n not in by_name]
        unrunnable = [n for n in names if n in by_name and not by_name[n].get("runnable")]
        if unknown or unrunnable:
            raise SystemExit(
                f"invalid RoboDojo tasks: unknown={unknown} not_runnable={unrunnable}"
            )
else:
    names = [
        r["name"] for r in records
        if r.get("runnable") and (protocol == "all-configs" or r.get("variant") == "standard")
    ]
seeds = split_values(seeds_text)
if not seeds or any(not re.fullmatch(r"-?[0-9]+", s) for s in seeds):
    raise SystemExit("--seeds must be a non-empty comma-separated integer list")
if not names:
    raise SystemExit("RoboDojo task queue is empty")

requested = 50 if episode_text == "native" else int(episode_text)
jobs = {}
for name in names:
    record = by_name.get(name, {})
    dimension = record.get("dimension") or "unknown"
    variant = record.get("variant") or ("random" if name.endswith("_random") else "standard")
    canonical = name.removesuffix("_random")
    # Official task configs use 50 episodes, generalization configs 25; the
    # client caps EVAL_NUM at the config's count.
    episodes = min(requested, 25 if dimension == "generalization" else 50)
    jobs.setdefault(name, (name, dimension, episodes, canonical, variant))
    if protocol == "official" and dimension == "generalization" and variant == "standard":
        # Official protocol: 25 standard + 25 paired "_random" episodes.
        random_name = f"{name}_random"
        if not by_name.get(random_name, {}).get("runnable"):
            raise SystemExit(f"official protocol requires runnable variant {random_name}")
        jobs.setdefault(random_name, (random_name, dimension, episodes, canonical, "random"))

with open(queue_path, "w", encoding="utf-8") as out:
    for name, dimension, episodes, canonical, variant in jobs.values():
        for seed in seeds:
            out.write(f"{name}\t{seed}\t{dimension}\t{episodes}\t{canonical}\t{variant}\n")
PY
cp "${QUEUE_FILE}" "${PENDING_QUEUE}"
TOTAL_JOBS="$(wc -l < "${QUEUE_FILE}" | tr -d ' ')"
rwi_log "output=${BENCH_DIR} protocol=${PROTOCOL} jobs=${TOTAL_JOBS} workers=${NUM_WORKERS} envs=${NUM_ENVS} action_type=${ACTION_TYPE}"

render_command() { printf '%q ' "$@"; printf '\n'; }
append_command() {
    ( flock 8; printf '%s\n' "$1" >> "${COMMANDS_FILE}" ) 8>"${COMMANDS_FILE}.lock"
}

# ---------------------------------------------------------------------------
# Policy servers (optional) and bridge servers
# ---------------------------------------------------------------------------
declare -A POLICY_PIDS=()
if [[ -n "${POLICY_CMD}" ]]; then
    for (( w = 0; w < NUM_WORKERS; w++ )); do
        for (( e = 0; e < NUM_ENVS; e++ )); do
            k=$((w * NUM_ENVS + e))
            _rwi_policy_pids=()
            rwi_start_policy_servers "${POLICY_CMD}" 1 "$((POLICY_BASE_PORT + k))" \
                "$((POLICY_GPU_OFFSET + w))" "${LOG_DIR}/policy_w${w}_e${e}" "${DRY_RUN}"
            POLICY_PIDS[$k]="${_rwi_policy_pids[0]:-}"
        done
    done
fi

declare -a BRIDGE_PIDS=()
for (( w = 0; w < NUM_WORKERS; w++ )); do
    bridge_cmd=(
        "${BRIDGE_PYTHON}" -m controllers.simulation.robodojo.ws_server
        --policy-url "$(worker_policy_urls "${w}")"
        --host 0.0.0.0 --port "$((BRIDGE_BASE_PORT + w))"
        --action-type "${ACTION_TYPE}" --env-cfg "${ENV_CFG}" --num-envs "${NUM_ENVS}"
    )
    [[ -n "${ROBODOJO_ROOT}" ]] && bridge_cmd+=(--robodojo-root "${ROBODOJO_ROOT}")
    [[ -n "${VIEW_MAP_JSON}" ]] && bridge_cmd+=(--view-map-json "${VIEW_MAP_JSON}")
    append_command "$(render_command /usr/bin/env PYTHONPATH="${PYTHONPATH}" "${bridge_cmd[@]}")"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        rwi_log "[dry-run] bridge ${w}: ${bridge_cmd[*]}"
        continue
    fi
    ( cd "${RWI_ROOT}" && exec "${bridge_cmd[@]}" ) > "${LOG_DIR}/bridge${w}.log" 2>&1 &
    rwi_track $!
    BRIDGE_PIDS[$w]=$!
    rwi_log "bridge ${w}: port=$((BRIDGE_BASE_PORT + w)) pid=$!"
done

wait_bridge() {  # wait for the readiness line logged by ws_server.py
    local w=$1 waited=0 log="${LOG_DIR}/bridge$1.log"
    while (( waited < SERVER_TIMEOUT )); do
        grep -q "RoboDojo bridge listening" "${log}" 2>/dev/null && return 0
        kill -0 "${BRIDGE_PIDS[$w]}" 2>/dev/null || rwi_die "bridge ${w} exited; see ${log}"
        sleep 2
        waited=$((waited + 2))
    done
    rwi_die "bridge ${w} not ready after ${SERVER_TIMEOUT}s; see ${log}"
}

if [[ "${DRY_RUN}" -eq 0 ]]; then
    for (( k = 0; k < NUM_POLICIES; k++ )); do
        url="${POLICY_URL_LIST[$k]}"
        if [[ "${url}" =~ ^wss?://([^/:]+):([0-9]+) ]]; then
            rwi_wait_port "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "${SERVER_TIMEOUT}" \
                "${POLICY_PIDS[$k]:-}" || rwi_die "policy server ${url} is not reachable"
        fi
    done
    for (( w = 0; w < NUM_WORKERS; w++ )); do wait_bridge "${w}"; done
    rwi_log "all policy and bridge servers are ready"
fi

# ---------------------------------------------------------------------------
# Workers: one official Isaac client at a time per worker
# ---------------------------------------------------------------------------
claim_job() {
    # Load task_queue.py directly so the stdlib-only python3 needs no RWI deps.
    python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from task_queue import pop_task; print(pop_task(sys.argv[2]))' \
        "${SCRIPT_DIR}/../common" "${PENDING_QUEUE}"
}

record_result() {  # worker task seed dimension episodes canonical variant status rc result log [reason]
    python3 - "${MANIFEST}" "$@" <<'PY'
import fcntl
import json
import sys

(path, worker, task, seed, dimension, episodes, canonical, variant,
 status, rc, result_path, log_path, *rest) = sys.argv[1:]
record = {
    "worker": int(worker), "task": task, "seed": int(seed), "dimension": dimension,
    "episodes": int(episodes), "canonical_task": canonical, "variant": variant,
    "status": status, "exit_code": int(rc), "result_path": result_path, "log_path": log_path,
}
if rest and rest[0]:
    record["failure_reason"] = rest[0]
with open(path, "a", encoding="utf-8") as out:
    fcntl.flock(out, fcntl.LOCK_EX)
    out.write(json.dumps(record, sort_keys=True) + "\n")
PY
}

activate_sim_env() {
    if [[ -d "${ROBODOJO_SIM_ENV}" ]]; then
        export CONDA_PREFIX="${ROBODOJO_SIM_ENV}"
        export PATH="${ROBODOJO_SIM_ENV}/bin:${PATH}"
    else
        command -v conda >/dev/null || { echo "ERROR: conda not found for env ${ROBODOJO_SIM_ENV}" >&2; return 1; }
        set +u
        eval "$(conda shell.bash hook)"
        conda activate "${ROBODOJO_SIM_ENV}" || return 1
        set -u
        export ROBODOJO_SIM_ENV="${CONDA_PREFIX}"
    fi
}

run_worker() {
    local w=$1 bridge_port=$((BRIDGE_BASE_PORT + $1)) env_gpu=$((ENV_GPU_OFFSET + $1))
    local failed=0 job task seed dimension episodes canonical variant safe_task run_id
    local result_rel result_dir result_path upstream_dir task_log rc status reason command_text
    local -a client_cmd videos head_videos
    while job="$(claim_job)" && [[ -n "${job}" ]]; do
        IFS=$'\t' read -r task seed dimension episodes canonical variant <<< "${job}"
        safe_task="${task//[^a-zA-Z0-9_.-]/_}"
        run_id="${RUN_TAG}_${safe_task}_seed${seed}"
        result_rel="RoboDojo/${task}/${CLIENT_POLICY_NAME}/${ENV_CFG}/${seed}_ckpt_name=${CKPT_LABEL},action_type=${ACTION_TYPE}/${run_id}"
        result_dir="${RESULT_ROOT}/${result_rel}"
        result_path="${result_dir}/_result.json"
        task_log="${LOG_DIR}/client_${run_id}.log"

        if [[ -f "${result_path}" ]] && python3 "${SCRIPT_DIR}/results.py" \
            --validate-result "${result_path}" --expected-episodes "${episodes}" >/dev/null; then
            echo "[worker ${w}] skip ${task} seed=${seed}: valid result exists"
            record_result "${w}" "${task}" "${seed}" "${dimension}" "${episodes}" \
                "${canonical}" "${variant}" completed 0 "${result_path}" "${task_log}"
            continue
        fi

        client_cmd=(
            bash "${ROBODOJO_SCRIPT:-\$ROBODOJO_ROOT/scripts/robodojo.sh}" client
            --task "${task}" --env-cfg "${ENV_CFG}"
            --policy-name "${CLIENT_POLICY_NAME}"
            --policy-host 127.0.0.1 --policy-port "${bridge_port}"
            --seed "${seed}" --env-gpu "${env_gpu}"
            --ckpt "${CKPT_LABEL}" --action-type "${ACTION_TYPE}"
            --eval-num "${episodes}"
        )
        (( CLIENT_NUM_ENVS_FLAG == 1 )) && client_cmd+=(--num-envs "${NUM_ENVS}")
        command_text="$(render_command /usr/bin/env ROBODOJO_RUN_ID="${run_id}" \
            ROBODOJO_RESULT_ROOT="${RESULT_ROOT}" "${client_cmd[@]}")"
        append_command "${command_text}"

        if [[ "${DRY_RUN}" -eq 1 ]]; then
            printf '[dry-run] %s\n' "${command_text}" > "${task_log}"
            record_result "${w}" "${task}" "${seed}" "${dimension}" "${episodes}" \
                "${canonical}" "${variant}" dry_run 0 "${result_path}" "${task_log}"
            continue
        fi

        echo "[worker ${w}] task=${task} seed=${seed} episodes=${episodes} dimension=${dimension}"
        set +e
        (
            set -e
            activate_sim_env
            if [[ "${ROBODOJO_ISAAC_RUNTIME}" == "1" ]]; then
                export ISAAC51_STATE_NAME="worker${w}"
                # shellcheck source=isaac51_runtime.sh
                source "${SCRIPT_DIR}/isaac51_runtime.sh"
                isaac51_apply_runtime
            fi
            cd "${ROBODOJO_ROOT}"
            unset EVAL_NUM
            ROBODOJO_RUN_ID="${run_id}" ROBODOJO_RESULT_ROOT="${RESULT_ROOT}" \
                "${client_cmd[@]}"
        ) > "${task_log}" 2>&1
        rc=$?
        set -e
        # Upstream RoboDojo ignores ROBODOJO_RESULT_ROOT and writes under
        # $ROBODOJO_ROOT/eval_result/; move the run into this run directory.
        upstream_dir="${ROBODOJO_ROOT}/eval_result/${result_rel}"
        if [[ ! -f "${result_path}" && -d "${upstream_dir}" ]]; then
            mkdir -p "$(dirname -- "${result_dir}")"
            rm -rf -- "${result_dir}"
            mv -- "${upstream_dir}" "${result_dir}"
        fi

        status="completed"
        reason=""
        if (( rc != 0 )); then
            status="failed"; reason="official client exited with ${rc}"
        elif ! reason="$(python3 "${SCRIPT_DIR}/results.py" \
            --validate-result "${result_path}" --expected-episodes "${episodes}")"; then
            status="failed"; reason="${reason:-invalid official result}"
        fi
        if [[ -d "${result_dir}" ]]; then
            shopt -s nullglob
            videos=("${result_dir}"/*.mp4)
            head_videos=("${result_dir}"/*_cam_head_*.mp4)
            shopt -u nullglob
            if (( SAVE_VIDEO == 1 && ${#head_videos[@]} > 0 )); then
                local video_dir="${BENCH_DIR}/worker${w}/exec_videos/${safe_task}/seed${seed}"
                mkdir -p "${video_dir}" && mv -f -- "${head_videos[@]}" "${video_dir}/"
            fi
            shopt -s nullglob
            videos=("${result_dir}"/*.mp4)
            shopt -u nullglob
            (( ${#videos[@]} == 0 )) || rm -f -- "${videos[@]}"
        fi
        [[ "${status}" == "completed" ]] || failed=1
        echo "[worker ${w}] ${task} seed=${seed}: ${status}${reason:+ (${reason})}"
        record_result "${w}" "${task}" "${seed}" "${dimension}" "${episodes}" \
            "${canonical}" "${variant}" "${status}" "${rc}" "${result_path}" "${task_log}" "${reason}"
    done
    return "${failed}"
}

declare -a WORKER_PIDS=()
for (( w = 0; w < NUM_WORKERS; w++ )); do
    run_worker "${w}" > "${LOG_DIR}/worker${w}.log" 2>&1 &
    rwi_track $!
    WORKER_PIDS+=("$!")
done
any_failed=0
for pid in "${WORKER_PIDS[@]}"; do
    wait "${pid}" || any_failed=1
done

python3 "${SCRIPT_DIR}/results.py" --bench-dir "${BENCH_DIR}" || any_failed=1
rwi_log "results=${BENCH_DIR}/results_merged.json commands=${COMMANDS_FILE}"
(( any_failed == 0 )) || rwi_die "one or more RoboDojo jobs failed; inspect results_merged.json"
