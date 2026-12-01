# RoboDojo evaluation

This directory connects RealWorldInference (RWI) policies to the
RoboDojo benchmark, which runs in Isaac Sim 5.1. No
model is bundled here. The bridge only translates between RoboDojo's
XPolicyLab protocol and RWI's direct policy WebSocket protocol
(`policy/direct_server.py`).

RoboDojo is wired the opposite way from the other simulators. RoboDojo's
own Isaac client connects to a *policy server* built with XPolicyLab's
MessagePack WebSocket `PolicyServer`. That policy server is the bridge
(`ws_server.py`), and the bridge forwards every request to one or more RWI
policy servers:

```text
 Isaac Sim 5.1 client                 bridge (this dir)                  RWI policy server
 robodojo.sh client      msgpack WS   ws_server.py + RoboDojoBridge  direct WS   serve_policy / DirectPolicyServer
 (ROBODOJO_SIM_ENV)   ─────────────▶  port BRIDGE_BASE_PORT+w      ─────────────▶ port POLICY_BASE_PORT+k
   reset / update_obs / get_action     SyncPolicyClient per env        hello(instruction) -> reset
                                       Observation / Action (pickle)   infer -> Action chunk
```

RoboDojo is not a generic `controller.py` simulator, so
`controllers.simulation.available()` does not list it and the shared
simulation worker does not drive it. Use `run_eval.sh` or start the bridge
yourself.

**Requirements**

- Linux with an NVIDIA GPU, as required by Isaac Sim 5.1.
- Rendering through Vulkan. In a container, `NVIDIA_DRIVER_CAPABILITIES` must
  include `graphics` (or be `all`), the GPU render nodes (`/dev/dri/renderD*`)
  must be exposed, and an NVIDIA Vulkan ICD must be present (or set
  `ISAAC_GRAPHICS_BUNDLE`, see "Environment variables").
- Python 3.11 for the Isaac Sim environment (`isaac51_runtime.sh` expects
  `lib/python3.11/site-packages/isaacsim` in it). The bridge needs only the
  packages listed in "Setup" and can share the policy environment.
- Disk: Isaac Sim and RoboDojo's assets, per RoboDojo's install guide (not
  measured here).

## Files

| File | Purpose |
| --- | --- |
| `bridge.py` | Pure converters (`observation_from_robodojo`, `state_from_robodojo`, `actions_to_robodojo`, `load_view_map`) plus `RoboDojoBridge` / `RoboDojoBatchBridge`. They implement the XPolicyLab model interface. |
| `ws_server.py` | Starts XPolicyLab's `PolicyServer` with a bridge as its model. It is the only module that imports XPolicyLab and msgpack. |
| `run_eval.sh` | Builds the task x seed queue and runs N bridges plus N Isaac clients. It can resume a run and writes merged results. |
| `results.py` | Validates RoboDojo `_result.json` files and merges them into `results_merged.json`. |
| `isaac51_runtime.sh` | Optional environment preparation for Isaac Sim 5.1 (caches, Vulkan ICD, GL libraries). |
| `config.yaml` | Defaults: embodiment, action type, view mapping, ports and protocol summary. |

## Setup

1. **RoboDojo**: clone the public RoboDojo repository, follow its install
   guide (assets and the Isaac Sim 5.1 environment), and export:
   ```bash
   export ROBODOJO_ROOT=/path/to/RoboDojo          # contains scripts/robodojo.sh and XPolicyLab/
   export ROBODOJO_SIM_ENV=/path/to/conda/envs/robodojo   # Isaac Sim 5.1 env (prefix or conda env name)
   ```
   Check the install with `bash $ROBODOJO_ROOT/scripts/robodojo.sh tasks --only-runnable`.
2. **Bridge Python**: the bridge needs RWI's base dependencies (numpy, PyYAML,
   websockets >=15,<17, opencv) plus what XPolicyLab's WebSocket server imports:
   ```bash
   pip install msgpack msgpack-numpy "websockets>=15,<17" pydantic h5py
   export BRIDGE_PYTHON=$(which python)   # default: python
   ```
   The bridge does not need torch or a GPU, so the policy environment can
   host it; the Isaac Sim environment needs nothing from this repository.
3. **Policy server**: your `BasePolicy` subclass served over the direct
   protocol with `python -m policy.serve_policy --policy my_pkg.policy:MyPolicy
   --port 8765` (add `--policy-path DIR` and `--policy-kwargs JSON` as needed;
   for Motubrain 2.0, `python -m policy.policy_server --profile
   policy/profiles/robodojo.json` serves the bundled adapter with
   `--action-type joint`; it has not been run end to end yet, and the
   [top-level README](../../../README.md#quick-start) links the Motubrain 2.0
   RoboDojo guide with weights, environments and the full evaluation
   command). **A policy server
   serves one session at a time**, so start one per simulated environment
   (see "Parallelism" below).

### Motubrain 2.0 weights

The released RoboDojo policy is on Hugging Face as
`GensPI/Motubrain2.0-RoboDojo` (about 39 GB). It contains the native policy, the four-step CM sampler settings and the action statistics.

```bash
hf download GensPI/Motubrain2.0-RoboDojo --local-dir /path/to/motubrain-robodojo
# model.safetensors  config.json  sampling.json  action_stats.json
```

Pass the downloaded directory to `--model`. Pass the released `action_stats.json` to `--action-stats`
as is: the server converts its quantile bounds at startup to the center/scale
form Motubrain reads (`python -m policy.policies.motubrain2.stats` does the same
conversion offline if you want to inspect the result).

Then pass the server as the policy command, with `--action-type joint` for the
simulator:

```bash
bash controllers/simulation/robodojo/run_eval.sh --tasks stack_bowls --seeds 0 \
  --num-episodes 1 --action-type joint --server-timeout 2400 \
  --policy-cmd '/path/to/envs/policy/bin/python -m policy.policy_server \
    --model /path/to/motubrain-robodojo \
    --profile /path/to/RealWorldInference/policy/profiles/robodojo.json \
    --action-stats /path/to/motubrain-robodojo/action_stats.json \
    --sampler consistency --steps 4 \
    --wan /path/to/Wan2.2_VAE.pth --wan-config /path/to/wan2.2-vae-diffusers-config \
    --text-encoder /path/to/t5gemma-9b-9b-prefixlm-it \
    --da3 /path/to/da3_large.safetensors --da3-config /path/to/da3_large_config.json \
    --port {port}'
```

The policy also needs the frozen encoders listed in the top-level README
(Wan2.2 VAE, T5Gemma, DA3). Loading takes several minutes, hence the longer
`--server-timeout`. This command has not been run end to end yet.

Status: the bridge was tested against XPolicyLab's real `PolicyServer` and
`WsModelClient` code. A full run inside Isaac Sim 5.1 has not been recorded
yet.

### Environment variables

| Variable | Used by | Meaning |
| --- | --- | --- |
| `ROBODOJO_ROOT` | `ws_server.py`, `run_eval.sh` | RoboDojo checkout (or its `XPolicyLab/` directory for `ws_server.py`) |
| `ROBODOJO_SIM_ENV` | `run_eval.sh`, `isaac51_runtime.sh` | Isaac Sim 5.1 env: a prefix directory or a conda env name |
| `BRIDGE_PYTHON` | `run_eval.sh` | Python used to start `ws_server.py` (default `python`) |
| `ROBODOJO_ISAAC_RUNTIME` | `run_eval.sh` | `1` (default) sources `isaac51_runtime.sh` before every client. Set it to `0` when your Isaac env already works. |
| `ISAAC51_STATE_ROOT` | `isaac51_runtime.sh` | Writable root for XDG/Kit/Omniverse caches and `TMPDIR` (default `${TMPDIR:-/tmp}/robodojo-isaac51`) |
| `ISAAC51_STATE_NAME` | `isaac51_runtime.sh` | Per-process subdirectory of the state root (`run_eval.sh` sets `worker<w>`) |
| `ISAAC51_REQUIRE_DRI` | `isaac51_runtime.sh` | `1` makes the script fail when `/dev/dri/renderD*` is missing (default `0`) |
| `ISAAC51_EXPECTED_DRIVER` | `isaac51_runtime.sh` | Optional. When set, every visible GPU must report exactly this NVIDIA driver version. |
| `ISAAC_GRAPHICS_BUNDLE` | `isaac51_runtime.sh` | Optional directory containing `nvidia_icd_egl.json`. Sets `VK_ICD_FILENAMES` and is prepended to `LD_LIBRARY_PATH`. Use it in containers without a host Vulkan ICD. |
| `ISAAC_GL_LIBS` | `isaac51_runtime.sh` | Optional directory containing `libGL.so.1` / `libX11.so.6` (defaults to the graphics bundle) |
| `ISAAC_EXTRA_LIB_PATH` | `isaac51_runtime.sh` | Optional extra `LD_LIBRARY_PATH` entries |

## Observation and action contract

Only the `arx_x5` dual-arm embodiment is supported.

**Images.** `vision[<camera>]["color"]` is renamed through the view map. The
default map is:

```text
cam_head        -> cam_high
cam_left_wrist  -> cam_left_wrist
cam_right_wrist -> cam_right_wrist
```

Override it with `--view-map-json '{"cam_head":"head", ...}'`. The bridge
module also accepts a YAML/JSON file path through `load_view_map`. Every
mapped camera must be present, and target names must be unique.

**State and actions** (`--action-type`):

| Type | Dim | Layout |
| --- | --- | --- |
| `joint` | 14 | left qpos (6), left gripper (1), right qpos (6), right gripper (1) |
| `ee` | 16 | per arm: `x y z qx qy qz qw gripper`, left arm first, then right |

RoboDojo stores end-effector quaternions as **wxyz**. The policy side uses
**xyzw**. The bridge reorders state on input (`[xyz, qw, qx, qy, qz]` becomes
`[xyz, qx, qy, qz, qw]`) and reverses the reorder on output. The policy
returns `Action.action` with shape `[N, D]` or `[D]`, floating point and
finite. The bridge splits it into a list of N dictionaries
(`left_ee_pose`/`left_arm_joint_state`, `left_ee_joint_state`, ...), and
RoboDojo executes them in order.

**Sessions.** XPolicyLab calls `reset()` at the start of each episode. The
bridge closes its RWI session there. The next `update_obs` opens a new
session (`hello`), which resets the policy and passes the episode's
`instruction` string.

**Requests and WireConfig.** Only `get_action()` sends an `infer` request;
it carries the latest observation. RoboDojo's `demo_policy` deploy adapter
calls `update_obs` once before the first request and then once after every
executed action, so the bridge treats each later `update_obs` as one action
step, the same way the simulation executor does. The bridge applies the
WireConfig from the policy handshake: `image_format`, `jpeg_quality`,
`video_length` and `video_action_rate`. Images are sent as `[T, H, W, 3]`
(see "Serving your own policy" in the
[top-level README](../../../README.md#serving-your-own-policy)).
With `video_length != 1`, every `video_action_rate`-th post-action frame is
stacked (`N` keeps the last N frames, `-1` sends the frames gathered since
the last request). A deploy adapter that calls `update_obs` only once per
chunk gives one frame per request instead.

## Parallelism

- `--num-workers W` runs W Isaac client processes (on GPUs
  `ENV_GPU_OFFSET..+W-1`) and W bridges (ports `BRIDGE_BASE_PORT+w`). Each
  worker pulls task/seed jobs from a shared queue.
- `--num-envs E` sizes each bridge for E vectorized environments. With
  E > 1 the bridge uses `RoboDojoBatchBridge`, which routes each observation
  by its `env_idx` to its own `RoboDojoBridge`. Upstream RoboDojo does not
  take the env count from the command line. It reads `scene.num_envs` from its
  sim config (`env_cfg/sim/*.yml`) and uses it only when the deploy adapter's
  `deploy.yml` sets `eval_batch: true`. Otherwise it forces one environment,
  as it does for `demo_policy`. For batch runs, pick such an adapter with
  `--client-policy-name` and keep `scene.num_envs <= E`. `run_eval.sh`
  passes `--num-envs` to the client only when `robodojo.sh client` accepts
  it.
- Every environment needs a **separate RWI policy server**, because a
  `DirectPolicyServer` rejects a second concurrent session. `run_eval.sh`
  therefore expects `W x E` policy URLs. By default these are
  `ws://POLICY_HOST:POLICY_BASE_PORT+k`, where `k = w*E + e`. You can also
  pass them explicitly with `--policy-url` (comma separated, ordered
  worker-major). `ws_server.py --num-envs E` accepts E URLs the same way.
- Batch requests are forwarded sequentially inside one bridge. Separate
  workers run concurrently.

## Running

### Smoke test (one task, one episode)

```bash
# 1. RWI policy server (your model) on port 8765
python -m policy.serve_policy --policy-path /path/to/my_code \
    --policy my_pkg.policy:MyPolicy --port 8765 &

# 2. Bridge + Isaac client via the orchestrator
bash controllers/simulation/robodojo/run_eval.sh \
    --tasks stack_bowls --seeds 0 --num-episodes 1 --action-type joint
```

### Bridge only (run the RoboDojo client yourself)

```bash
python -m controllers.simulation.robodojo.ws_server \
    --policy-url ws://127.0.0.1:8765 --port 19000 --action-type joint

cd $ROBODOJO_ROOT && bash scripts/robodojo.sh client --task stack_bowls \
    --policy-name demo_policy --policy-host 127.0.0.1 --policy-port 19000 \
    --env-cfg arx_x5 --action-type joint --eval-num 1
```

The bridge logs `RoboDojo bridge listening on ws://HOST:PORT ...` when it is
ready.

### Full official protocol

```bash
# 4 workers (one environment each with demo_policy) = 4 policy servers
# started from a template ({port}, {gpu})
bash controllers/simulation/robodojo/run_eval.sh \
    --num-workers 4 --seeds 0 \
    --policy-cmd '/path/to/policy-env/bin/python -m policy.serve_policy --policy-path /path/to/my_code --policy my_pkg.policy:MyPolicy --port {port}' \
    --output-dir outputs/robodojo/my_model
```

With `--policy-cmd`, worker w's policy servers run with
`CUDA_VISIBLE_DEVICES=POLICY_GPU_OFFSET+w`. Without it, the policy servers
must already be listening.

### Dry run

```bash
bash controllers/simulation/robodojo/run_eval.sh --dry-run --tasks stack_bowls --seeds 0
```

This writes the queue, `commands.sh` and a dry-run summary without starting
any process. When `--tasks` is given and `ROBODOJO_ROOT` is unset, the task
inventory lookup is skipped. In that case the dimension is recorded as
`unknown`, and generalization tasks do not get their `_random` pair
added automatically.

### Main options

`--tasks a,b|all`, `--dimension d1,d2`, `--protocol official|all-configs`,
`--seeds`, `--num-episodes N|native`, `--num-workers`, `--num-envs`,
`--env-gpu-offset`, `--policy-url`, `--policy-host`, `--policy-base-port`
(8765), `--policy-cmd`, `--policy-gpu-offset`, `--bridge-base-port` (19000),
`--env-cfg`, `--action-type`, `--view-map-json`, `--ckpt-label`,
`--client-policy-name` (XPolicyLab deploy adapter used by the client,
default `demo_policy`), `--save-video`, `--server-timeout`, `--output-dir`,
`--dry-run`. Run `run_eval.sh --help` for details.

## Evaluation protocol

The task list comes from RoboDojo's official inventory
(`robodojo.sh tasks --format json --only-runnable [--dimension ...]`).

- **official** (default): 42 canonical tasks across five capability
  dimensions: `generalization`, `open`, `precision`, `long-horizon` and
  `memory`. Standard tasks run 50 episodes. Each of the 12 generalization
  tasks runs 25 standard episodes plus 25 episodes of its paired `_random`
  config. That is 2,100 episodes per seed.
- **all-configs**: every runnable config (54), each at its native episode
  count.
- `--num-episodes N` caps the count per config (the client applies
  `min(N, config count)`).
- The headline `success_rate` (and `average_score`) is the **mean over
  dimensions**. `episode_weighted_success_rate` is also reported.

## Outputs

The default run directory is `outputs/robodojo/<timestamp>/`. Pass
`--output-dir` to choose one:

- `task_seed_queue.tsv`: the resolved jobs (task, seed, dimension, episodes,
  canonical task, variant).
- `commands.sh`: the bridge and client commands that were (or would be) run.
- `official_results.jsonl`: one record per attempt. When the same task/seed
  appears more than once, the last record wins.
- `raw_results/RoboDojo/<task>/<client-policy>/<env_cfg>/<seed>_ckpt_name=...,action_type=.../<run-tag>_<task>_seed<seed>/_result.json`:
  RoboDojo's official result files. `<run-tag>` is derived from the run
  directory, and the same string is exported as `ROBODOJO_RUN_ID`. Upstream
  RoboDojo writes results under `$ROBODOJO_ROOT/eval_result/`, so after each
  client run the script moves the run's directory here. RoboDojo's own
  `_resume_<run-id>.json` manifest stays in `$ROBODOJO_ROOT/eval_result/`.
- `results_merged.json`: totals, per-dimension, per-task and per-seed
  aggregates, plus a list of failures.
- `logs/`: `bridge<w>.log`, `worker<w>.log`, `client_<task>_seed<seed>.log`
  and policy server logs.
- `worker<w>/exec_videos/<task>/seed<seed>/`: `cam_head` videos, kept only
  with `--save-video`. Other MP4s are deleted.

**Resume:** rerun with the same `--output-dir`. A task/seed pair is skipped
when its `_result.json` exists and holds the expected number of episodes.
The script exits non-zero when a client fails, a result is missing, or an
episode count does not match.

## Troubleshooting

- **`XPolicyLab PolicyServer not found` / `Cannot import XPolicyLab`**: check
  `ROBODOJO_ROOT` (or `--robodojo-root`). Install `msgpack msgpack-numpy
  websockets` into `BRIDGE_PYTHON`.
- **`policy already has an active slave`** in the bridge log: two
  environments share one policy server. Give each environment its own URL.
- **Bridge never becomes ready**: read `logs/bridge<w>.log`. The orchestrator
  waits for the line `RoboDojo bridge listening`.
- **Action dimension errors**: the policy must output 14 values (`joint`) or
  16 values (`ee`, xyzw quaternions). It must use the same `--action-type`
  the client was started with.
- **Missing camera**: the RoboDojo camera names must match the source side
  of the view map. Policy view names must match what the model was trained
  on.
- **Isaac fails to render** (Vulkan/EGL errors, missing `/dev/dri`): expose
  the GPU render nodes. Set `ISAAC_GRAPHICS_BUNDLE` / `ISAAC_GL_LIBS` if the
  container has no NVIDIA Vulkan ICD, or set `ROBODOJO_ISAAC_RUNTIME=0` to
  use your own environment unchanged.
- **Read-only cache errors** from Kit/Omniverse: point `ISAAC51_STATE_ROOT`
  to a writable directory.
