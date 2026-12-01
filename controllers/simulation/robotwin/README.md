# RoboTwin 2.0 simulator adapter

Closed-loop evaluation of a policy on the 50 bimanual tasks of
[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) (SAPIEN,
aloha-agilex dual-arm embodiment).

The adapter is a `SimulationRobot` (`controller.py`) driven by the generic
simulation worker (`controllers/simulation/common/worker.py`). The policy runs in
a separate process as a WebSocket policy server speaking the
`policy/direct_server.py` protocol. **No policy model is bundled**: bring any
server that implements that protocol.

```
policy server (your env, GPU)  <-- ws://127.0.0.1:PORT -->  worker (sim env, SAPIEN/Vulkan, cwd = $ROBOTWIN_DIR)
                                                             └─ RoboTwinRobot
```

| File | Purpose |
| --- | --- |
| `controller.py` | `RoboTwinRobot`: expert seed check, scene build, one `take_action` per step |
| `data_wrapper.py` | RoboTwin `get_obs()` dict <-> `Observation` / `Action` conversion |
| `tasks.py` | The 50 task names; `python -m controllers.simulation.robotwin.tasks` lists them |
| `reset_smoke.py` | Reset a task and render one observation, without any policy |
| `run_eval.sh` | Task queue, parallel workers, optional policy-server launch, result merge |
| `config.yaml` | Controller defaults |

**Requirements**

- Linux with an NVIDIA GPU; last tested with driver 580.95.05.
- Rendering through Vulkan (NVIDIA Vulkan ICD and loader, see section 1). In a
  container, `NVIDIA_DRIVER_CAPABILITIES` must include `graphics` (or be `all`).
- A CUDA toolkit matching the environment's torch, to build curobo.
- Python 3.10 for the simulator environment.
- Disk: about 16 GB for RoboTwin's `assets/` and about 330 MB for the curobo
  build under `envs/curobo`, plus several GB of Python packages (torch with CUDA).

## 1. Simulator environment

RoboTwin pins its own torch, SAPIEN, mplib and curobo stack, so give the
simulator its own Python environment, separate from your policy environment.
Follow RoboTwin's installation guide **at the supported commit**; in short:

```bash
conda create -n RoboTwin python=3.10 -y
conda activate RoboTwin

git clone https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin
git checkout 0aeea2d669c0f8516f4d5785f0aa33ba812c14b4   # supported commit, see below
bash script/_install.sh          # requirements, pytorch3d, SAPIEN/mplib patches, curobo
bash script/_download_assets.sh  # embodiments, objects, textures (from Hugging Face)

# the RealWorldInference worker runs in this env too; it only adds websockets
pip install -r /path/to/RealWorldInference/controllers/simulation/requirements.txt
```

Use exactly this commit. Newer upstream `main` reorganised the repository
(`script/` became `scripts/`, `task_config/` moved to `env_cfg/task_config/`)
and this adapter does not support that layout yet: `script/_install.sh` is
missing and the worker stops with `RoboTwin task_config not found`.

At this commit, `open_laptop`, `place_object_scale` and `put_object_cabinet`
compute `arm_tag` (and `origin_z`) only in `play_once()`, but read them in
`check_success()` on every step. RoboTwin's own `script/eval_policy.py` reuses
the expert-check scene object, so the values carry over. This adapter builds a
fresh scene for the rollout and copies the same values from the expert check,
so no patch to RoboTwin is needed.

This is the only environment the worker needs. Do not install RealWorldInference
into it: `run_eval.sh` puts the repository on `PYTHONPATH`. Your policy server
runs in its own environment (see the top-level README, "Environments").

**Last tested with** (2026-11-23, `beat_block_hammer`, qpos, 2 episodes):

| Component | Version |
| --- | --- |
| RoboTwin | `0aeea2d669c0f8516f4d5785f0aa33ba812c14b4` |
| Python / numpy / torch | 3.10.19 / 1.26.4 / 2.7.1+cu128 |
| SAPIEN / mplib / scipy | 3.0.0b1 / 0.2.1 / 1.15.3 |
| websockets | 15.0.1 |
| NVIDIA driver | 580.95.05 (Linux, container with Vulkan support) |

Notes:

- RoboTwin is Linux + NVIDIA only. Scenes render through **Vulkan**: install the
  NVIDIA driver with its Vulkan ICD plus the loader, e.g.
  `sudo apt-get install -y libvulkan1 vulkan-tools`, and check that
  `vulkaninfo --summary` lists your GPU. SAPIEN's warning
  `Failed to find Vulkan ICD file` means the ICD JSON
  (`/usr/share/vulkan/icd.d/nvidia_icd.json` or `/etc/vulkan/icd.d/`) is
  missing; in containers expose the driver with
  `NVIDIA_DRIVER_CAPABILITIES=all` (or at least `graphics,compute,utility`).
  The glvnd/EGL warning next to it is harmless as long as Vulkan works.
- **curobo** is required: the expert planner imports `CuroboPlanner` when the
  scene is built. `_install.sh` clones and builds it under `envs/curobo`; it
  needs a CUDA toolkit matching the environment's torch.
- `_download_assets.sh` also runs `script/update_embodiment_config_path.py`,
  which writes absolute paths into the embodiment configs. Re-run it if you move
  the checkout.
- The `eef` action type converts quaternions with `scipy` (already in RoboTwin's
  requirements).

## 2. Environment variables

| Variable | Meaning |
| --- | --- |
| `ROBOTWIN_DIR` | RoboTwin 2.0 checkout containing `envs/`, `task_config/`, `assets/` (required, except with `--dry-run`) |
| `SIM_PYTHON` | Interpreter of the RoboTwin environment; `run_eval.sh` uses it for workers, task validation and merging (default `python`) |
| `CUDA_VISIBLE_DEVICES` | Set per worker by `run_eval.sh` (`gpu-offset + i`) |

`run_eval.sh` starts every worker with `cwd = $ROBOTWIN_DIR` (RoboTwin resolves
`./assets` and `./task_config` relative to the working directory) and puts the
repository root on `PYTHONPATH`. The controller adds `$ROBOTWIN_DIR`,
`$ROBOTWIN_DIR/policy` and `$ROBOTWIN_DIR/description/utils` to `sys.path` on
the first `reset()`. Nothing from RoboTwin is imported before then, so importing
the adapter, `--help` and `--dry-run` work without RoboTwin installed. If you run
the worker by hand, `cd "$ROBOTWIN_DIR"` first and put the repository root on
`PYTHONPATH` (see "Running the worker by hand" in section 6).

## 3. Config (`config.yaml`)

Override any field per run with `run_eval.sh --set key=value` (values are parsed
as YAML).

| Field | Default | Meaning |
| --- | --- | --- |
| `robotwin_dir` | `${ROBOTWIN_DIR}` | RoboTwin checkout |
| `task_config` | `demo_clean` | File in `$ROBOTWIN_DIR/task_config/` without `.yml` (e.g. `demo_randomized`) |
| `action_type` | `qpos` | `qpos` (14-D) or `eef` (16-D), see below |
| `instruction_type` | `seen` | Instruction split of RoboTwin's generator: `seen` or `unseen` |
| `instruction_index` | `0` | Index into the generated instruction list; `null` picks one at random |
| `base_seed` | `100000` | First seed tried for each task |
| `expert_max_seed_attempts` | `null` | Rejected seeds per reset before giving up; `null` keeps trying new seeds, as RoboTwin's `script/eval_policy.py` does (`--max-seed-attempts` sets it) |

From the task config the controller uses the embodiment, camera type and
`data_type`. Keep `data_type.rgb` and `data_type.qpos` enabled, plus
`data_type.endpose` for `eef`; keep `camera.collect_wrist_camera: true` if your
policy uses the wrist views. The controller always sets `eval_mode: true` and
`render_freq: 0`, and turns off data saving and RoboTwin's own eval video for the
rollout scene.

### Episodes and seeds

`reset()` follows RoboTwin's own `eval_policy.py`:

1. **Expert seed check.** Build the scene for the next seed with planning
   enabled, run the scripted expert (`play_once`) and keep the seed only if the
   plan succeeded (`plan_success`) *and* the task succeeded (`check_success()`).
   Rejected, unstable (`UnStableError`) or crashing seeds are logged and the next
   seed is tried. Every check consumes one seed, so seeds are deterministic:
   `base_seed`, `base_seed+1`, ... restart per task (`set_task`) and advance
   across episodes. An `ImportError` (for example curobo missing) is raised at
   once rather than retried.
2. **Instruction.** Generated from the expert episode info with RoboTwin's
   `generate_episode_descriptions` (split `instruction_type`, entry
   `instruction_index`). If the generator fails, the fallback
   `"Perform the <task name> task."` is used and a warning is logged.
3. **Rollout scene.** The same seed is rebuilt without planning and handed to
   the policy.

Every scene is closed and the CUDA cache emptied before the next one is built,
because a RoboTwin scene holds several GiB of GPU memory. `stop()` closes the
last one.

An episode ends when RoboTwin reports success (`eval_success`, checked inside
`take_action`) or after the task's step limit from
`task_config/_eval_step_limit.yml` (`take_action_cnt >= step_lim`). Each
`publish_action` call is one `take_action` step. The worker stops executing an
action chunk as soon as the episode ends.

## 4. Observation and action contract

**Images** (`uint8`, RGB; head camera size from `_camera_config.yml`, 320x240
for D435). The controller produces one `[H, W, 3]` frame per view; the policy
receives `[T, H, W, 3]`, with `T` set by its WireConfig (see "Serving your own
policy" in the [top-level README](../../../README.md#serving-your-own-policy)):

| Key | RoboTwin camera |
| --- | --- |
| `cam_high` | `head_camera` (always present) |
| `cam_left_wrist` | `left_camera` (if the task config collects wrist cameras) |
| `cam_right_wrist` | `right_camera` (same) |

**Instruction**: the episode instruction from step 2 above, sent to the policy
server when the worker opens the episode's session and set on every
observation.

**`qpos`** (default, 14-D state and action, `float32` state):

| Index | Part |
| --- | --- |
| 0-5 | left arm joints |
| 6 | left gripper (normalized, 0 closed - 1 open) |
| 7-12 | right arm joints |
| 13 | right gripper |

The state is RoboTwin's `joint_action/vector`; actions are absolute joint
targets passed unchanged to `take_action(action, action_type="qpos")`.

**`eef`** (16-D state and action): `[xyz(3), quat xyzw(4), gripper(1)]` for the
left arm, then the same for the right arm, in RoboTwin's world frame.

- Rotations use **OpenCV-style gripper axes**, not RoboTwin's link axes.
  RoboTwin's `endpose` (`[x, y, z, qw, qx, qy, qz]`) is right-multiplied by a
  fixed axis rotation (`_EEF_TO_OPENCV` in `data_wrapper.py`) and reordered to
  `xyzw`. Actions get the inverse conversion back to RoboTwin's axes and `wxyz`
  order before `take_action(action, action_type="ee")`, so a policy that returns
  the observed state as its action holds the current pose.
- The observation also carries `camera_extrinsic` (extra `Observation` kwarg): a
  `4x4` `T_world_camera` of the head camera with OpenCV optical axes (x right,
  y down, z forward), computed from RoboTwin's `cam2world_gl`. Policies that
  predict poses in the camera frame can use it to convert to the world frame.

The controller rejects actions whose last dimension is not 14 (`qpos`) or 16
(`eef`). A policy may return a single row or an `[N, D]` chunk.

## 5. Policy server

Start one server per worker. Worker `i` connects to
`ws://127.0.0.1:$((BASE_PORT + i))` (default base port 8765), or to
`--policy-url` when there is a single worker. The server must speak the direct
protocol of `policy/direct_server.py` (`hello` -> `ready` with `wire_config`,
then `infer` -> `action`). The simplest way is to wrap your model in a
`policy.policies.base_policy.BasePolicy` and serve it with
`python -m policy.serve_policy --policy my_pkg.policy:MyPolicy --port 8765`
(add `--policy-path DIR` if the package is not installed, and
`--policy-kwargs JSON` for constructor arguments). For Motubrain 2.0,
`python -m policy.policy_server --profile /path/to/robotwin.json` serves the
bundled adapter with `--action-type eef`, where `robotwin.json` is a copy of
`policy/profiles/robotwin.json` placed next to the released action statistics;
the [top-level README](../../../README.md#quick-start) links the
Motubrain 2.0 RoboTwin 2.0 guide with weights, environment and the full
evaluation command. The worker opens a new session, and so resets the policy, for every episode. The server's actions must
match `--action-type`.

`run_eval.sh --policy-cmd` can launch the servers for you: `{port}` and `{gpu}`
are substituted, and each runs with `CUDA_VISIBLE_DEVICES={gpu}` on the same GPU
as its worker. Otherwise the script waits up to `--policy-timeout` seconds for
servers you started yourself.

## 6. Running an evaluation

From the repository root:

```bash
RT=controllers/simulation/robotwin
export ROBOTWIN_DIR=/path/to/RoboTwin
export SIM_PYTHON=/path/to/envs/RoboTwin/bin/python

# print the plan without touching the simulator or a policy (no RoboTwin needed)
bash $RT/run_eval.sh --dry-run --tasks beat_block_hammer --num-episodes 1

# simulator-only smoke test: expert seed check + one rendered observation, no policy
bash $RT/run_eval.sh --sim-only --tasks beat_block_hammer,click_bell

# one task, two episodes, against a server you already started on port 8765
bash $RT/run_eval.sh --tasks beat_block_hammer --num-episodes 2 \
    --policy-url ws://127.0.0.1:8765

# all 50 tasks x 50 episodes on 8 GPUs, eef actions, servers launched by the script
bash $RT/run_eval.sh --num-workers 8 --action-type eef \
    --policy-cmd '/path/to/policy-env/bin/python -m policy.serve_policy --policy-path /path/to/my_code --policy my_pkg.policy:MyPolicy --port {port}'

# randomized scenes, unseen instructions
bash $RT/run_eval.sh --task-config demo_randomized --set instruction_type=unseen \
    --policy-url ws://127.0.0.1:8765
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--tasks A,B` / `--task NAME` | all 50 | Tasks; names are validated against `tasks.py` |
| `--num-episodes N` | 50 (1 with `--sim-only`) | Episodes per task |
| `--action-type qpos\|eef` | `qpos` | Action and state contract |
| `--task-config NAME` | config `task_config` (`demo_clean`) | File in `$ROBOTWIN_DIR/task_config/` |
| `--max-seed-attempts N` | unlimited | Cap on expert seeds tried per reset; without it the worker keeps trying new seeds until the expert solves one |
| `--num-workers N` | 1 | Parallel workers, one GPU each, sharing one task queue |
| `--gpu-offset N` | 0 | Worker `i` uses GPU `offset + i` |
| `--policy-url URL` | | Server URL; only with one worker, not with `--policy-cmd` |
| `--base-port P` | 8765 | Worker `i` uses `ws://127.0.0.1:(P + i)` |
| `--policy-cmd TEMPLATE` | | Server launch template (`{port}`, `{gpu}`) |
| `--policy-timeout S` | 1800 | Seconds to wait for servers to accept connections |
| `--output-dir DIR` | `outputs/sim/robotwin/<timestamp>` | Run directory (made absolute) |
| `--save-video` | off | One MP4 per episode |
| `--sim-only` | off | Run `reset_smoke.py` per task instead of an evaluation; no policy needed |
| `--set KEY=VALUE` | | Config override, repeatable |
| `--dry-run` | off | Print the planned commands and exit |

`--sim-only` runs the tasks one after another on GPU `--gpu-offset`, writes
`logs/reset_smoke_<task>.log` and exits non-zero if any task fails to reset.
That is the quickest check that Vulkan, curobo and the assets work. The script
raises the soft open-file limit (`ulimit -n`) before starting workers, as
RoboTwin's own scripts do.

Like RoboTwin's own `script/eval_policy.py`, a reset keeps trying new seeds
until the expert solves one, so every episode is evaluated on a solvable scene.
Two guards keep this from looping forever on a broken setup: if the same error
(not a plain planning failure) repeats for 3 seeds in a row, the reset raises an
environment error and the worker stops. With `--max-seed-attempts N`, a reset
that exhausts N seeds is recorded as a failed episode with an `error` field and
the worker moves on.

The worker also stops early, writing `results.json` first, when the policy's
action dimension does not match `--action-type`, when 3 episodes in a row fail
on the policy server (unreachable, timed out or raising), or when 10 episodes in
a row fail for any reason. Tasks it did not start stay in the queue for the
other workers, and `results_merged.json` lists the stopped worker under
`aborted_workers`. The thresholds are the worker options
`--max-consecutive-policy-errors` (default 3) and `--max-consecutive-errors`
(default 10); 0 disables a check.

### Running the worker by hand

`run_eval.sh` is a thin wrapper around `controllers.simulation.common.worker`.
To run one worker yourself, against a policy server already listening on port
8765:

```bash
export ROBOTWIN_DIR=/path/to/RoboTwin
export SIM_PYTHON=/path/to/envs/RoboTwin/bin/python
RWI=/path/to/RealWorldInference
RUN=/path/to/runs/robotwin_manual        # absolute: the worker runs in $ROBOTWIN_DIR

mkdir -p "$RUN"
printf '%s\n' beat_block_hammer click_bell > "$RUN/tasks.txt"   # one task per line
cp "$RUN/tasks.txt" "$RUN/task_queue.txt"                        # the worker empties its queue

cd "$ROBOTWIN_DIR"                       # RoboTwin loads ./assets and ./task_config
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$RWI" "$SIM_PYTHON" -m controllers.simulation.common.worker \
    --sim robotwin --policy-url ws://127.0.0.1:8765 \
    --queue "$RUN/task_queue.txt" --num-episodes 2 --output "$RUN/worker0" \
    --set action_type=qpos

PYTHONPATH="$RWI" "$SIM_PYTHON" -m controllers.simulation.common.results \
    --expected-tasks "$RUN/tasks.txt" --num-episodes 2 \
    --output "$RUN/results_merged.json" "$RUN"/worker*/results.json
```

The worker removes each task from the queue file as it takes it (under the lock
`<queue>.lock`, or `--lock`), so several workers can share one queue and the file
is empty afterwards: keep a copy, as above, to re-run or to check completeness.
Task names are not validated here; list them with
`python -m controllers.simulation.robotwin.tasks`. The worker writes
`<output>/results.json` after every task and exits with status 3 when it stops
early. Other options: `--set KEY=VALUE` (config fields, as in section 3),
`--save-video`, `--max-chunks N` (cap on policy requests per episode),
`--inference-timeout S` (default 600), `--max-consecutive-policy-errors N` and
`--max-consecutive-errors N`. The merge prints the average success rate and exits
non-zero unless the run is complete. `run_eval.sh` also raises `ulimit -n`; do the
same if you see `Too many open files`.

## 7. Outputs

| Path | Contents |
| --- | --- |
| `results_merged.json` | Average and per-task success rate, completeness check |
| `expected_tasks.txt` | Tasks the run was supposed to cover |
| `task_queue.txt` | Shared queue (empty after a finished run) |
| `worker<i>/results.json` | One worker's tasks and per-episode results (`success`, `steps`, `seed`, `instruction`, `chunks`, `time`, `error`) |
| `worker<i>/exec_videos/` | With `--save-video` |
| `logs/worker<i>.log`, `logs/policy<i>.log` | Worker and launched-server logs |
| `logs/reset_smoke_<task>.log` | With `--sim-only` |

A run is complete only when `results_merged.json` has `"complete": true` (every
expected task with exactly `--num-episodes` episodes). Otherwise `problems`
lists what is missing and the script exits non-zero.

## 8. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `robotwin_dir is not a directory: '${ROBOTWIN_DIR}'` | `ROBOTWIN_DIR` not exported (or pass `--set robotwin_dir=...`) |
| `Cannot import RoboTwin 'envs'` | Wrong checkout or wrong interpreter; set `SIM_PYTHON` to the RoboTwin env |
| `cannot import name 'CuroboPlanner'` / `No module named 'curobo'` | curobo not built; rerun the curobo step of `script/_install.sh` |
| `Failed to find Vulkan ICD file`, then a crash creating the renderer | NVIDIA Vulkan ICD/loader missing; see section 1 |
| `vk::PhysicalDevice::createDeviceUnique: ErrorExtensionNotPresent` in `SapienRenderer()` | The container exposes no graphics driver; set `NVIDIA_DRIVER_CAPABILITIES` to include `graphics` (or `all`) |
| `Segmentation fault` right after `Expert seed check start` | The image's Vulkan user-space stack does not support this GPU/driver. Use an image whose Vulkan stack matches the host driver and check `vulkaninfo --summary` inside it |
| `failed identically for 3 consecutive seeds; this is an environment problem` | Not a seed problem: the same error (renderer, assets, planner) hit every seed. Fix the error shown in the message |
| `missing pytorch3d` printed at startup | Harmless for evaluation; RoboTwin only uses pytorch3d for optional point-cloud features |
| `RoboTwin task_config not found` | `--task-config` names a file that is not in `$ROBOTWIN_DIR/task_config/` |
| `FileNotFoundError` under `assets/` or `cwd is ..., not robotwin_dir` warning | Assets not downloaded, or the worker was not started from `$ROBOTWIN_DIR` |
| Embodiment config points to another machine's path | Re-run `python script/update_embodiment_config_path.py` |
| `no solvable RoboTwin seed for <task> after N attempts` | Expert failed N seeds in a row under `--max-seed-attempts N`; raise or drop the cap, check the worker log for planner errors |
| `KeyError: 'left_endpose'` with `--action-type eef` | Task config has `data_type.endpose: false` |
| `No module named 'websockets'` in the worker log | `pip install -r controllers/simulation/requirements.txt` in the sim env |
| `action dim 14 does not match controller dim 16` (or the reverse) | Policy output does not match `--action-type` |
| `policy server ... is not reachable` | Server not started, wrong port, or slow model load (`--policy-timeout`) |
| CUDA out of memory | One worker per GPU; servers from `--policy-cmd` share their worker's GPU, so for large models start the servers yourself on other GPUs and use `--base-port` |
| `Too many open files` | Raise the hard `ulimit -n` limit |
| `"complete": false` | See `problems`, then the worker logs |
