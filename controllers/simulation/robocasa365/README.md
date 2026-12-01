# RoboCasa365 simulator adapter

Closed-loop evaluation of a policy on the [RoboCasa](https://robocasa.ai) 365-task
kitchen benchmark (robocasa 1.0.1, PandaOmron mobile manipulator, MuJoCo).

The adapter is a `SimulationRobot` (`controller.py`) driven by the generic
simulation worker (`controllers/simulation/common/worker.py`). The policy runs in
a separate process as a WebSocket policy server speaking the
`policy/direct_server.py` protocol. **No policy model is bundled**: bring any
server that implements that protocol.

```
policy server (your env, GPU)  <-- ws://127.0.0.1:PORT -->  worker (sim env, MuJoCo/EGL)
                                                             └─ RoboCasa365Robot
```

**Requirements**

- Linux with an NVIDIA GPU; last tested with driver 580.95.05.
- Headless rendering through EGL (`MUJOCO_GL=egl`, EGL/GL libraries from
  section 1). In a container, `NVIDIA_DRIVER_CAPABILITIES` must include
  `graphics` (or be `all`).
- Python 3.11 for the simulator environment.
- Disk: about 23 GB for the extracted kitchen assets, plus several GB of Python
  packages (robocasa's install also pulls in torch through lerobot).

## 1. Simulator environment

robocasa pins its own numpy, mujoco and robosuite versions and checks them at
import time, so give the simulator its own Python environment, separate from
your policy environment. Follow
[robocasa's installation guide](https://github.com/robocasa/robocasa#installation)
**at the supported commits**; in short:

```bash
# headless Linux only: OpenGL/EGL libraries, needed before any robocasa command
# (robocasa imports opencv, which needs libGL); the upstream guide does not list them
sudo apt-get install -y libegl1 libgl1 libglvnd0 libglib2.0-0

conda create -c conda-forge -n robocasa python=3.11 -y
conda activate robocasa

git clone https://github.com/ARISE-Initiative/robosuite
git -C robosuite checkout 5ce6643f3092639d08f7b0f90ed1c6a84f50552c   # master (1.5.2), see below
pip install -e ./robosuite

git clone https://github.com/robocasa/robocasa
git -C robocasa checkout f970a0aac4675a7e97ed5771cade4ade7044b2af    # 1.0.1, see below
pip install -e ./robocasa

python -m robocasa.scripts.setup_macros
yes | python -m robocasa.scripts.download_kitchen_assets   # ~23 GB on disk

# the RealWorldInference worker runs in this env too; it only adds websockets
pip install -r /path/to/RealWorldInference/controllers/simulation/requirements.txt
```

Use exactly these commits. robocasa reports version `1.0.1`, but its newest tag
(`v1.0`) is older, and robosuite must be master: 1.5.1 lacks
`robosuite.utils.mjcf_utils.get_elements`. robocasa's `setup.py` pins
`numpy==2.2.5` and `mujoco==3.3.1` and asserts them at import, so do not
upgrade either afterwards.

Notes:

- `download_kitchen_assets` asks for confirmation (`yes |` answers it) and says
  ~10 GB; the extracted kitchen assets take about 23 GB. They must live inside
  the robocasa checkout you import: a checkout with code but no
  `robocasa/models/assets` fails late, at scene or object loading.
- robocasa's `setup.py` also installs `lerobot==0.3.3` and `tianshou==0.4.10`,
  which pull in torch (< 2.8), torchvision and torchcodec, several GB in all.
  lerobot also adds `opencv-python-headless` next to robocasa's
  `opencv-python`; if `import cv2` breaks afterwards, uninstall both and
  reinstall `opencv-python`.
- On a headless machine rendering goes through EGL on the NVIDIA GPU
  (`run_eval.sh` sets `MUJOCO_GL=egl`). In a container, the NVIDIA runtime must
  expose the graphics driver (`NVIDIA_DRIVER_CAPABILITIES` including `graphics`,
  or `all`).
- This is the only environment the worker needs. Do not install
  RealWorldInference into it: `run_eval.sh` puts the repository on
  `PYTHONPATH`. Your policy server runs in its own environment (see the
  top-level README, "Environments").

**Last tested with** (2026-11-23, `CloseFridge`, 2 episodes):

| Component | Version |
| --- | --- |
| robocasa / robosuite | `f970a0aac4675a7e97ed5771cade4ade7044b2af` / `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` |
| Python / numpy / mujoco | 3.11.15 / 2.2.5 / 3.3.1 |
| scipy / gymnasium / opencv | 1.15.3 / 0.29.1 / 5.0.0 |
| websockets | 15.0.1 |
| Rendering | `MUJOCO_GL=egl` on an NVIDIA GPU, driver 580.95.05 |

## 2. Environment variables

| Variable | Meaning |
| --- | --- |
| `ROBOCASA365_DIR` | Optional robocasa checkout, put first on `sys.path` (unset = use the installed package) |
| `ROBOCASA365_ROBOSUITE_DIR` | Optional robosuite checkout, same rule |
| `SIM_PYTHON` | Interpreter `run_eval.sh` uses for workers, task listing and merging (default `python`) |
| `MUJOCO_GL` | `egl` for headless GPU rendering (`run_eval.sh` sets it) |
| `CUDA_VISIBLE_DEVICES`, `MUJOCO_EGL_DEVICE_ID` | Rendering GPU; `run_eval.sh` uses `CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_EGL_DEVICE_ID=0` |

robosuite checks `MUJOCO_EGL_DEVICE_ID` against the *physical* ids in
`CUDA_VISIBLE_DEVICES` at import time but its EGL context needs the *logical*
ordinal. `egl.py` switches to the physical id while robocasa is imported and
back to the logical one afterwards, so `CUDA_VISIBLE_DEVICES=3
MUJOCO_EGL_DEVICE_ID=0` works.

## 3. Config (`config.yaml`)

The controller's built-in defaults equal these values. Override any field per run
with `run_eval.sh --set key=value`.

| Field | Default | Meaning |
| --- | --- | --- |
| `robocasa365_dir`, `robosuite_dir` | `${ROBOCASA365_DIR}`, `${ROBOCASA365_ROBOSUITE_DIR}` | Optional checkouts; unset variables are ignored |
| `robots` | `PandaOmron` | robosuite robot |
| `split` | `pretrain` | `pretrain`, `target` or `all`; `create_env` derives objects and scenes from it |
| `task_set` | `target50` | Default `TASK_SET_REGISTRY` key for `run_eval.sh` |
| `camera_height`, `camera_width` | `256`, `256` | Render resolution |
| `flip_images` | `true` | Undo robosuite's bottom-up images |
| `randomize_cameras` | `false` | robocasa camera randomization |
| `proprio` | `base_relative` | State layout, see below |
| `max_steps` | `500` | Fallback horizon; the per-task horizon comes from `get_task_horizon` |
| `num_steps_wait` | `10` | Zero-action steps after reset to settle physics |
| `action_type` | `eef` | Controller contract field |
| `action_layout` | `ario_groot` | Policy action layout, see below |
| `base_and_mode_action` | `[0, 0, 0, 0, -1]` | Padding for 7-D arm actions with `action_layout: env` |
| `deterministic`, `seed` | `true`, `195` | One env seed per task gives a reproducible episode sequence |
| `rebuild_env_each_episode` | `false` | Rebuild the env every episode instead of once per task |
| `executor.observation` | `{}` | Overrides of the policy's WireConfig (`video_length`, `image_format`, ...) |

An episode ends when the task succeeds (success is latched: once achieved it
stays achieved) or after the task horizon in steps. Each `publish_action` call is
one simulator step.

## 4. Observation and action contract

**Images** (`uint8`, RGB, flipped upright by default). The controller produces
one `[H, W, 3]` frame per view; the policy receives `[T, H, W, 3]`, with `T` set
by its WireConfig (see "Serving your own policy" in the
[top-level README](../../../README.md#serving-your-own-policy)):

| Key | robosuite camera |
| --- | --- |
| `cam_agentview_left` | `robot0_agentview_left` |
| `cam_agentview_right` | `robot0_agentview_right` |
| `cam_eye_in_hand` | `robot0_eye_in_hand` |

**State** (`float32`):

- `base_relative` (16-D, robocasa's GR00T mapping):
  `[gripper_qpos(2), base_to_eef_pos(3), base_to_eef_quat(4), base_pos(3), base_quat(4)]`
- `absolute` (9-D, world frame): `[gripper_qpos(2), eef_pos(3), eef_quat(4)]`

**Instruction**: the episode's language instruction (`ep_meta["lang"]`), sent to
the policy server when the worker opens each episode's session.

**Action** (one row per step; a policy may return an `[N, D]` chunk):

- `ario_groot` (default, 12-D, ARIO GR00T PandaOmron layout):

  | Index | Part | Notes |
  | --- | --- | --- |
  | 0-2 | base motion x, y, yaw | |
  | 3 | torso | |
  | 4 | control mode | `< 0` arm, `>= 0` base (thresholded to ±1) |
  | 5-7 | eef delta position | OSC_POSE |
  | 8-10 | eef delta rotation | OSC_POSE |
  | 11 | gripper | `< 0` open, `>= 0` close (thresholded to ±1) |

  Parts are placed with the robot's own `create_action_vector`, so the env order
  is taken from the live controller, as in robocasa's GR00T evaluation.
- `env`: raw env order
  `[eef_pos(3), eef_rot(3), gripper(1), base_motion(4), control_mode(1)]` (12-D),
  or a 7-D arm action padded with `base_and_mode_action`.

## 5. Policy server

Start one server per worker. Worker `i` connects to
`ws://127.0.0.1:$((BASE_PORT + i))` (default base port 8765), or to `--policy-url`
when there is a single worker. The server must speak the direct protocol of
`policy/direct_server.py` (`hello` -> `ready` with `wire_config`, then `infer` ->
`action`); the simplest way is to wrap your model in a
`policy.policies.base_policy.BasePolicy` and serve it with
`python -m policy.serve_policy --policy my_pkg.policy:MyPolicy --port 8765`
(add `--policy-path DIR` if the package is not installed, and
`--policy-kwargs JSON` for constructor arguments). For Motubrain 2.0,
`python -m policy.policy_server --profile policy/profiles/robocasa365.json`
serves the bundled adapter; the [top-level README](../../../README.md#quick-start)
links the Motubrain 2.0 RoboCasa365 guide with weights, environment and the
full evaluation command. The server's actions must match `action_layout`.

`run_eval.sh --policy-cmd` can launch the servers for you: `{port}` and `{gpu}`
are substituted, and each runs with `CUDA_VISIBLE_DEVICES={gpu}`.

## 6. Running an evaluation

Run from the repository root (`run_eval.sh` itself can be invoked from any
directory; it locates the repo root and sets `PYTHONPATH`):

```bash
RC=controllers/simulation/robocasa365

# list task sets (needs the sim env)
python -m controllers.simulation.robocasa365.task_sets --list

# check the plan without touching the simulator or a policy
bash $RC/run_eval.sh --dry-run --tasks CloseFridge --num-episodes 1

# smoke test: one task, two episodes, a server you already started on port 8765
SIM_PYTHON=/path/to/envs/robocasa/bin/python \
bash $RC/run_eval.sh --tasks CloseFridge --num-episodes 2 \
    --policy-url ws://127.0.0.1:8765

# full target split on 8 GPUs, servers launched by the script
SIM_PYTHON=/path/to/envs/robocasa/bin/python \
bash $RC/run_eval.sh --task-set target50 --split target --num-workers 8 \
    --policy-cmd '/path/to/policy-env/bin/python -m policy.serve_policy --policy-path /path/to/my_code --policy my_pkg.policy:MyPolicy --port {port}'
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--task-set NAME` | config `task_set` | `TASK_SET_REGISTRY` key (`target50`, `atomic_seen`, `composite_seen`, `composite_unseen`, `pretrain50`, `all_tasks`, ...) |
| `--tasks A,B` | | Explicit tasks; overrides `--task-set` and skips the simulator-side task lister |
| `--split` | config `split` | `pretrain`, `target` or `all` |
| `--num-episodes` | 50 | Episodes per task |
| `--num-workers` | 1 | Parallel workers, one GPU each |
| `--gpu-offset` | 0 | Worker `i` renders on GPU `offset + i` |
| `--policy-url` | | Server URL; only with one worker |
| `--base-port` | 8765 | Worker `i` uses port `base + i` |
| `--policy-cmd` | | Server launch template (`{port}`, `{gpu}`) |
| `--policy-timeout` | 1800 | Seconds to wait for servers to accept connections |
| `--output-dir` | `outputs/sim/robocasa365/<timestamp>` | Run directory |
| `--save-video` | off | One MP4 per episode |
| `--set KEY=VALUE` | | Config override, repeatable |
| `--dry-run` | off | Print planned commands and exit |

The benchmark protocol evaluates `target50` (= `atomic_seen` + `composite_seen` +
`composite_unseen`) on `split: target` with 50 episodes per task; note the
shipped default split is `pretrain`, so pass `--split target` for that protocol.

The worker stops early, writing `results.json` first, when the policy's action
dimension does not match the configured layout, when 3 episodes in a row fail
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
export SIM_PYTHON=/path/to/envs/robocasa/bin/python
RWI=/path/to/RealWorldInference
RUN=/path/to/runs/robocasa365_manual

mkdir -p "$RUN"
printf '%s\n' CloseFridge > "$RUN/tasks.txt"            # one task per line
cp "$RUN/tasks.txt" "$RUN/task_queue.txt"                # the worker empties its queue

cd "$RWI"
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$RWI" \
"$SIM_PYTHON" -m controllers.simulation.common.worker \
    --sim robocasa365 --policy-url ws://127.0.0.1:8765 \
    --queue "$RUN/task_queue.txt" --num-episodes 2 --output "$RUN/worker0" \
    --set split=target

PYTHONPATH="$RWI" "$SIM_PYTHON" -m controllers.simulation.common.results \
    --expected-tasks "$RUN/tasks.txt" --num-episodes 2 \
    --extra-summary controllers.simulation.robocasa365.task_sets:subset_summary \
    --output "$RUN/results_merged.json" "$RUN"/worker*/results.json
```

The worker removes each task from the queue file as it takes it (under the lock
`<queue>.lock`, or `--lock`), so several workers can share one queue and the file
is empty afterwards: keep a copy, as above, to re-run or to check completeness.
`--extra-summary` adds the `by_subset` breakdown. The worker writes
`<output>/results.json` after every task and exits with status 3 when it stops
early. Other options: `--set KEY=VALUE` (config fields, as in section 3),
`--save-video`, `--max-chunks N` (cap on policy requests per episode),
`--inference-timeout S` (default 600), `--max-consecutive-policy-errors N` and
`--max-consecutive-errors N`. The merge prints the average success rate and exits
non-zero unless the run is complete.

## 7. Outputs

| Path | Contents |
| --- | --- |
| `results_merged.json` | Average and per-task success, `by_subset` breakdown, completeness check |
| `tasks_expected.txt` | Tasks the run was supposed to cover |
| `task_queue.txt` | Shared queue (empty after a finished run) |
| `worker<i>/results.json` | One worker's tasks and per-episode results |
| `worker<i>/exec_videos/` | With `--save-video` |
| `logs/worker<i>.log`, `logs/policy<i>.log` | Worker and launched-server logs |

A run is complete only when `results_merged.json` has `"complete": true` (every
expected task with exactly `--num-episodes` episodes). `by_subset` groups tasks by
`atomic_seen` / `composite_seen` / `composite_unseen` (unweighted mean over tasks),
with anything else under `other`. Reprint the table with
`python -m controllers.simulation.robocasa365.task_sets --report results_merged.json`.

## 8. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `ImportError: RoboCasa365 needs robocasa 1.0.1 ...` | Wrong interpreter; set `SIM_PYTHON` or the checkout variables |
| `has no ATOMIC_TASK_DATASETS; this looks like robocasa v0.2` | Old robocasa checkout |
| Import error for `robosuite.utils.mjcf_utils.get_elements` | robosuite 1.5.1 instead of master (1.5.2) |
| `AssertionError` on the numpy or mujoco version | Something upgraded them after install; reinstall `numpy==2.2.5 mujoco==3.3.1` |
| `FileNotFoundError: .../models/assets/...xml` | Assets not downloaded into the imported robocasa (often a non-editable install) |
| `'NoneType' object has no attribute 'eglQueryString'` or `libEGL.so.1` missing | Install the EGL packages; set `MUJOCO_GL=egl` |
| robosuite rejects `MUJOCO_EGL_DEVICE_ID` | Use `CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_EGL_DEVICE_ID=0` |
| `No module named 'websockets'` in the worker log | `pip install -r controllers/simulation/requirements.txt` in the sim env |
| `action dim 7 does not match controller dim 12` | Policy output does not match `action_layout` |
| `policy server ... is not reachable` | Server not started, wrong port, or slow model load (`--policy-timeout`) |
| `by_subset_error` in the merged file | The merge ran without robocasa importable; use the sim interpreter |
| `"complete": false` | See `problems`, `missing_tasks`, `wrong_episode_count`, then worker logs |
