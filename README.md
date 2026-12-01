# RealWorldInference

The robot sends camera frames and robot state to a policy server, then executes the actions it receives. Run the commands below from the repository root on the indicated machine.

To evaluate a policy in simulation (RoboTwin 2.0, RoboCasa365, RoboDojo) instead of on a robot, start with the [simulation quick start](#quick-start).

## Start the policy on the inference server

The included Motubrain 2.0 policy serves 25-dimensional end-effector actions for the Astribot S1. Place a Motubrain 2.0 checkout with training-style real-time chunking (RTC) support at `../Motubrain-2.0`. Install the dependencies in a CUDA-enabled Python environment.

```bash
python -m pip install -e '../Motubrain-2.0[geometry]' websockets opencv-python-headless
```

Download one complete model snapshot at a pinned Hub revision, including its `sampling.json` with the embedded `io_contract` object, and choose a GPU with `POLICY_GPU`. The launcher selects its Astribot contract by default.

```bash
export NEW_CHECKPOINT_PATH=/models/Motubrain2.0-SFT-Astribot-S1-4tasks
export MOTUBRAIN2_WAN_VAE=/path/to/Wan2.2_VAE.pth
export MOTUBRAIN2_WAN_CONFIG=/path/to/wan-vae-config   # Directory containing the matching config.json
export MOTUBRAIN2_TEXT_ENCODER=/path/to/t5gemma
export MOTUBRAIN2_DA3=/path/to/da3_large.safetensors
export MOTUBRAIN2_DA3_CONFIG=/path/to/da3_config.json

POLICY_PYTHON="$(command -v python)" POLICY_GPU=0 ./run_motubrain2_policy.sh
```

The GPU launcher reads the checkpoint-specific profile and normalization from that object. Select another robot with `MOTUBRAIN2_EMBODIMENT`. Before opening the WebSocket port, RWI verifies SHA-256 digests of the selected weight, profile and statistics, the controller shape, and the action mask produced by the actual codec against the independently published training mask. RWI also checks the checkpoint’s prompt template and reproduces its published example before serving. Send the raw task instruction in the session. Two equal-width action chunks can have different model masks. Mismatches report the extra and missing zero-based model slots. See [preflighting LeRobot, SGLang and vLLM](docs/motubrain2-backends.md).

For archived training weights without a `sampling.json`, use the Python policy server with `--profile PATH` to select their matching profile. The server logs a warning when it cannot verify the profile against the checkpoint. For an archived checkpoint under `ckpts/`, keep the matching training `config.yaml` in its parent. Under a contract, an explicitly selected profile or statistics file must match the release digest. The model snapshot supplies the sampler defaults; set `MOTUBRAIN2_MXFP8=1` for the launcher or use `--mxfp8` on the policy server to select the verified standalone quantized weights.

Astribot uses the [bundled head-camera calibration](policy/profiles/astribot_s1_head_rgbd.json). For a different camera mount, pass `--calibration PATH` or set `RWI_ASTRIBOT_HEAD_CAMERA_CALIB_PATH`.

Connect the robot once the server logs `Listening on ws://127.0.0.1:8765`.

## Connect the robot to the server

On the robot, open an SSH tunnel using the inference server's SSH user and hostname. Keep this terminal open while the robot is connected. If the tunnel is already running on port 8765, continue to the next step.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 user@server
```

## Start the robot slave

In a second terminal on the robot, use a Python environment that can import the robot SDK. Install the dependencies once, then set the task instruction for the session in the language used to train your policy.

```bash
python3 -m pip install -r slave-requirements.txt
read -r -p 'Task instruction: ' RWI_INSTRUCTION
export RWI_INSTRUCTION
```

**Astribot S1.** Load ROS Humble and the Astribot SDK, replacing the example SDK path with your installation path.

```bash
source /opt/ros/humble/setup.bash
source /path/to/astribot_sdk/env.sh
./run_slave.sh astribot_s1/eef_rtc
```

**Dual Piper.** Connect to a policy that returns 14-dimensional joint actions. Source the Piper ROS 2 workspace and start the drivers for both arms and all three cameras before running the slave.

```bash
./run_slave.sh piper/qpos_sync_pt3
```

The robot starts executing the task after the handshake succeeds. Press `Ctrl+C` to stop the slave. To change tasks, set `RWI_INSTRUCTION` to the new instruction and start the slave again.

## Evaluate a policy in simulation

`controllers/simulation/` runs closed-loop evaluation on three benchmarks. No policy model ships with this package. The simulators connect to a policy server that speaks the direct WebSocket protocol of `policy/direct_server.py`.

### Quick start

This walks through RoboTwin 2.0 on one Linux machine with an NVIDIA GPU. The simulator and the policy each get their own Python environment, and `run_eval.sh` starts both. For RoboCasa365, follow the same steps with its [README](controllers/simulation/robocasa365/README.md); RoboDojo works differently and is described in its own [README](controllers/simulation/robodojo/README.md).

**1. Get this repository.** It is not pip-installed anywhere; the scripts put it on `PYTHONPATH`.

```bash
git clone https://github.com/shengshu-ai/RealWorldInference.git
cd RealWorldInference
```

**2. Build the simulator environment.** Clone RoboTwin at the supported commit, install it with its own scripts, then add the one package the evaluation worker needs. Section 1 of the [RoboTwin README](controllers/simulation/robotwin/README.md#1-simulator-environment) has the details (Vulkan, curobo, about 16 GB of assets).

```bash
conda create -n RoboTwin python=3.10 -y && conda activate RoboTwin
git clone https://github.com/RoboTwin-Platform/RoboTwin.git /path/to/RoboTwin
cd /path/to/RoboTwin && git checkout 0aeea2d669c0f8516f4d5785f0aa33ba812c14b4
bash script/_install.sh && bash script/_download_assets.sh
pip install -r /path/to/RealWorldInference/controllers/simulation/requirements.txt
```

**3. Build the policy environment.** Install your model's dependencies, then the packages the policy server imports (Python 3.10 or newer).

```bash
conda create -n policy python=3.10 -y && conda activate policy
pip install "websockets>=15,<17" numpy opencv-python-headless pyyaml   # plus your model's packages
```

**4. Wrap your model.** Write a `BasePolicy` subclass that loads your model in `__init__`, stores the observation in `update_obs` and returns an action chunk from `get_action`; see [Serving your own policy](#serving-your-own-policy) for the contract and the action layout each simulator expects. To check the setup before plugging in a model, save the `HoldPolicy` example from that section as `/path/to/my_code/hold_policy.py`.

**5. Run the evaluation.** From the repository root, check the plan with `--dry-run`, then run one task for two episodes:

```bash
export ROBOTWIN_DIR=/path/to/RoboTwin
export SIM_PYTHON=/path/to/envs/RoboTwin/bin/python
POLICY_CMD='/path/to/envs/policy/bin/python -m policy.serve_policy --policy-path /path/to/my_code --policy hold_policy:HoldPolicy --port {port}'

bash controllers/simulation/robotwin/run_eval.sh --tasks beat_block_hammer --num-episodes 2 --policy-cmd "$POLICY_CMD" --dry-run
bash controllers/simulation/robotwin/run_eval.sh --tasks beat_block_hammer --num-episodes 2 --policy-cmd "$POLICY_CMD" --save-video
```

The run is finished when `outputs/sim/robotwin/<timestamp>/results_merged.json` contains `"complete": true`; per-episode results are in `worker0/results.json` and videos in `worker0/exec_videos/`. `HoldPolicy` keeps the robot still, so a success rate of 0 is expected. Then swap in your own policy (`--policy my_pkg.policy:MyPolicy --policy-kwargs '{...}'`) and drop `--tasks` and `--num-episodes` to run all 50 tasks with 50 episodes each; add `--num-workers N` to use N GPUs.

To serve your own model, subclass `policy.policies.base_policy.BasePolicy` (see "Serving your own policy" below) and start it from the repository root in your policy environment:

```bash
python -m policy.serve_policy \
    --policy-path /path/to/my_code \
    --policy my_pkg.policy:MyPolicy \
    --policy-kwargs '{"checkpoint": "/path/to/ckpt"}' \
    --port 8765
```

`--policy-path` adds a directory to `sys.path` so your package does not need to be installed, and `--policy-kwargs` (a JSON object) or `--policy-kwargs-file` (JSON or YAML) are passed to the constructor. The server loads the model before it opens the port, so an open port means it is ready. It binds to `127.0.0.1` by default; observations are unpickled, so do not expose the port on a network and use an SSH tunnel instead.

`policy/policy_server.py` serves the bundled Motubrain 2.0 adapter (`policy/policies/motubrain2/`; needs the Motubrain 2.0 package and model files). `--profile` selects the embodiment through the profile's `rwi` section (see `policy/policies/motubrain2/profile.py`):

- `policy/profiles/astribot_pt3.json`: historical Astribot S1 profile for checkpoints trained with its exact layout. The Astribot launcher uses each release's contract profile.
- `policy/profiles/robocasa365.json`: RoboCasa365, verified end to end. The [Motubrain 2.0 RoboCasa365 guide](https://github.com/shengshu-ai/Motubrain-2.0/blob/main/docs/benchmarks/robocasa365.md) covers weights, environment and the full command.
- `policy/profiles/robotwin.json`: RoboTwin 2.0 with `--action-type eef`. Copy it next to the released `rw_n2_q1.json` (in the downloaded bundle root) and pass that copy as `--profile`: Motubrain reads the action statistics from the profile's directory, and the server stops with a hint if they are missing. It uses the default four-step consistency sampler. The [Motubrain 2.0 RoboTwin 2.0 guide](https://github.com/shengshu-ai/Motubrain-2.0/blob/main/docs/benchmarks/robotwin.md) covers weights, environment and the full command.
- `policy/profiles/robodojo.json`: RoboDojo with `--action-type joint`, not yet run end to end. It needs `--sampler consistency --steps 4` and the released `action_stats.json` as `--action-stats`. The [Motubrain 2.0 RoboDojo guide](https://github.com/shengshu-ai/Motubrain-2.0/blob/main/docs/benchmarks/robodojo.md) covers weights, environments and the full command.

The released simulation checkpoints are on Hugging Face. Each guide above has the full command; in short:

| Benchmark | Weights | Download |
| --- | --- | --- |
| RoboCasa365 | [GensPI/Motubrain2.0-RoboCasa365](https://huggingface.co/GensPI/Motubrain2.0-RoboCasa365) | `hf download GensPI/Motubrain2.0-RoboCasa365 --local-dir /tmp/Motubrain2.0-RoboCasa365` |
| RoboTwin 2.0 | [GensPI/Motubrain2.0-RoboTwin2.0](https://huggingface.co/GensPI/Motubrain2.0-RoboTwin2.0) | `hf download GensPI/Motubrain2.0-RoboTwin2.0 --local-dir /tmp/Motubrain2.0-RoboTwin2.0` |
| RoboDojo | [GensPI/Motubrain2.0-RoboDojo](https://huggingface.co/GensPI/Motubrain2.0-RoboDojo) | `hf download GensPI/Motubrain2.0-RoboDojo --local-dir /tmp/Motubrain2.0-RoboDojo` |

Pass the downloaded directory to `--model`. RWI reads the embedded I/O contract and resolves its profile and normalization statistics from the same snapshot. See the [RoboDojo README](controllers/simulation/robodojo/README.md#motubrain-20-weights) for its full policy command.

All three also need the frozen encoders: the [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) (`--wan`), [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) (`--text-encoder`) and [DA3](https://huggingface.co/depth-anything/DA3-LARGE-1.1) (`--da3`).

In an evaluation, for archived simulation weights without a `sampling.json`, pass the server as the policy command (add `--wan-config` or `--da3-config` for original weight files, and `--action-stats` when the profile requires it):

```bash
--policy-cmd '/path/to/envs/policy/bin/python -m policy.policy_server --model /tmp/Motubrain2.0-RoboCasa365 --profile /path/to/RealWorldInference/policy/profiles/robocasa365.json --wan /path/to/vae --text-encoder /path/to/text-encoder --da3 /path/to/da3 --port {port}'
```

### Serving your own policy

**Lifecycle.** The simulators open one WebSocket session per episode. When a session starts (`hello`), the server calls `set_session_id(session_id)`, `reset()`, `set_instruction(instruction)` and `get_wire_config()` on your policy. For every request it then calls `update_obs(observation)` followed by `get_action()`. `get_action()` takes no arguments, so `update_obs` must keep the observation. The instruction sent with `hello` overwrites `observation.instruction` on every request. `BasePolicy.__init__` is abstract, so every subclass defines its own constructor, which receives the `--policy-kwargs`. `close()` is called once when the server shuts down (Ctrl+C or SIGTERM).

**Observation.**

- `observation.images[view]`: `uint8` RGB array of shape `[T, H, W, 3]`. The simulator controllers produce `[H, W, 3]` frames, and the worker (or the RoboDojo bridge) stacks them along `T` as the WireConfig asks. With the default `video_length: 1`, `T = 1` and the frame is the current one.
- `observation.state`: 1-D `float32` vector. View names and the state layout depend on the simulator; see section 4 of the [RoboTwin](controllers/simulation/robotwin/README.md#4-observation-and-action-contract) and [RoboCasa365](controllers/simulation/robocasa365/README.md#4-observation-and-action-contract) READMEs and "Observation and action contract" in the [RoboDojo](controllers/simulation/robodojo/README.md#observation-and-action-contract) README.
- `observation.kwargs`: extra fields. Always `obs_step` (request index in the session, from 0) and `obs_send_timestamp` (the client's `time.time()` at send), plus simulator-specific ones such as RoboTwin's `camera_extrinsic` with `--action-type eef`.

**Action.** Return `Action(action=array)` with a numeric array of shape `[N, D]` (a chunk of `N` steps) or `[D]` (one step). The worker executes the rows one simulator step each and drops the rest of the chunk once the episode succeeds or reaches its horizon; the next request follows the chunk. An empty chunk, more than two dimensions or a `D` that does not match the simulator raises `ActionContractError` and stops the worker; non-finite values fail the episode. The server converts torch-like tensors (`.detach().cpu().numpy()`) to NumPy and rejects non-numeric actions with an error message.

**WireConfig.** `get_wire_config()` returns a `utils.message.WireConfig` that tells the worker how to prepare observations:

| Field | Default | Meaning |
|---|---|---|
| `video_length` | `1` | Frames per view: `1` = current frame only, `N` = the last `N` stored frames, `-1` = every frame stored since the previous request |
| `video_action_rate` | `1` | With `video_length != 1`, store one frame every this many executed steps |
| `image_format` | `jpeg` | Wire encoding: `jpeg` (lossy), `png` (lossless) or `raw` (lossless, largest) |
| `jpeg_quality` | `95` | JPEG quality, 0-100 |

Keys under `executor.observation` in a simulator's config override the policy's values. RoboCasa365's `config.yaml` has that key; for RoboTwin pass for example `--set 'executor={observation: {image_format: png}}'`.

With `video_length != 1`, the first request of an episode carries one frame and `T` grows as frames are stored (there is no padding). A frame is stored after every `video_action_rate`-th executed step, and the current observation is not added on its own, so its images can be older than its state. If the newest image must match the state, return chunks whose length is a multiple of `video_action_rate`; the executor logs a warning otherwise.

**Limits.**

- One active session per server. A second client gets the retryable error `policy already has an active slave`, and the worker keeps retrying (every 5 s, up to 60 times for its first session and 6 times later), so start one server per worker.
- `--handshake-timeout` (default 30 s) bounds the wait for `hello` after a client connects; `--frame-timeout` (default 30 s) bounds the wait for an observation frame after its header and each send. Between requests the server waits without a limit.
- The worker waits `--inference-timeout` seconds (default 600) for the handshake reply, which includes `reset()`, and for every action. A timeout counts as a policy error.
- Observation frames are limited to 64 MiB (`MAX_FRAME_BYTES` in `policy/direct_server.py`). `image_format: raw` with `video_length: -1` and long chunks can exceed it.

**Minimal example.** This policy returns the current state as every action of a 10-step chunk, which holds the RoboTwin robot still (with `qpos` and `eef` actions alike). Save it as `/path/to/my_code/hold_policy.py` and serve it with `--policy-path /path/to/my_code --policy hold_policy:HoldPolicy`.

```python
import numpy as np

from policy.policies.base_policy import BasePolicy
from utils.message import Action, WireConfig


class HoldPolicy(BasePolicy):
    def __init__(self, chunk_size=10):  # BasePolicy.__init__ is abstract
        self.chunk_size = int(chunk_size)
        self.obs = None

    def reset(self):  # start of every session (episode)
        self.obs = None

    def get_wire_config(self):  # optional; these are the defaults
        return WireConfig(video_length=1, image_format="jpeg")

    def update_obs(self, observation):  # get_action() gets no arguments: keep it
        self.obs = observation

    def get_action(self):
        state = np.asarray(self.obs.state, dtype=np.float32)  # [D]
        return Action(action=np.tile(state, (self.chunk_size, 1)))  # [N, D]
```

### Running an evaluation

| Benchmark | Directory | How it connects |
|---|---|---|
| RoboTwin 2.0 | [`controllers/simulation/robotwin`](controllers/simulation/robotwin/README.md) | In-process SAPIEN controller and evaluation worker |
| RoboCasa365 | [`controllers/simulation/robocasa365`](controllers/simulation/robocasa365/README.md) | In-process MuJoCo controller and evaluation worker |
| RoboDojo | [`controllers/simulation/robodojo`](controllers/simulation/robodojo/README.md) | Bridge from RoboDojo's Isaac Sim client to the policy server |

RoboTwin and RoboCasa365 use one shared worker. That worker takes tasks from a file queue and opens one policy session per episode, and the policy server resets the policy at the start of each session. Each `publish_action` call advances the simulator one step. The worker stops executing an action chunk as soon as the episode succeeds or reaches its horizon.

Each benchmark directory also includes a `run_eval.sh` script. It builds the task queue, starts one worker per GPU, and merges the results into `results_merged.json`. The run finished only when that file contains `"complete": true`. With `--policy-cmd`, the script also starts one policy server per worker; `{port}` and `{gpu}` in the command are replaced automatically. Add `--dry-run` to print the planned commands without running them. A RoboTwin smoke test with one task and two episodes:

```bash
export ROBOTWIN_DIR=/path/to/RoboTwin                 # RoboTwin checkout
export SIM_PYTHON=/path/to/envs/RoboTwin/bin/python   # interpreter of the simulator environment
bash controllers/simulation/robotwin/run_eval.sh --tasks beat_block_hammer --num-episodes 2 \
    --policy-cmd '/path/to/policy-env/bin/python -m policy.serve_policy --policy-path /path/to/my_code --policy my_pkg.policy:MyPolicy --port {port}'
```

Use the absolute path of the policy environment's interpreter: the command runs in the shell that invoked `run_eval.sh`, which usually has the simulator environment active. Each command runs with `CUDA_VISIBLE_DEVICES={gpu}` and inherits a `PYTHONPATH` that starts with the repository root, so `-m policy.serve_policy` resolves from any working directory.

To run the worker without `run_eval.sh`, see "Running the worker by hand" in the [RoboTwin](controllers/simulation/robotwin/README.md#running-the-worker-by-hand) and [RoboCasa365](controllers/simulation/robocasa365/README.md#running-the-worker-by-hand) READMEs: the repository must be on `PYTHONPATH`, RoboTwin must run with its checkout as the working directory, and the worker empties its queue file as it goes.

### Environments

Simulation evaluation uses separate Python environments that talk only over WebSocket. The simulators pin NumPy, MuJoCo and other packages to versions that conflict with typical model stacks, so do not install a simulator into your policy environment. The environments exchange pickled `Observation` and `Action` messages, which load under both NumPy 1.x and 2.x.

| Environment | How to build it | What runs in it |
|---|---|---|
| Policy | Python 3.10 or newer: your model's dependencies plus `websockets>=15,<17`, `numpy`, `pyyaml` and `opencv-python-headless` | The policy server |
| Simulator (RoboTwin, RoboCasa365) | The simulator's upstream install guide, then `pip install -r controllers/simulation/requirements.txt` | The evaluation worker and the simulator |
| Isaac Sim (RoboDojo) | RoboDojo's upstream install guide, with nothing added | RoboDojo's own client |
| Bridge (RoboDojo) | `msgpack`, `msgpack-numpy`, `pydantic`, `h5py` and `websockets`. The policy environment can host it. | The RoboDojo bridge |

The RoboTwin and RoboCasa365 workers drive the simulator in-process, so they run inside the simulator environment. They import this repository through `PYTHONPATH`, which `run_eval.sh` sets, so nothing from this repository is pip-installed there. Their only new dependency is `websockets`; `numpy`, `pyyaml` and `opencv` already come with both simulators.

Each simulator's README lists the setup steps and the versions it was last tested with.

## License

This repository is licensed under [CC BY-NC-SA 4.0](LICENSE).

**Third-party components.** Third-party software, models and other materials are subject to their respective licenses and terms.
