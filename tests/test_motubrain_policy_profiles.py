"""Motubrain2Policy driven by profiles, without loading a model.

Needs torch. When the Motubrain 2.0 package is importable (for example with
``PYTHONPATH=../Motubrain-2.0``), the RoboCasa365 requests are checked against
Motubrain's real input contract: its ``RawProcessor.encode`` (view preparation,
frame counts, sparse history) and ``RobotActionProfile.decode`` run on the
adapter's payload, and only the Wan, T5 and DA3 encoders are stubbed (the same
holds for RoboDojo, with synthetic action normalization). RoboTwin observations
come from the real RoboTwin ``ObservationWrapper`` (``--action-type eef``), and
Motubrain decodes the camera-relative EEF chunk with the observed state and
head-camera transform. Otherwise
minimal stand-ins are registered and only the adapter logic is tested.
"""

import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - depends on the environment
    torch = None

from utils.message import Observation

ROOT = Path(__file__).resolve().parents[1]
ASTRIBOT = ROOT / "policy/profiles/astribot_pt3.json"
ROBOCASA = ROOT / "policy/profiles/robocasa365.json"
ROBOCASA_CAMERAS = ("cam_agentview_left", "cam_agentview_right", "cam_eye_in_hand")
ROBODOJO = ROOT / "policy/profiles/robodojo.json"
ROBODOJO_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ROBOTWIN = ROOT / "policy/profiles/robotwin.json"
ROBOTWIN_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def _scipy_available():
    try:
        from scipy.spatial.transform import Rotation

        Rotation.from_quat([0.0, 0.0, 0.0, 1.0]).as_matrix()
    except Exception:
        return False
    return True


HAS_SCIPY = _scipy_available()


def _real_motubrain():
    try:
        raw = importlib.import_module("motubrain2.data.raw")
        robot = importlib.import_module("motubrain2.data.robot")
        importlib.import_module("motubrain2.inference.rtc")
    except ImportError:
        return None
    return SimpleNamespace(RawProcessor=raw.RawProcessor, RobotActionProfile=robot.RobotActionProfile)


def _install_stubs():
    """Stand-ins for the motubrain2 names the adapter imports at module level."""
    from dataclasses import dataclass

    @dataclass
    class TrainRTC:
        anchor: object
        future: object
        delay: int

    @dataclass(frozen=True)
    class SparseHistory:  # same selection rule as motubrain2.data.history
        encoding: str
        frame_stride: int

        @property
        def rgb_frames(self):
            return 5 if self.encoding == "causal_5_to_2" else 9

        def indices(self, current):
            back = range(self.rgb_frames - 1, 0, -1)
            return [0, *(max(0, current - n * self.frame_stride) for n in back)]

    modules = {name: types.ModuleType(name) for name in (
        "motubrain2", "motubrain2.inference", "motubrain2.inference.rtc",
        "motubrain2.inference.policy", "motubrain2.data", "motubrain2.data.history")}
    modules["motubrain2.inference.rtc"].TrainRTC = TrainRTC
    modules["motubrain2.inference.policy"].RawPolicy = object
    modules["motubrain2.data.history"].SparseHistory = SparseHistory
    for name, module in modules.items():
        sys.modules.setdefault(name, module)
    return SparseHistory


class _VideoStub:
    """Stands in for WanVideoEncoder; records what Motubrain's encoder received."""

    temporal_stride = 4

    def __init__(self):
        self.calls = []

    def encode_views(self, clips, **kwargs):
        self.calls.append((clips, kwargs))
        return {
            "video": torch.zeros(1, 2),
            "video_positions": torch.zeros(1, 3, dtype=torch.int64),
            "observed": torch.ones(1, dtype=torch.bool),
            "view_ids": torch.zeros(1, dtype=torch.int64),
        }


class _TextStub:
    def __init__(self):
        self.prompts = []

    def encode(self, prompt):
        self.prompts.append(prompt)
        return {"text": torch.zeros(1, 2), "text_valid": torch.ones(1, dtype=torch.bool)}


class RealContractRawPolicy:
    """Runs Motubrain's real RawProcessor.encode and action decode, no model."""

    def __init__(self, mb, profile_path, *, action_dim=12, normalization=None):
        profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        config = SimpleNamespace(video_dim=2, text_dim=2, action_dim=action_dim, view_count=3,
                                 feature_layers=(), null_text_length=4096)
        action_spec = dict(profile["action"])
        if normalization is not None:
            action_spec["normalization"] = normalization
        actions = mb.RobotActionProfile(action_spec, config.action_dim,
                                        base_dir=Path(profile_path).parent)
        self.video, self.text = _VideoStub(), _TextStub()
        self.processor = mb.RawProcessor(config, profile, actions, self.video, self.text, None)
        self.payloads = []

    def reset(self):
        pass

    def predict(self, observation, *, rtc=None):
        self.payloads.append(observation)
        example = self.processor.encode(observation)  # raises on any contract violation
        steps, width = example["action_valid"].shape
        decoded, valid = self.processor.actions.decode(
            torch.zeros(steps, width), example["action_valid"], **self.processor.pose(observation))
        return {"decoded_action": decoded, "decoded_valid": valid}


class StubRawPolicy:
    def __init__(self, *, wire_dim, action_steps, observed_frames=1, sparse_history=None):
        self.processor = SimpleNamespace(
            actions=SimpleNamespace(wire_dim=wire_dim), action_steps=action_steps,
            observed_frames=observed_frames, sparse_history=sparse_history)
        self.shape = (action_steps, wire_dim)
        self.payloads = []

    def reset(self):
        pass

    def predict(self, observation, *, rtc=None):
        self.payloads.append(observation)
        return {"decoded_action": torch.zeros(*self.shape),
                "decoded_valid": torch.ones(*self.shape, dtype=torch.bool)}


def _robocasa_obs(first_index, count, size=(32, 40)):
    """``count`` frames whose pixels equal their episode frame index."""
    frames = np.stack([np.full((*size, 3), (first_index + i) % 256, dtype=np.uint8)
                       for i in range(count)])
    return Observation({name: frames.copy() for name in ROBOCASA_CAMERAS},
                       state=np.zeros(16, dtype=np.float32),
                       instruction="Close the fridge door.", timestamp=1.0)


def _robodojo_obs(first_index, count, size=(32, 40)):
    frames = np.stack([np.full((*size, 3), (first_index + i) % 256, dtype=np.uint8)
                       for i in range(count)])
    return Observation({name: frames.copy() for name in ROBODOJO_CAMERAS},
                       state=np.zeros(14, dtype=np.float32),
                       instruction="Lift the cup.", timestamp=1.0)


def _synthetic_normalization(dim=55):
    """center/scale from a synthetic per-dimension range (as stats.py writes them)."""
    low = [-1.0 - 0.01 * i for i in range(dim)]
    high = [0.5 + 0.02 * i for i in range(dim)]
    return {"center": [(lo + hi) / 2 for lo, hi in zip(low, high)],
            "scale": [(hi - lo) / 2 for lo, hi in zip(low, high)], "epsilon": 1e-6}


# Head camera of the synthetic RoboTwin scene: OpenGL cam2world, tilted and shifted.
def _robotwin_cam2world_gl():
    from scipy.spatial.transform import Rotation

    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.5, 1.2]).as_matrix()
    pose[:3, 3] = [0.1, -0.6, 1.3]
    return pose.astype(np.float32)


def _robotwin_raw(head_size=(240, 320), wrist_size=(240, 320)):
    """A RoboTwin ``get_obs()`` dict as the simulator returns it (wxyz endposes)."""
    def rgb(size, value):
        return np.full((*size, 3), value, dtype=np.uint8)

    return {
        "observation": {
            "head_camera": {"rgb": rgb(head_size, 10), "cam2world_gl": _robotwin_cam2world_gl()},
            "left_camera": {"rgb": rgb(wrist_size, 20)},
            "right_camera": {"rgb": rgb(wrist_size, 30)},
        },
        "joint_action": {"vector": np.zeros(14, dtype=np.float32)},
        "endpose": {
            "left_endpose": [-0.3, -0.1, 0.9, 0.9238795, 0.0, 0.3826834, 0.0],
            "left_gripper": 0.2,
            "right_endpose": [0.3, -0.1, 0.95, 0.7071068, 0.0, 0.0, 0.7071068],
            "right_gripper": 1.0,
        },
    }


_ROBOTWIN_OFFSET = (0.01, -0.02, 0.03)  # camera-frame translation encoded in the centers


def _robotwin_normalization(dim=55):
    """Centers that decode a zero model output to a known camera-frame motion.

    Each EEF slot gets translation ``_ROBOTWIN_OFFSET`` and identity rot6d, so
    Motubrain must return ``state_xyz + R_world_camera @ offset`` with the
    observed orientation; the grippers decode to 0.25 and 0.75.
    """
    center = [0.0] * dim
    for start in (7, 24):
        center[start:start + 9] = [*_ROBOTWIN_OFFSET, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    center[16], center[33] = 0.25, 0.75
    return {"center": center, "scale": [0.5] * dim, "epsilon": 1e-6}


@unittest.skipIf(torch is None, "Motubrain2Policy needs torch")
class ProfileDrivenPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mb = _real_motubrain()
        cls.SparseHistory = None
        if cls.mb is None:
            cls.SparseHistory = _install_stubs()
        else:
            cls.SparseHistory = importlib.import_module("motubrain2.data.history").SparseHistory
        cls.module = importlib.import_module("policy.policies.motubrain2.policy")

    def robocasa_backend(self):
        if self.mb is not None:
            return RealContractRawPolicy(self.mb, ROBOCASA)
        return StubRawPolicy(wire_dim=12, action_steps=72,
                             sparse_history=self.SparseHistory("causal_5_to_2", 3))

    def robodojo_backend(self):
        if self.mb is not None:
            return RealContractRawPolicy(self.mb, ROBODOJO, action_dim=55,
                                         normalization=_synthetic_normalization())
        return StubRawPolicy(wire_dim=14, action_steps=32,
                             sparse_history=self.SparseHistory("causal_9_to_3", 16))

    # --- RoboCasa365 -------------------------------------------------------

    def test_robocasa365_sparse_history_requests(self):
        backend = self.robocasa_backend()
        policy = self.module.Motubrain2Policy(raw_policy=backend, profile=ROBOCASA)
        wire = policy.get_wire_config()
        self.assertEqual((wire.video_length, wire.video_action_rate, wire.image_format), (-1, 6, "raw"))

        # First request: one seeded frame; then 12 stored frames per 72-step chunk.
        expected_current = []
        sent = 0
        for count in (1, 12, 12, 12):
            policy.update_obs(_robocasa_obs(sent, count))
            action = policy.get_action()
            sent += count
            expected_current.append(sent - 1)
            self.assertEqual(action.action.shape, (72, 12))

        sparse = self.SparseHistory("causal_5_to_2", 3)
        for payload, current in zip(backend.payloads, expected_current):
            self.assertEqual(payload["instruction"], "Close the fridge door.")
            self.assertNotIn("state", payload)              # 16-D state is not an action reference
            self.assertNotIn("camera_extrinsic", payload)
            self.assertEqual(set(payload["cameras"]), set(ROBOCASA_CAMERAS))
            for name in ROBOCASA_CAMERAS:
                current_clip = payload["cameras"][name]
                history_clip = payload["history_cameras"][name]
                self.assertEqual(tuple(current_clip.shape), (1, 32, 40, 3))
                self.assertEqual(current_clip.dtype, torch.uint8)
                self.assertEqual(int(current_clip[0, 0, 0, 0]), current % 256)
                self.assertEqual([int(f[0, 0, 0]) for f in history_clip],
                                 [i % 256 for i in sparse.indices(current)])

        if self.mb is not None:  # Motubrain's own encoder accepted every request
            clips, kwargs = backend.video.calls[-1]
            self.assertIn("history_clips", kwargs)
            self.assertEqual([len(c) for c in clips], [1, 1, 1])
            self.assertEqual([len(c) for c in kwargs["history_clips"]], [5, 5, 5])
            self.assertEqual(kwargs["latent_frames"], 4)

    def test_robocasa365_episode_reset_and_long_episodes(self):
        backend = self.robocasa_backend()
        policy = self.module.Motubrain2Policy(raw_policy=backend, profile=ROBOCASA)
        sent = 0
        policy.update_obs(_robocasa_obs(0, 1))
        policy.get_action()
        sent = 1
        for _ in range(30):  # 361 frames: older frames are dropped, selection stays exact
            policy.update_obs(_robocasa_obs(sent, 12))
            policy.get_action()
            sent += 12
        history = backend.payloads[-1]["history_cameras"]["cam_eye_in_hand"]
        sparse = self.SparseHistory("causal_5_to_2", 3)
        self.assertEqual([int(f[0, 0, 0]) for f in history],
                         [i % 256 for i in sparse.indices(sent - 1)])

        policy.reset()  # new episode: frame 0 is the next observation
        policy.update_obs(_robocasa_obs(200, 1))
        policy.get_action()
        payload = backend.payloads[-1]
        self.assertEqual(int(payload["cameras"]["cam_eye_in_hand"][0, 0, 0, 0]), 200)
        self.assertEqual([int(f[0, 0, 0]) for f in payload["history_cameras"]["cam_eye_in_hand"]],
                         [200] * 5)

    def test_robocasa365_rejects_wrong_inputs(self):
        policy = self.module.Motubrain2Policy(raw_policy=self.robocasa_backend(), profile=ROBOCASA)
        obs = _robocasa_obs(0, 1)
        obs.state = np.zeros(12, dtype=np.float32)
        policy.update_obs(obs)
        with self.assertRaisesRegex(ValueError, "16-D state"):
            policy.get_action()
        obs = _robocasa_obs(0, 1)
        del obs.images["cam_eye_in_hand"]
        policy.update_obs(obs)
        with self.assertRaisesRegex(ValueError, "cam_eye_in_hand"):
            policy.get_action()
        obs = _robocasa_obs(0, 2)
        obs.images["cam_eye_in_hand"] = obs.images["cam_eye_in_hand"][:1]
        policy.update_obs(obs)
        with self.assertRaisesRegex(ValueError, "same number of new frames"):
            policy.get_action()

    def test_checkpoint_must_match_profile(self):
        with self.assertRaisesRegex(ValueError, "72 actions of 12"):
            self.module.Motubrain2Policy(
                raw_policy=StubRawPolicy(wire_dim=12, action_steps=24), profile=ROBOCASA)
        with self.assertRaisesRegex(ValueError, "sparse_history"):
            self.module.Motubrain2Policy(
                raw_policy=StubRawPolicy(wire_dim=12, action_steps=72), profile=ROBOCASA)
        with self.assertRaisesRegex(ValueError, "single-frame"):
            self.module.Motubrain2Policy(
                raw_policy=StubRawPolicy(wire_dim=25, action_steps=24, observed_frames=2),
                profile=ASTRIBOT, calibration_path="unused.json")

    # --- RoboDojo ---------------------------------------------------------

    def test_robodojo_sparse_history_requests(self):
        backend = self.robodojo_backend()
        policy = self.module.Motubrain2Policy(raw_policy=backend, profile=ROBODOJO)
        wire = policy.get_wire_config()
        self.assertEqual((wire.video_length, wire.video_action_rate, wire.image_format), (-1, 1, "raw"))

        # First request: one seeded frame; then 32 stored frames per 32-step chunk.
        expected_current = []
        sent = 0
        for count in (1, 32, 32, 32, 32, 32):
            policy.update_obs(_robodojo_obs(sent, count))
            action = policy.get_action()
            sent += count
            expected_current.append(sent - 1)
            self.assertEqual(action.action.shape, (32, 14))

        sparse = self.SparseHistory("causal_9_to_3", 16)
        for payload, current in zip(backend.payloads, expected_current):
            self.assertTrue(payload["instruction"].startswith("指令：Lift the cup.\n本体：Arx X5。"))
            self.assertNotIn("state", payload)
            self.assertNotIn("camera_extrinsic", payload)
            self.assertEqual(set(payload["cameras"]), set(ROBODOJO_CAMERAS))
            for name in ROBODOJO_CAMERAS:
                current_clip = payload["cameras"][name]
                history_clip = payload["history_cameras"][name]
                self.assertEqual(tuple(current_clip.shape), (1, 32, 40, 3))
                self.assertEqual(int(current_clip[0, 0, 0, 0]), current % 256)
                self.assertEqual(len(history_clip), 9)
                self.assertEqual([int(f[0, 0, 0]) for f in history_clip],
                                 [i % 256 for i in sparse.indices(current)])

        if self.mb is not None:  # Motubrain's own encoder and decoder accepted every request
            clips, kwargs = backend.video.calls[-1]
            self.assertEqual([len(c) for c in clips], [1, 1, 1])
            self.assertEqual([len(c) for c in kwargs["history_clips"]], [9, 9, 9])
            self.assertEqual(kwargs["latent_frames"], 3)
            self.assertEqual(len(backend.video.calls), len(expected_current))
            # The synthetic normalization reached the decoder: zero model output -> centers.
            center = _synthetic_normalization()["center"]
            wire_slots = [*range(0, 6), 16, *range(17, 23), 33]  # qpos6 + gripper per arm
            np.testing.assert_allclose(action.action[0], [center[i] for i in wire_slots],
                                       rtol=1e-5, atol=1e-6)

    # --- RoboTwin 2.0 (eef) -------------------------------------------------

    def robotwin_backend(self):
        if self.mb is not None:
            return RealContractRawPolicy(self.mb, ROBOTWIN, action_dim=55,
                                         normalization=_robotwin_normalization())
        return StubRawPolicy(wire_dim=16, action_steps=24)

    @unittest.skipUnless(HAS_SCIPY, "the RoboTwin eef wrapper needs scipy")
    def test_robotwin_eef_requests_and_decode(self):
        from controllers.simulation.robotwin.data_wrapper import ObservationWrapper
        from scipy.spatial.transform import Rotation

        backend = self.robotwin_backend()
        policy = self.module.Motubrain2Policy(raw_policy=backend, profile=ROBOTWIN)
        wire = policy.get_wire_config()
        self.assertEqual((wire.video_length, wire.video_action_rate, wire.image_format), (1, 2, "raw"))

        observation = ObservationWrapper.wrap(_robotwin_raw(), action_type="eef")
        observation.instruction = "Beat the block with the hammer."
        policy.update_obs(observation)
        action = policy.get_action()
        self.assertEqual(action.action.shape, (24, 16))

        payload = backend.payloads[-1]
        self.assertEqual(payload["instruction"], "Beat the block with the hammer.")
        self.assertEqual(set(payload["cameras"]), set(ROBOTWIN_CAMERAS))
        for name in ROBOTWIN_CAMERAS:
            self.assertEqual(tuple(payload["cameras"][name].shape)[0], 1)
            self.assertEqual(payload["cameras"][name].dtype, torch.uint8)
        self.assertNotIn("history_cameras", payload)
        np.testing.assert_allclose(payload["state"], observation.state)
        camera = payload["camera_extrinsic"]
        np.testing.assert_allclose(camera, _robotwin_cam2world_gl() @ np.diag([1.0, -1.0, -1.0, 1.0]),
                                   atol=1e-6)

        if self.mb is None:
            return
        # Motubrain's own encoder accepted the request: 4 latents, 1 observed frame,
        # and its view preparation produced the profile's area-resized grids.
        clips, kwargs = backend.video.calls[-1]
        self.assertEqual(kwargs["latent_frames"], 4)
        self.assertEqual(kwargs["observed_frames"], 1)
        self.assertEqual([tuple(c.shape[:2]) for c in clips], [(1, 3)] * 3)
        for clip, area in zip(clips, (120000, 30000, 30000)):
            height, width = clip.shape[-2:]
            self.assertEqual((height % 16, width % 16), (0, 0))
            self.assertLess(abs(height * width - area) / area, 0.1)
        # Decoded chunk: camera-frame offset mapped back to the world frame, the
        # observed orientation kept, unit quaternions and the gripper centers.
        state = observation.state.astype(np.float64)
        offset = camera[:3, :3] @ np.asarray(_ROBOTWIN_OFFSET)
        for arm, gripper in ((0, 0.25), (8, 0.75)):
            np.testing.assert_allclose(action.action[:, arm:arm + 3],
                                       np.broadcast_to(state[arm:arm + 3] + offset, (24, 3)),
                                       atol=1e-5)
            quats = action.action[:, arm + 3:arm + 7].astype(np.float64)
            np.testing.assert_allclose(np.linalg.norm(quats, axis=1), 1.0, atol=1e-5)
            observed = Rotation.from_quat(state[arm + 3:arm + 7])
            for quat in quats:
                angle = (Rotation.from_quat(quat) * observed.inv()).magnitude()
                self.assertLess(angle, 1e-4)
            np.testing.assert_allclose(action.action[:, arm + 7], gripper, atol=1e-6)

    @unittest.skipUnless(HAS_SCIPY, "the RoboTwin eef wrapper needs scipy")
    def test_robotwin_rejects_wrong_inputs(self):
        from controllers.simulation.robotwin.data_wrapper import ObservationWrapper

        policy = self.module.Motubrain2Policy(raw_policy=self.robotwin_backend(), profile=ROBOTWIN)
        qpos = ObservationWrapper.wrap(_robotwin_raw(), action_type="qpos")  # 14-D, no camera
        qpos.instruction = "Beat the block with the hammer."
        policy.update_obs(qpos)
        with self.assertRaisesRegex(ValueError, "16-D state"):
            policy.get_action()
        observation = ObservationWrapper.wrap(_robotwin_raw(), action_type="eef")
        observation.instruction = "Beat the block with the hammer."
        observation.kwargs.pop("camera_extrinsic")
        policy.update_obs(observation)
        with self.assertRaisesRegex(ValueError, "camera_extrinsic"):
            policy.get_action()
        observation = ObservationWrapper.wrap(_robotwin_raw(), action_type="eef")
        observation.instruction = "Beat the block with the hammer."
        del observation.images["cam_left_wrist"]
        policy.update_obs(observation)
        with self.assertRaisesRegex(ValueError, "cam_left_wrist"):
            policy.get_action()

    def test_robotwin_released_statistics_layout(self):
        """The profile's ``file`` normalization loads a rw_n2_q1.json-shaped file.

        The released file holds, under ``aloha_agilex.action_norm``, ``global``
        (55 values) and ``stepwise`` (24 x 55) bounds per quantile. Synthetic
        bounds with that layout sit beside a copy of the profile, as users keep
        the profile beside the released statistics.
        """
        if self.mb is None:
            self.skipTest("needs the Motubrain 2.0 package")
        steps, dim = 24, 55
        glob_low = np.linspace(-1.0, 0.0, dim)
        step_low = np.linspace(-2.0, -1.0, steps * dim).reshape(steps, dim)
        bounds = {
            "global": {"q99": {"action_min": glob_low.tolist(), "action_max": (glob_low + 2).tolist()}},
            "stepwise": {"q99": {"action_min": step_low.tolist(), "action_max": (step_low + 4).tolist()}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "profile.json"
            profile.write_text(ROBOTWIN.read_text(encoding="utf-8"), encoding="utf-8")
            (Path(tmp) / "rw_n2_q1.json").write_text(
                json.dumps({"aloha_agilex": {"action_norm": bounds}}), encoding="utf-8")
            spec = json.loads(profile.read_text(encoding="utf-8"))["action"]
            actions = self.mb.RobotActionProfile(spec, dim, base_dir=profile.parent)
        used = [*range(7, 17), *range(24, 34)]
        self.assertEqual(actions.wire_dim, 16)
        self.assertEqual(sorted(torch.nonzero(actions.normalized[0]).flatten().tolist()), used)
        self.assertEqual(tuple(actions.center.shape), (steps, dim))
        # Camera-relative EEF slots use stepwise bounds; absolute grippers use global ones.
        np.testing.assert_allclose(actions.center[:, 7].numpy(), step_low[:, 7] + 2, atol=1e-6)
        np.testing.assert_allclose(actions.center[:, 16].numpy(), glob_low[16] + 1, atol=1e-6)
        np.testing.assert_allclose(actions.scale[:, 16].numpy(), 1.0, atol=1e-6)
        self.assertEqual(actions.clip, [-5, 5])

    # --- Astribot (unchanged behaviour) ------------------------------------

    def test_astribot_payload_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            calibration = Path(tmp) / "camera.json"
            calibration.write_text(json.dumps({"matrix": np.eye(4).tolist()}))
            backend = StubRawPolicy(wire_dim=25, action_steps=24)
            # No profile argument: the bundled Astribot profile is the default.
            policy = self.module.Motubrain2Policy(raw_policy=backend, calibration_path=calibration)
            policy.set_instruction(" 抓取 盘子 ")
            images = {name: np.zeros((1, 2, 3, 3), dtype=np.uint8)
                      for name in ("head_camera", "left_camera", "right_camera")}
            policy.update_obs(Observation(images, state=np.zeros(25, dtype=np.float32),
                                          joint_state=np.zeros(22), timestamp=3.0))
            self.assertEqual(policy.get_action().action.shape, (24, 25))
            payload = backend.payloads[0]
            self.assertEqual(set(payload), {"cameras", "state", "camera_extrinsic", "instruction"})
            self.assertEqual(payload["state"].shape, (25,))
            self.assertEqual(payload["camera_extrinsic"].shape, (4, 4))
            self.assertTrue(payload["instruction"].startswith("指令：抓取 盘子\n本体：Astribot S1。"))
            wire = policy.get_wire_config()
            self.assertEqual((wire.video_length, wire.video_action_rate, wire.image_format), (1, 2, "raw"))

            images = {name: np.zeros((2, 2, 3, 3), dtype=np.uint8) for name in images}
            policy.update_obs(Observation(images, state=np.zeros(25, dtype=np.float32),
                                          joint_state=np.zeros(22)))
            with self.assertRaisesRegex(ValueError, "one uint8 RGB frame"):
                policy.get_action()

    def test_astribot_uses_bundled_calibration_by_default(self):
        from policy.policies.motubrain2.astribot_camera import AstribotHeadCameraExtrinsicProvider

        calibration = ASTRIBOT.with_name("astribot_s1_head_rgbd.json")
        backend = StubRawPolicy(wire_dim=25, action_steps=24)
        policy = self.module.Motubrain2Policy(raw_policy=backend, profile=ASTRIBOT)
        joints = np.linspace(0, 0.1, 22)
        images = {name: np.zeros((1, 2, 3, 3), dtype=np.uint8) for name in policy.config.cameras}
        policy.set_instruction("抓取盘子")
        policy.update_obs(Observation(images, state=np.zeros(25), joint_state=joints))
        policy.get_action()
        expected = AstribotHeadCameraExtrinsicProvider(calibration)(joints)
        np.testing.assert_allclose(backend.payloads[0]["camera_extrinsic"], expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
