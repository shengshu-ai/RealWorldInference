import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

try:  # needs torch and the Motubrain 2.0 package (pip install -e ../Motubrain-2.0)
    import torch
    from motubrain2.data.robot import RobotActionProfile
    from policy.policies.motubrain2.policy import Motubrain2Policy
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest(f"Motubrain 2.0 is not installed: {exc}")
from utils.message import Observation


class RawPolicyStub:
    def __init__(self):
        self.processor = SimpleNamespace(
            actions=SimpleNamespace(wire_dim=25),
            action_steps=24,
            observed_frames=1,
            sparse_history=None,
        )
        self.calls = []
        self.resets = 0

    def predict(self, observation, *, rtc):
        self.calls.append((observation, rtc))
        return {
            "decoded_action": torch.zeros(24, 25),
            "decoded_valid": torch.ones(24, 25, dtype=torch.bool),
        }

    def reset(self):
        self.resets += 1


class MotubrainAdapterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        calibration_path = Path(tmp.name) / "camera.json"
        calibration_path.write_text(json.dumps({"matrix": np.eye(4).tolist()}))
        self.backend = RawPolicyStub()
        self.policy = Motubrain2Policy(raw_policy=self.backend, calibration_path=calibration_path)
        self.policy.set_instruction(" 抓取 盘子 ")

    @staticmethod
    def observation(action_constraint=None, **kwargs):
        return Observation(
            {name: np.zeros((1, 2, 3, 3), dtype=np.uint8)
             for name in ("head_camera", "left_camera", "right_camera")},
            state=np.zeros(25, dtype=np.float32),
            joint_state=np.zeros(22, dtype=np.float64),
            action_constraint=action_constraint,
            timestamp=1_795_156_800.2,
            **kwargs,
        )

    def test_bootstrap_rgb_and_prompt(self):
        obs = self.observation(rtc_d=5)
        self.policy.update_obs(obs)
        output = self.policy.get_action()
        payload, rtc = self.backend.calls[0]
        self.assertIsNone(rtc)
        self.assertEqual(output.action.shape, (24, 25))
        self.assertEqual(output.timestamp, obs.timestamp)
        self.assertEqual(payload["cameras"]["head_camera"].shape, (1, 2, 3, 3))
        self.assertEqual(payload["cameras"]["head_camera"].dtype, torch.uint8)
        self.assertEqual(payload["camera_extrinsic"].dtype, np.float64)
        self.assertEqual(
            payload["instruction"],
            "指令：抓取 盘子\n本体：Astribot S1。\n动作：55维；"
            "左末端执行器位姿 [7-15]，左夹爪 [16]，右末端执行器位姿 [24-32]，"
            "右夹爪 [33]，躯干末端执行器位姿 [41-49]。其余槽位均为填充。",
        )
        self.policy.reset()
        self.assertEqual(self.backend.resets, 1)
        with self.assertRaises(RuntimeError):
            self.policy.get_action()

    def test_checkpoint_mask_preserves_wire_dimensions(self):
        profile_file = Path(__file__).resolve().parents[1] / "policy/profiles/astribot_pt3.json"
        profile = json.loads(profile_file.read_text())
        codec = RobotActionProfile(profile["action"], model_dim=55)
        self.assertEqual(codec.wire_dim, 25)
        self.assertEqual(
            codec.active.nonzero().flatten().tolist(),
            [*range(38), *range(41, 55)],
        )
        self.assertIsNone(codec.clip)

    def test_anchor_split_and_legacy_future_only(self):
        rows = np.full((3, 25), 0.1234567890123, dtype=np.float64)
        rows[0] += 0.01
        metadata = {
            "rtc_constraint_format": "anchor_then_future_v1",
            "rtc_anchor_count": 1,
            "rtc_anchor_timestamp": 1_795_156_800.0,
            "action_constraint_timestamp": 1_795_156_800.0,
            "rtc_future_timestamp": 1_795_156_800.2,
            "rtc_plan_dt": 0.2,
            "rtc_d": 2,
        }
        self.policy.update_obs(self.observation(rows, **metadata))
        self.policy.get_action()
        payload, rtc = self.backend.calls[-1]
        np.testing.assert_array_equal(rtc.anchor, rows[0])
        np.testing.assert_array_equal(rtc.future, rows[1:])
        np.testing.assert_array_equal(payload["state"], np.zeros(25))
        self.assertEqual(rtc.future.dtype, np.float64)
        self.assertEqual(rtc.delay, 2)

        self.policy.update_obs(self.observation(rows, rtc_d=1))
        self.policy.get_action()
        _, rtc = self.backend.calls[-1]
        self.assertIsNone(rtc.anchor)
        np.testing.assert_array_equal(rtc.future, rows)
        self.assertEqual(rtc.delay, 1)

        self.policy.update_obs(self.observation(rows, **{**metadata, "rtc_plan_dt": 0.1}))
        with self.assertRaisesRegex(ValueError, "precede"):
            self.policy.get_action()
        self.assertEqual(len(self.backend.calls), 2)
