import os
import threading
import unittest
from unittest.mock import patch

import numpy as np

from configs import load_py_config
from controllers.hardware.astribot_s1.controller import AstribotS1Robot
from controllers.hardware.piper.data_wrapper import ActionWrapper, ObservationWrapper
from utils.message import Action


class RobotProfileTest(unittest.TestCase):
    def test_astribot_direct_profile_and_observation_use_eef_and_joint_state(self):
        with patch.dict(os.environ, {"RWI_INSTRUCTION": "右臂抓盘子"}):
            config = load_py_config("configs/robots/astribot_s1/eef_rtc.py")
        self.assertEqual(config["server"]["backend"], "direct")
        self.assertEqual(config["inference"]["instruction"], "右臂抓盘子")
        self.assertEqual(config["controller"]["layout"]["dim"], 25)
        self.assertTrue(config["controller"]["eef_frame_remap"])
        self.assertTrue(config["action"]["rtc"]["include_anchor"])

        robot = AstribotS1Robot.__new__(AstribotS1Robot)
        robot._observation_read_lock = threading.Lock()
        robot._observation_state_lock = threading.Lock()
        robot._observation_seq = 0
        robot._observation_state_cache = None
        robot.debug_sim = False
        robot.action_type = "eef"
        robot._head_camera_key = "head_camera"
        cameras = ["head_camera", "left_camera", "right_camera"]
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        robot._get_cached_camera_images = lambda: (
            dict.fromkeys(cameras, image), dict.fromkeys(cameras, 123.0),
        )
        robot._ensure_sdk_initialized = lambda: None
        joints = np.arange(22, dtype=np.float64)
        pose = np.arange(25, dtype=np.float64)
        robot._read_qpos_from_sdk = lambda: joints
        robot._read_eef_state_from_sdk = lambda _: pose

        observation = robot.get_observation()
        self.assertEqual(set(observation.images), set(cameras))
        np.testing.assert_array_equal(observation.state, pose)
        np.testing.assert_array_equal(observation.joint_state, joints)
        self.assertEqual(observation.joint_state.dtype, np.float32)

    def test_piper_direct_profile_and_action_gripper_units(self):
        with patch.dict(os.environ, {"RWI_INSTRUCTION": "右臂抓盘子"}):
            config = load_py_config("configs/robots/piper/qpos_sync_pt3.py")
        self.assertEqual(config["server"]["backend"], "direct")
        layout = config["controller"]["layout"]
        self.assertEqual(layout["dim"], 14)
        self.assertEqual(layout["gripper_indices"], [6, 13])

        joints = np.arange(14, dtype=np.float32) * 0.01
        joints[[6, 13]] = [0.04, 0.05]
        for mode, dim, indices in (("qpos", 14, [6, 13]), ("eef", 16, [7, 15])):
            with self.subTest(mode=mode):
                pose = joints.copy() if mode == "qpos" else np.arange(dim) * 0.01
                pose[indices] = [0.04, 0.05]
                observation = ObservationWrapper.wrap(
                    {"qpos": joints, "eef": pose if mode == "eef" else None, "images": {}},
                    mode,
                )
                np.testing.assert_allclose(observation.state, pose)
                np.testing.assert_allclose(observation.joint_state, joints)
                command = ActionWrapper.wrap(Action(pose), mode)
                np.testing.assert_allclose(np.r_[command["left"], command["right"]], pose)
        with self.assertRaises(ValueError):
            ActionWrapper.wrap(Action(np.zeros(25)), "qpos")
