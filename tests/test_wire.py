import pickle
import unittest

import numpy as np

from utils.message import Action, Observation


class WireTest(unittest.TestCase):
    def test_raw_stereo_wrist_and_head_observation_round_trip(self):
        cameras = {
            "head_camera": np.zeros((1, 8, 16, 3), dtype=np.uint8),
            "left_camera": np.ones((1, 4, 8, 3), dtype=np.uint8),
            "right_camera": np.full((1, 4, 8, 3), 255, dtype=np.uint8),
        }
        observation = Observation(
            images=cameras,
            state=np.arange(25, dtype=np.float32),
            joint_state=np.arange(22, dtype=np.float32),
            action_constraint=np.zeros((3, 25), dtype=np.float64),
            image_format="raw",
            rtc_anchor_count=1,
            rtc_constraint_format="anchor_then_future_v1",
            rtc_d=2,
        )

        decoded = Observation.from_bytes(observation.to_bytes())
        self.assertEqual(decoded.image_format, "raw")
        self.assertEqual(decoded.kwargs, observation.kwargs)
        self.assertEqual(set(decoded.images), set(cameras))
        for name, image in cameras.items():
            np.testing.assert_array_equal(decoded.images[name], image)
        np.testing.assert_array_equal(decoded.state, observation.state)
        np.testing.assert_array_equal(decoded.joint_state, observation.joint_state)
        np.testing.assert_array_equal(decoded.action_constraint, observation.action_constraint)
        self.assertEqual(decoded.action_constraint.dtype, np.float64)

    def test_action_decodes_numpy_1_and_2_module_names(self):
        expected = np.arange(24 * 25, dtype=np.float32).reshape(24, 25)
        # Protocol 2 uses newline-terminated GLOBAL module names. This fixture
        # lets the same test exercise both names regardless of local NumPy.
        frame = pickle.dumps({"action": expected, "timestamp": 123.0, "obs_step": 3}, protocol=2)
        modern = b"cnumpy._core.multiarray\n_reconstruct\n"
        legacy = b"cnumpy.core.multiarray\n_reconstruct\n"
        self.assertTrue(modern in frame or legacy in frame)
        for frame in (frame.replace(modern, legacy), frame.replace(legacy, modern)):
            with self.subTest(frame_module=b"numpy._core" if modern in frame else b"numpy.core"):
                action = Action.from_bytes(frame)
                np.testing.assert_array_equal(action.action, expected)
                self.assertEqual(action.timestamp, 123.0)
                self.assertEqual(action.kwargs, {"obs_step": 3})
