"""Plan-anchor wire contract: fake controller, no robot commands."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from configs import load_py_config
from controllers.base import BaseRobot
from slave.executors.async_executor import AsyncExecutor
from slave.executors import plan_buffer
from utils.message import Observation


class TestRtcAnchor(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, {"RWI_INSTRUCTION": "测试 RTC"}):
            cfg = load_py_config("configs/robots/astribot_s1/eef_rtc.py")
        cfg['action']['chunk_rate'] = 3
        cfg['action']['rtc']['include_anchor'] = True
        cfg['action']['rtc']['inference_delay'] = 8
        self.exe = AsyncExecutor(cfg, BaseRobot({"action_type": "eef"}))
        self.exe.reset()
        self.frames = np.zeros((24, 25))
        self.frames[:, [6, 15, 23]] = 1.
        self.frames[:, 0] = np.arange(24)*.001
        self.exe.last_commanded_action = self.frames[0].copy()
        self.exe._buffer = plan_buffer.PlanBuffer(1792225200., 1/3, self.frames.copy())

    def consume(self):
        with self.exe._cond:
            self.exe._refill_dense_and_pop_locked()

    def obs(self):
        return Observation(images={}, state=np.zeros(25), timestamp=1792225300.)

    def test_wire_contains_anchor_and_future_with_separate_timestamps(self):
        self.consume()
        state = self.obs()
        wire = Observation.from_bytes(self.exe.prepare_obs(state).to_bytes())
        np.testing.assert_array_equal(wire.action_constraint, self.frames)
        np.testing.assert_array_equal(wire.state, np.zeros(25))
        self.assertEqual(wire.kwargs['rtc_anchor_count'], 1)
        self.assertEqual(wire.kwargs['rtc_constraint_format'], 'anchor_then_future_v1')
        self.assertEqual(wire.kwargs['rtc_anchor_timestamp'], 1792225200.)
        self.assertAlmostEqual(wire.timestamp, 1792225200.+1/3)
        self.assertEqual(wire.kwargs['rtc_d'], 8)
        self.assertEqual(wire.kwargs['capture_timestamp'], 1792225300.)

    def test_saved_raw_waypoint_survives_buffer_compaction(self):
        self.consume()
        with self.exe._cond:
            self.exe._buffer.compact_consumed()
            self.exe._buffer.frames[:, 0] += .01
        obs = self.exe.prepare_obs(self.obs())
        np.testing.assert_array_equal(obs.action_constraint[0], self.frames[0])
        np.testing.assert_array_equal(obs.action_constraint[1:], self.exe._buffer.frames)

    def test_last_consumed_is_not_dense_command(self):
        self.consume()
        self.exe.last_commanded_action = np.full(25, .123)
        obs = self.exe.prepare_obs(self.obs())
        np.testing.assert_array_equal(obs.action_constraint[0], self.frames[0])

    def test_missing_anchor_raises(self):
        with self.assertRaisesRegex(RuntimeError, 'missing previous'):
            self.exe.prepare_obs(self.obs())
        self.assertFalse(self.exe._running)

    def test_timestamp_gap_duplicate_and_nonfinite_raise(self):
        for delta in [1/3, -1/3, .001, float('nan')]:
            with self.subTest(delta=delta):
                self.setUp()
                self.consume()
                self.exe._buffer.timestamps[1] += delta
                with self.assertRaisesRegex(RuntimeError, 'validation failed'):
                    self.exe.prepare_obs(self.obs())

    def test_saved_anchor_timestamp_mismatch_raises(self):
        self.consume()
        ts, frame = self.exe._last_plan_waypoint
        self.exe._last_plan_waypoint = (ts+.01, frame)
        with self.assertRaisesRegex(RuntimeError, 'differs from consumed'):
            self.exe.prepare_obs(self.obs())

    def test_reset_and_empty_bootstrap_have_no_anchor(self):
        self.consume()
        self.exe.reset()
        self.assertIsNone(self.exe._last_plan_waypoint)
        obs = self.exe.prepare_obs(self.obs())
        self.assertIsNone(obs.action_constraint)
        self.assertNotIn('rtc_anchor_count', obs.kwargs)

    def test_disconnect_omits_anchor_even_if_old_metadata_exists(self):
        self.consume()
        self.exe.on_policy_disconnected()
        self.assertIsNone(self.exe._last_plan_waypoint)
        obs = self.obs()
        obs.kwargs['rtc_anchor_count'] = 1
        prepared = self.exe.prepare_obs(obs)
        self.assertIsNone(prepared.action_constraint)
        self.assertEqual(prepared.kwargs['rtc_d'], 8)
        self.assertNotIn('rtc_anchor_count', prepared.kwargs)


if __name__ == '__main__':
    unittest.main()
