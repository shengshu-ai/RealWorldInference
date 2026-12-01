"""Profile-driven Motubrain adapter settings (no torch or motubrain2 needed)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from controllers.simulation.robocasa365 import data_wrapper as robocasa_wrapper
from controllers.simulation.robodojo import bridge as robodojo_bridge
from controllers.simulation.robotwin import controller as robotwin_controller
from policy.policies.motubrain2 import profile as mp

ROOT = Path(__file__).resolve().parents[1]
ASTRIBOT = ROOT / "policy/profiles/astribot_pt3.json"
ROBOCASA = ROOT / "policy/profiles/robocasa365.json"
ROBODOJO = ROOT / "policy/profiles/robodojo.json"
ROBOTWIN = ROOT / "policy/profiles/robotwin.json"

# The prompt Motubrain2Policy hard-coded for Astribot before it became profile driven.
ASTRIBOT_PROMPT = (
    "指令：抓取 盘子\n本体：Astribot S1。\n动作：55维；"
    "左末端执行器位姿 [7-15]，左夹爪 [16]，右末端执行器位姿 [24-32]，"
    "右夹爪 [33]，躯干末端执行器位姿 [41-49]。其余槽位均为填充。"
)


def _profile(path, **rwi_overrides):
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    profile["rwi"].update(rwi_overrides)
    return profile


class BundledProfilesTest(unittest.TestCase):
    def test_astribot_matches_previous_hard_coded_contract(self):
        config = mp.adapter_config(ASTRIBOT)
        self.assertEqual(config.cameras, ("head_camera", "left_camera", "right_camera"))
        self.assertEqual((config.state_dim, config.action_dim, config.action_steps), (25, 25, 24))
        self.assertEqual(config.camera_extrinsic, "astribot_head")
        self.assertEqual(config.history, "single")
        self.assertTrue(config.state_reference)
        self.assertTrue(config.requires_action_stats)
        self.assertEqual(config.wire_config.to_dict(), {
            "video_action_rate": 2, "video_length": 1, "image_format": "raw", "jpeg_quality": 95,
        })
        self.assertEqual(config.prompt(" 抓取 盘子 "), ASTRIBOT_PROMPT)
        self.assertEqual(mp.DEFAULT_PROFILE.resolve(), ASTRIBOT.resolve())

    def test_robocasa365_matches_the_simulator_adapter(self):
        config = mp.adapter_config(ROBOCASA)
        self.assertEqual(set(config.cameras), set(robocasa_wrapper.VIEW_MAP.values()))
        self.assertEqual(config.action_dim, robocasa_wrapper.ARIO_ACTION_DIM)
        self.assertEqual(config.state_dim, 16)  # base_relative proprio, the config.yaml default
        self.assertEqual(config.action_steps, 72)
        self.assertEqual(config.camera_extrinsic, "none")
        self.assertEqual(config.history, "sparse")
        self.assertFalse(config.state_reference)
        self.assertEqual(config.prompt(" Close the fridge door. "), "Close the fridge door.")
        wire = config.wire_config
        self.assertEqual((wire.video_length, wire.video_action_rate, wire.image_format), (-1, 6, "raw"))
        # A chunk that is a multiple of the frame rate keeps the newest image aligned.
        self.assertEqual(config.action_steps % wire.video_action_rate, 0)

    def test_robodojo_matches_the_bridge(self):
        config = mp.adapter_config(ROBODOJO)
        # The bridge renames RoboDojo cameras to these keys by default.
        self.assertEqual(config.cameras, ("cam_high", "cam_left_wrist", "cam_right_wrist"))
        self.assertEqual(set(config.cameras), set(robodojo_bridge.DEFAULT_VIEW_MAP.values()))
        joint_dim = sum(width for _, width in robodojo_bridge._STATE_LAYOUTS["joint"])
        self.assertEqual(joint_dim, 14)
        self.assertEqual((config.state_dim, config.action_dim, config.action_steps),
                         (joint_dim, joint_dim, 32))
        self.assertEqual(config.camera_extrinsic, "none")
        self.assertEqual(config.history, "sparse")
        self.assertFalse(config.state_reference)
        self.assertTrue(config.requires_action_stats)
        wire = config.wire_config
        self.assertEqual((wire.video_length, wire.video_action_rate, wire.image_format), (-1, 1, "raw"))
        prompt = config.prompt(" Lift the cup. ")
        self.assertTrue(prompt.startswith("指令：Lift the cup.\n"))
        self.assertIn("Arx X5", prompt)


    def test_robotwin_matches_the_simulator_adapter(self):
        config = mp.adapter_config(ROBOTWIN)
        # Model view order (view_id 0, 1, 2) and the keys the RoboTwin wrapper sends.
        self.assertEqual(config.cameras, ("cam_high", "cam_left_wrist", "cam_right_wrist"))
        eef_dim = robotwin_controller._ACTION_DIMS["eef"]
        self.assertEqual((config.state_dim, config.action_dim, config.action_steps),
                         (eef_dim, eef_dim, 24))
        # Camera-relative EEF fields decode against the observed pose and head camera.
        self.assertTrue(config.state_reference)
        self.assertEqual(config.camera_extrinsic, "observation")
        self.assertEqual(config.history, "single")
        self.assertFalse(config.requires_action_stats)
        self.assertEqual(config.prompt(" Beat the block with the hammer. "),
                         "Beat the block with the hammer.")
        wire = config.wire_config
        self.assertEqual((wire.video_length, wire.video_action_rate, wire.image_format), (1, 2, "raw"))
        # 13 frames (4 latents) per 24-step chunk: one frame every two actions.
        profile = json.loads(ROBOTWIN.read_text(encoding="utf-8"))
        future_frames = 4 * (profile["latent_frames"] - 1)
        self.assertEqual(config.action_steps // future_frames, wire.video_action_rate)
        self.assertEqual(profile["action"]["normalization"]["file"], "rw_n2_q1.json")

    def test_robotwin_model_fields_match_motubrain(self):
        # The model fields are Motubrain 2.0's motubrain2/data/profiles/robotwin.json;
        # only the "rwi" section is added here.
        profile = json.loads(ROBOTWIN.read_text(encoding="utf-8"))
        profile.pop("rwi")
        self.assertEqual([v["area"] for v in profile["views"]], [120000, 30000, 30000])
        self.assertEqual(profile["rope_mode"], "per_view")
        fields = [(f["name"], f["kind"], f["model_offset"]) for f in profile["action"]["fields"]]
        self.assertEqual(fields, [("left_eef", "eef_camera", 7), ("left_gripper", "linear", 16),
                                  ("right_eef", "eef_camera", 24), ("right_gripper", "linear", 33)])
        self.assertEqual(profile["action"]["normalization"]["embodiment"], "aloha_agilex")
        try:  # locates the package without importing it
            spec = importlib.util.find_spec("motubrain2")
        except ValueError:  # a stand-in module registered by another test
            spec = None
        if spec is not None and spec.submodule_search_locations:
            upstream = Path(list(spec.submodule_search_locations)[0]) / "data/profiles/robotwin.json"
            if upstream.is_file():
                self.assertEqual(profile, json.loads(upstream.read_text(encoding="utf-8")))

    def test_missing_normalization_file(self):
        # The bundled profile names rw_n2_q1.json, which is released with the weights.
        self.assertEqual(mp.missing_normalization_file(ROBOTWIN), ROBOTWIN.parent / "rw_n2_q1.json")
        self.assertIsNone(mp.missing_normalization_file(ROBOCASA))
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "profile.json"
            copy.write_text(ROBOTWIN.read_text(encoding="utf-8"), encoding="utf-8")
            self.assertEqual(mp.missing_normalization_file(copy), Path(tmp) / "rw_n2_q1.json")
            (Path(tmp) / "rw_n2_q1.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(mp.missing_normalization_file(copy))


class ValidationTest(unittest.TestCase):
    def assertInvalid(self, profile, message):
        with self.assertRaisesRegex(ValueError, message):
            mp.adapter_config(profile)

    def test_missing_section(self):
        profile = json.loads(ASTRIBOT.read_text(encoding="utf-8"))
        profile.pop("rwi")
        self.assertInvalid(profile, "no 'rwi' section")

    def test_unknown_keys(self):
        self.assertInvalid(_profile(ASTRIBOT, cameras=["x"]), "Unknown keys")
        self.assertInvalid(_profile(ASTRIBOT, wire_config={"video_lenght": 1}), "Unknown WireConfig")

    def test_bad_values(self):
        self.assertInvalid(_profile(ASTRIBOT, camera_extrinsic="urdf"), "camera_extrinsic")
        self.assertInvalid(_profile(ASTRIBOT, history="all"), "history")
        self.assertInvalid(_profile(ASTRIBOT, prompt_template="no placeholder"), "prompt_template")
        self.assertInvalid(_profile(ASTRIBOT, prompt_template="{instruction} {other}"), "placeholder")
        self.assertInvalid(_profile(ASTRIBOT, state_dim=0), "state_dim")
        self.assertInvalid(_profile(ASTRIBOT, action_dim=True), "action_dim")
        self.assertInvalid(_profile(ASTRIBOT, requires_action_stats="yes"), "requires_action_stats")
        self.assertInvalid(
            _profile(ASTRIBOT, wire_config={"video_length": -1, "image_format": "raw"}),
            "single",
        )
        self.assertInvalid(_profile(ROBOCASA, wire_config={"image_format": "webp"}), "image_format")

    def test_history_must_match_sparse_history(self):
        profile = _profile(ROBOCASA)
        del profile["sparse_history"]
        self.assertInvalid(profile, "sparse_history")
        self.assertInvalid(_profile(ROBOCASA, wire_config={"video_length": 1}), "video_length == -1")
        profile = _profile(ASTRIBOT)
        profile["sparse_history"] = {"encoding": "causal_5_to_2", "frame_stride": 3}
        self.assertInvalid(profile, "sparse_history")

    def test_state_reference_needs_matching_dims(self):
        self.assertInvalid(_profile(ROBOCASA, state_reference=True), "state_dim == action_dim")
        self.assertInvalid(_profile(ROBOCASA, state_reference="no"), "state_reference")

    def test_view_source_defaults_to_name(self):
        # Motubrain's own profiles (e.g. robotwin.json) omit "source".
        profile = _profile(ASTRIBOT)
        for view in profile["views"]:
            del view["source"]
        self.assertEqual(mp.adapter_config(profile).cameras,
                         ("cam_high", "cam_left_wrist", "cam_right_wrist"))

    def test_views_need_unique_sources(self):
        profile = _profile(ROBOCASA)
        profile["views"][1]["source"] = profile["views"][0]["source"]
        self.assertInvalid(profile, "unique")
        profile["views"][0] = {"view_id": 0}
        self.assertInvalid(profile, "name")

    def test_empty_instruction_rejected(self):
        with self.assertRaisesRegex(ValueError, "instruction"):
            mp.adapter_config(ROBOCASA).prompt("  ")

    def test_missing_or_invalid_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertInvalid(Path(tmp) / "missing.json", "not found")
            bad = Path(tmp) / "bad.json"
            bad.write_text("{")
            self.assertInvalid(bad, "not valid JSON")


if __name__ == "__main__":
    unittest.main()
