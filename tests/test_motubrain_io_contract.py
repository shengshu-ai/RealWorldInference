"""Exercise release verification with the same action codec as an actual policy."""

import hashlib
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from policy.policies.motubrain2.io_contract import find_contract, load_contract
from policy.policies.motubrain2.profile import BUNDLED_PROFILES

try:
    from motubrain2.data.robot import RobotActionProfile
except ImportError:
    RobotActionProfile = None


@unittest.skipUnless(RobotActionProfile, "requires the Motubrain 2.0 policy environment")
class ModelIoContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.root = self.path / "snapshot"
        self.root.mkdir()
        self.weight = self.root / "model.safetensors"
        self.weight.write_bytes(b"bfloat16")
        self.fp8 = self.root / "model-mxfp8.safetensors"
        self.fp8.write_bytes(b"mxfp8")
        self.profile = self.root / "profile.json"
        self.spec = json.loads((BUNDLED_PROFILES / "astribot_pt3.json").read_text())
        for field in self.spec["action"]["fields"]:
            if field["name"] == "head_qpos":
                field["model_used"] = False
        self.spec["action"]["prediction_only_indices"] = []
        self.spec["action"]["absolute_prediction_only_indices"] = []
        self.stats = self.root / "stats.json"
        self.stats.write_text(json.dumps({"center": [0] * 55, "scale": [1] * 55}))
        self.spec["action"]["normalization"] = self.stats.name
        self.profile.write_text(json.dumps(self.spec))
        self.mask = [i in {*range(7, 17), *range(24, 34), *range(41, 50)} for i in range(55)]
        self.entry = dict(
            model_action_mask=self.mask,
            runner="rwi",
            prompt_template=self.spec["rwi"]["prompt_template"],
            prompt_example={"instruction": "move {left}", "rendered":
                           self.spec["rwi"]["prompt_template"].replace("{instruction}", "move {left}")},
            wire_state_dim=25,
            wire_action_dim=25,
            action_steps=24,
            profile=self.asset(self.profile),
            action_stats=self.asset(self.stats),
        )
        self.data = dict(
            schema_version=1,
            model_dim=55,
            weights={p.name: self.sha(p) for p in (self.weight, self.fp8)},
            embodiments={"astribot_s1": self.entry},
        )
        self.manifest = self.root / "sampling.json"
        self.publish()

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def asset(self, path):
        return {"path": path.name, "sha256": self.sha(path)}

    def publish(self):
        self.manifest.write_text(json.dumps({"solver": "euler", "steps": 30, "io_contract": self.data}))

    def test_standalone_contract_is_never_used(self):
        legacy = self.root / "io_contract.json"
        legacy.write_text(json.dumps(self.data))
        self.manifest.write_text(json.dumps({"solver": "euler"}))
        with self.assertRaisesRegex(ValueError, "expected an io_contract object"):
            load_contract(self.root)
        self.manifest.unlink()
        self.assertIsNone(find_contract(self.root))
        with self.assertRaisesRegex(ValueError, "expected an io_contract object"):
            load_contract(self.root, contract_path=legacy)

    def test_bundle_file_and_hf_symlink(self):
        blob = self.path / "blob"
        self.weight.rename(blob)
        self.weight.symlink_to(blob)
        alias = self.path / "alias.safetensors"
        alias.symlink_to(self.weight)
        for selected in (self.root, self.weight, alias):
            self.assertEqual(find_contract(selected), self.manifest)
            result = load_contract(selected)
            self.assertEqual(result.mask, self.mask)
            self.assertEqual(result.bundle_dir, self.root)
            self.assertEqual(result.profile, self.profile)
            self.assertEqual(result.stats, self.stats)
        self.assertEqual(load_contract(self.root, mxfp8=True).weight, self.fp8)

    def test_declared_mask_is_independent_of_profile_and_can_reject_equal_counts(self):
        self.entry["model_action_mask"] = self.mask.copy()
        self.entry["model_action_mask"][0], self.entry["model_action_mask"][7] = (
            True,
            False,
        )
        self.publish()
        with self.assertRaisesRegex(ValueError, r"extra=\[7\], missing=\[0\]"):
            load_contract(self.root)

    def test_old_profile_with_extra_slots_is_rejected_even_if_rehashed(self):
        action = json.loads((BUNDLED_PROFILES / "astribot_pt3.json").read_text())["action"]
        self.spec["action"] = {**action, "normalization": self.stats.name}
        self.profile.write_text(json.dumps(self.spec))
        self.entry["profile"] = self.asset(self.profile)
        self.publish()
        with self.assertRaisesRegex(ValueError, "model_action_mask mismatch: extra="):
            load_contract(self.root)

    def test_prompt_format_is_bound_to_selected_weights(self):
        template = "指令：{instruction}\n本体：Astribot S1。"
        self.entry["prompt_template"] = template
        self.publish()
        with self.assertRaisesRegex(ValueError, "profile prompt_template"):
            load_contract(self.root)
        self.spec["rwi"]["prompt_template"] = template
        self.profile.write_text(json.dumps(self.spec))
        self.entry["profile"] = self.asset(self.profile)
        self.entry["prompt_example"] = {"instruction": "把 {A} 放下", "rendered": "把 {A} 放下"}
        self.publish()
        with self.assertRaisesRegex(ValueError, "prompt_example"):
            load_contract(self.root)
        self.entry["prompt_example"]["rendered"] = "指令：把 {A} 放下\n本体：Astribot S1。"
        self.publish()
        self.assertEqual(load_contract(self.root).prompt_template, template)

    def test_service_preflight_reads_the_selected_profile_and_precision(self):
        from policy.check_backend_contract import check_service

        settings = dict(bundle=str(self.root), profile=str(self.profile), mxfp8=True)
        meta = {"action_horizon": 24, "action_dim": 25,
                "camera_sources": [v.get("source", v["name"]) for v in self.spec["views"]],
                "action_space": "cartesian_pose_xyzw_joint_position_gripper"}
        for backend in ("sglang", "vllm"):
            config = {**settings, "motubrain2_metadata": meta} if backend == "vllm" else settings
            self.assertEqual(check_service(backend, self.path, config).weight, self.fp8)
            with self.assertRaisesRegex(ValueError, "bound statistics"):
                check_service(backend, self.path, {**config, "action_stats": "another.json"})
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                check_service(backend, self.path, {**config, "profile": str(BUNDLED_PROFILES / "astribot_pt3.json")})
        for invalid in (None, {}, {**meta, "action_space": "joint_position"}, {**meta, "action_dim": 14}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "metadata"):
                check_service("vllm", self.path, {**settings, "motubrain2_metadata": invalid})

    def test_sglang_cli_precision_override(self):
        from policy import check_backend_contract

        config_file = self.path / "pipeline.json"
        config_file.write_text(json.dumps(dict(bundle=str(self.root), profile=str(self.profile), mxfp8=False)))
        argv = ["check", "sglang", "--model", str(self.root), "--config", str(config_file), "--mxfp8"]
        self.fp8.write_bytes(b"corrupt quantized checkpoint")
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
            check_backend_contract.main()

    def test_lerobot_export_preflight_checks_copied_statistics(self):
        from policy.check_backend_contract import check_lerobot

        export = self.path / "export"
        assets = export / "assets" / "controller"
        assets.mkdir(parents=True)
        (export / self.weight.name).write_bytes(self.weight.read_bytes())
        (assets / "action.json").write_text(json.dumps(self.spec["action"]))
        stats = assets / self.stats.name
        stats.write_bytes(self.stats.read_bytes())
        camera_keys = {v["name"]: "observation.images." + v.get("source", v["name"]) for v in self.spec["views"]}
        cfg = {"controller_profile": "action.json", "architecture": {"action_dim": 55},
               "chunk_size": 24, "camera_keys": camera_keys,
               "input_features": {"observation.state": {"shape": [25]}},
               "output_features": {"action": {"shape": [25]}}}
        cfg.update(reference_inference=True, memory_frames=0, geometry_image_size=self.spec["geometry_size"],
                   inference_camera_areas={v["name"]: v["area"] for v in self.spec["views"]},
                   geometry_layer_map={str(n): n for n in self.spec["geometry_layers"]})
        cfg["architecture"]["view_embed_names"] = list(camera_keys)
        (export / "config.json").write_text(json.dumps(cfg))
        try:
            import lerobot.policies.motubrain2.reference.actions  # noqa: F401
        except ImportError:
            self.skipTest("requires the Motubrain2 LeRobot adapter")
        self.assertEqual(check_lerobot(export, self.manifest).mask, self.mask)
        wrong = {**cfg, "inference_camera_areas": {**cfg["inference_camera_areas"], "cam_high": 30000}}
        (export / "config.json").write_text(json.dumps(wrong))
        with self.assertRaisesRegex(ValueError, "pixel budgets"):
            check_lerobot(export, self.manifest)
        (export / "config.json").write_text(json.dumps(cfg))
        stats.write_text(self.stats.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "statistics differ"):
            check_lerobot(export, self.manifest)

    def test_corrupt_weight_profile_or_stats(self):
        for artifact in (self.weight, self.profile, self.stats):
            with self.subTest(artifact=artifact):
                original = artifact.read_bytes()
                artifact.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    load_contract(self.root)
                artifact.write_bytes(original)

    def test_profile_copy_checks_actual_relative_statistics(self):
        profile_copy = self.path / "copy.json"
        profile_copy.write_bytes(self.profile.read_bytes())
        (self.path / self.stats.name).write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_contract(self.root, profile=profile_copy)

    def test_external_contract_cannot_silently_override_the_snapshot(self):
        other = self.path / "other.json"
        other.write_text("{}")
        with self.assertRaisesRegex(ValueError, "conflicts with the model snapshot"):
            load_contract(self.root, contract_path=other)

    def test_malformed_contract_or_wrong_embodiment(self):
        with self.assertRaisesRegex(ValueError, "select a contract embodiment"):
            load_contract(self.root, "wrong")
        for field, value in [
            ("model_action_mask", [1] * 55),
            ("runner", "simulator"),
            ("wire_state_dim", 16),
            ("wire_action_dim", 14),
            ("action_steps", 32),
            ("action_stats", None),
        ]:
            with self.subTest(field=field):
                self.data["embodiments"]["astribot_s1"] = {**self.entry, field: value}
                self.publish()
                with self.assertRaises(ValueError):
                    load_contract(self.root)
        self.data["embodiments"]["astribot_s1"] = deepcopy(self.entry)
        self.manifest.unlink()
        with self.assertRaisesRegex(ValueError, "missing sampling.json"):
            load_contract(self.weight)

    def test_server_checks_the_loaded_policy_before_listening(self):
        from types import SimpleNamespace
        from policy import policy_server

        correct = RobotActionProfile(self.spec["action"], 55, base_dir=self.root)
        old = json.loads((BUNDLED_PROFILES / "astribot_pt3.json").read_text())
        wrong = RobotActionProfile(old["action"], 55)
        argv = [
            "policy_server",
            "--model",
            str(self.root),
            "--wan",
            "unused",
            "--text-encoder",
            "unused",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(policy_server.RawPolicy, "from_options") as build,
            patch.object(policy_server, "Motubrain2Policy"),
            patch.object(policy_server, "DirectPolicyServer") as server,
        ):
            build.return_value.processor = SimpleNamespace(actions=wrong, action_steps=24)
            with self.assertRaisesRegex(ValueError, "model_action_mask mismatch"):
                policy_server.main()
            server.assert_not_called()
            build.return_value.processor = SimpleNamespace(actions=correct, action_steps=24)
            server.return_value.serve = AsyncMock()
            policy_server.main()
            args = build.call_args.args[0]
            self.assertEqual(args.profile, self.profile)
            self.assertIsNone(args.embodiment)
            self.assertIsNone(args.action_stats)
            server.return_value.serve.assert_awaited_once()

    def test_server_rejects_before_loading_weights(self):
        from policy import policy_server

        argv = [
            "policy_server",
            "--model",
            str(self.root),
            "--wan",
            "unused",
            "--text-encoder",
            "unused",
        ]
        with_profile = [*argv, "--profile", str(self.profile)]
        self.weight.write_bytes(b"another checkpoint")
        with (
            patch.object(sys, "argv", with_profile),
            patch.object(policy_server.RawPolicy, "from_options") as build,
        ):
            with self.assertRaises(SystemExit):
                policy_server.main()
            build.assert_not_called()
        self.manifest.unlink()
        with (
            patch.object(sys, "argv", argv),
            patch.object(policy_server.RawPolicy, "from_options") as build,
        ):
            with self.assertRaises(SystemExit):
                policy_server.main()
            build.assert_not_called()

        with (
            patch.object(sys, "argv", [*with_profile, "--action-stats", str(self.stats)]),
            patch.object(policy_server.RawPolicy, "from_options") as build,
            patch.object(policy_server, "Motubrain2Policy"),
            patch.object(policy_server, "DirectPolicyServer") as server,
            self.assertLogs(policy_server.logger, level="WARNING") as logs,
        ):
            server.return_value.serve = AsyncMock()
            policy_server.main()
            self.assertEqual(build.call_args.args[0].profile, self.profile)
            self.assertIn("without checkpoint verification", logs.output[0])
            server.return_value.serve.assert_awaited_once()
