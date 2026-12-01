"""Quantile stats -> Motubrain ``--action-stats`` conversion (torch-free).

When torch and the Motubrain 2.0 package are importable (for example with
``PYTHONPATH=../Motubrain-2.0``), the converted override is also loaded by
Motubrain's own ``RobotActionProfile`` for the bundled RoboDojo action spec.
"""

import contextlib
import importlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from policy.policies.motubrain2 import stats

ROOT = Path(__file__).resolve().parents[1]
ROBODOJO = ROOT / "policy/profiles/robodojo.json"
MODEL_DIM = 55


def _bounds(dim=MODEL_DIM):
    """A synthetic range with a distinct, positive width per dimension."""
    low = [-1.0 - 0.01 * i for i in range(dim)]
    high = [0.5 + 0.02 * i for i in range(dim)]
    return low, high


def _stats(low, high, *, embodiment="arx_x5", **extra):
    q99 = {"action_min": low, "action_max": high, **extra}
    return {embodiment: {"action_norm": {"global": {"q99": q99}}}}


class ConvertTest(unittest.TestCase):
    def test_center_and_scale(self):
        low, high = _bounds()
        result = stats.convert(_stats(low, high), "arx_x5")
        self.assertEqual(set(result), {"center", "scale", "epsilon"})
        self.assertEqual(len(result["center"]), MODEL_DIM)
        for lo, hi, center, scale in zip(low, high, result["center"], result["scale"]):
            self.assertAlmostEqual(center, (lo + hi) / 2)
            self.assertAlmostEqual(scale, (hi - lo) / 2)
            # The bounds map to [-1, 1].
            self.assertAlmostEqual((lo - center) / scale, -1.0)
            self.assertAlmostEqual((hi - center) / scale, 1.0)
        self.assertEqual(result["epsilon"], 1e-6)

    def test_keeps_mask_and_options(self):
        mask = [i % 2 == 0 for i in range(4)]
        result = stats.convert(
            {"e": {"action_norm": {"global": {"q95": {
                "action_min": [0.0, 0.0, 1.0, 1.0], "action_max": [2.0, 0.0, 3.0, 5.0],
                "mask": mask}}}}},
            "e", quantile="q95", epsilon=1e-3, clip=[-1.5, 1.5])
        self.assertEqual(result["center"], [1.0, 0.0, 2.0, 3.0])
        self.assertEqual(result["scale"], [1.0, 0.0, 1.0, 2.0])
        self.assertEqual(result["mask"], mask)
        self.assertEqual(result["epsilon"], 1e-3)
        self.assertEqual(result["clip"], [-1.5, 1.5])

    def assertRejected(self, message, data, embodiment="arx_x5", **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            stats.convert(data, embodiment, **kwargs)

    def test_missing_keys(self):
        low, high = _bounds(3)
        self.assertRejected("other.action_norm.global.q99", _stats(low, high), embodiment="other")
        self.assertRejected("q90", _stats(low, high), quantile="q90")
        self.assertRejected("action_min/action_max", {"arx_x5": {"action_norm": {"global": {
            "q99": {"action_min": low}}}}})
        self.assertRejected("action_norm", {"arx_x5": []})

    def test_bad_lengths(self):
        self.assertRejected("equal-length", _stats([0.0, 0.0], [1.0]))
        self.assertRejected("equal-length", _stats([], []))
        self.assertRejected("equal-length", _stats(0.0, 1.0))

    def test_max_below_min(self):
        self.assertRejected("below action_min", _stats([0.0, 1.0], [1.0, 0.5]))

    def test_nonfinite(self):
        for bad in (math.nan, math.inf, -math.inf):
            self.assertRejected("finite", _stats([0.0, bad], [1.0, 1.0]))
            self.assertRejected("finite", _stats([0.0, 0.0], [1.0, bad]))

    def test_bad_epsilon(self):
        low, high = _bounds(3)
        for epsilon in (0.0, -1e-6, math.nan, math.inf):
            self.assertRejected("epsilon", _stats(low, high), epsilon=epsilon)

    def test_bad_clip(self):
        low, high = _bounds(3)
        self.assertRejected("clip", _stats(low, high), clip=[1.0, -1.0])
        self.assertRejected("clip", _stats(low, high), clip=[1.0])
        self.assertRejected("clip", _stats(low, high), clip=[-1.0, 0.0, 1.0])

    def test_per_step_bounds_rejected(self):
        self.assertRejected("per-step", _stats([[0.0, 0.0], [0.0, 0.0]], [[1.0, 1.0], [1.0, 1.0]]))
        self.assertRejected("per-step", _stats([0.0, [0.0]], [1.0, [1.0]]))


class CliTest(unittest.TestCase):
    def test_writes_override(self):
        low, high = _bounds()
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "stats.json", Path(tmp) / "out.json"
            source.write_text(json.dumps(_stats(low, high)), encoding="utf-8")
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                stats.main(["--stats", str(source), "--embodiment", "arx_x5",
                            "--clip", "-2", "2", "--output", str(output)])
            written = json.loads(output.read_text(encoding="utf-8"))
        self.assertIn(f"({MODEL_DIM} dimensions)", printed.getvalue())
        expected = stats.convert(_stats(low, high), "arx_x5", clip=[-2.0, 2.0])
        self.assertEqual(written, expected)

    def test_released_robodojo_layout(self):
        """A file shaped like the released RoboDojo ``action_stats.json``.

        Only ``arx_x5.action_norm.global.q99.{action_min,action_max}`` with 55
        entries each; slots outside the 32 valid model slots (the unused
        seventh joints 6 and 23, and the padding 34-54) have zero width.
        The values are synthetic.
        """
        constant = {6, 23, *range(34, MODEL_DIM)}
        low, high = _bounds()
        for i in constant:
            high[i] = low[i]
        released = {"arx_x5": {"action_norm": {"global": {"q99": {
            "action_min": low, "action_max": high}}}}}
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "action_stats.json", Path(tmp) / "out.json"
            source.write_text(json.dumps(released, indent=2), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                stats.main(["--stats", str(source), "--embodiment", "arx_x5",
                            "--output", str(output)])
            written = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(set(written), {"center", "scale", "epsilon"})
        self.assertEqual(len(written["center"]), MODEL_DIM)
        self.assertEqual(len(written["scale"]), MODEL_DIM)
        for i in range(MODEL_DIM):
            self.assertAlmostEqual(written["center"][i], (low[i] + high[i]) / 2)
            if i in constant:
                self.assertEqual(written["scale"][i], 0.0)
            else:
                self.assertGreater(written["scale"][i], written["epsilon"])
        # Every valid slot of the RoboDojo profile has a usable width.
        spec = json.loads(ROBODOJO.read_text(encoding="utf-8"))["action"]
        valid = set(spec["prediction_only_indices"])
        for field in spec["fields"]:
            valid.update(range(field["model_offset"], field["model_offset"] + field["width"]))
        self.assertEqual(len(valid), 32)
        self.assertFalse(valid & constant)

    def test_errors_exit_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "stats.json", Path(tmp) / "out.json"
            source.write_text(json.dumps(_stats([0.0], [1.0])), encoding="utf-8")
            for argv in (
                ["--stats", str(source), "--embodiment", "missing"],
                ["--stats", str(Path(tmp) / "absent.json"), "--embodiment", "arx_x5"],
            ):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    stats.main([*argv, "--output", str(output)])
                self.assertEqual(cm.exception.code, 2)
            source.write_text("{", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                stats.main(["--stats", str(source), "--embodiment", "arx_x5",
                            "--output", str(output)])
            self.assertFalse(output.exists())


class PrepareActionStatsTest(unittest.TestCase):
    """policy_server's --action-stats handling: convert only what Motubrain cannot read."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, name, data):
        path = self.dir / name
        text = json.dumps(data)
        path.write_text(text, encoding="utf-8")
        return path, text

    def prepare(self, path, **kwargs):
        result, converted = stats.prepare_action_stats(path, directory=str(self.dir), **kwargs)
        if converted:
            self.addCleanup(result.unlink, missing_ok=True)
        return result, converted

    def test_motubrain_readable_files_pass_through_unchanged(self):
        low, high = _bounds()
        for name, data in (
            # center/scale override (e.g. an Astribot normalization override)
            ("override.json", {"center": [0.0] * MODEL_DIM, "scale": [1.0] * MODEL_DIM,
                               "epsilon": 1e-3, "clip": [-5, 5]}),
            # settings object pointing at a stats export
            ("settings.json", {"file": "pt3_stats.json", "embodiment": "astribot_s1",
                               "quantile": "q99", "epsilon": 0.001, "clip": [-5, 5]}),
        ):
            path, text = self.write(name, data)
            result, converted = self.prepare(path)
            self.assertFalse(converted, name)
            self.assertEqual(result, path, name)
            self.assertEqual(path.read_text(encoding="utf-8"), text, name)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()),
                         ["override.json", "settings.json"])  # no temporary files

    def test_global_only_export_is_converted(self):
        low, high = _bounds()
        path, text = self.write("action_stats.json", _stats(low, high))
        result, converted = self.prepare(path)
        self.assertTrue(converted)
        self.assertNotEqual(result, path)
        self.assertEqual(json.loads(result.read_text(encoding="utf-8")),
                         stats.convert(_stats(low, high), "arx_x5"))
        self.assertEqual(path.read_text(encoding="utf-8"), text)  # original untouched

    def test_export_with_stepwise_bounds_is_rejected(self):
        low, high = _bounds()
        data = _stats(low, high)
        data["arx_x5"]["action_norm"]["stepwise"] = {"q99": {"action_min": [low], "action_max": [high]}}
        path, _ = self.write("rw_stats.json", data)
        with self.assertRaisesRegex(ValueError, "per-step bounds.*action.normalization"):
            self.prepare(path)

    def test_embodiment_selection(self):
        low, high = _bounds()
        data = {**_stats(low, high, embodiment="arx_x5"), **_stats(low, high, embodiment="other")}
        path, _ = self.write("multi.json", data)
        with self.assertRaisesRegex(ValueError, "--action-stats-embodiment"):
            self.prepare(path)
        result, converted = self.prepare(path, embodiment="arx_x5")
        self.assertTrue(converted)
        with self.assertRaisesRegex(ValueError, "no statistics for embodiment 'missing'"):
            self.prepare(path, embodiment="missing")

    def test_unreadable_file(self):
        with self.assertRaisesRegex(ValueError, "cannot read action statistics"):
            self.prepare(self.dir / "missing.json")
        bad = self.dir / "bad.json"
        bad.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cannot read action statistics"):
            self.prepare(bad)


def _robot_module():
    try:
        importlib.import_module("torch")
        return importlib.import_module("motubrain2.data.robot")
    except ImportError:
        return None


@unittest.skipIf(_robot_module() is None, "needs torch and the Motubrain 2.0 package")
class MotubrainAcceptsOverrideTest(unittest.TestCase):
    def test_robodojo_action_profile_normalizes_valid_slots(self):
        import torch

        robot = _robot_module()
        low, high = _bounds()
        override = stats.convert(_stats(low, high), "arx_x5")
        spec = dict(json.loads(ROBODOJO.read_text(encoding="utf-8"))["action"])
        spec["normalization"] = override
        actions = robot.RobotActionProfile(spec, MODEL_DIM, base_dir=ROBODOJO.parent)

        valid = actions.active.nonzero().flatten().tolist()
        self.assertEqual(len(valid), 32)  # 14 joint/gripper slots + 18 prediction-only slots
        self.assertTrue(torch.equal(actions.normalized, actions.active))
        center = torch.tensor(override["center"], dtype=actions.center.dtype)
        scale = torch.tensor(override["scale"], dtype=actions.scale.dtype)
        self.assertTrue(torch.allclose(actions.center[valid], center[valid]))
        self.assertTrue(torch.allclose(actions.scale[valid], scale[valid]))
        padding = ~actions.active
        self.assertTrue(torch.equal(actions.center[padding], torch.zeros(int(padding.sum()))))
        self.assertTrue(torch.equal(actions.scale[padding], torch.ones(int(padding.sum()))))

        # The override file form works too (this is what --action-stats passes).
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "override.json"
            path.write_text(json.dumps(override), encoding="utf-8")
            spec["normalization"] = str(path)
            from_file = robot.RobotActionProfile(spec, MODEL_DIM)
        self.assertTrue(torch.equal(from_file.normalized, actions.normalized))
        self.assertTrue(torch.equal(from_file.scale, actions.scale))


    def test_released_export_works_through_prepare_action_stats(self):
        """What policy_server does with --action-stats action_stats.json."""
        import torch

        robot = _robot_module()
        low, high = _bounds()
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp) / "action_stats.json"
            export.write_text(json.dumps(_stats(low, high)), encoding="utf-8")
            prepared, converted = stats.prepare_action_stats(export, directory=tmp)
            self.assertTrue(converted)
            spec = dict(json.loads(ROBODOJO.read_text(encoding="utf-8"))["action"])
            spec["normalization"] = str(prepared)  # how motubrain2.data.raw passes --action-stats
            actions = robot.RobotActionProfile(spec, MODEL_DIM, base_dir=ROBODOJO.parent)
            self.assertEqual(int(actions.normalized.sum()), 32)
            # Without conversion Motubrain rejects the same export.
            spec["normalization"] = str(export)
            with self.assertRaises(KeyError):
                robot.RobotActionProfile(spec, MODEL_DIM, base_dir=ROBODOJO.parent)
        del torch


if __name__ == "__main__":
    unittest.main()
