"""Checkpoint-local action statistics used by the policy server."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from policy.policies.motubrain2.stats import checkpoint_action_stats


class CheckpointStatsResolutionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bundle = Path(tmp.name) / "checkpoint"
        self.output = Path(tmp.name) / "runtime"
        self.bundle.mkdir()
        self.output.mkdir()

    def configure(self, normalization):
        profile = {"action": {"normalization": normalization}}
        (self.bundle / "config.json").write_text(
            json.dumps({"embodiments": {"arm": profile}}), encoding="utf-8"
        )

    def resolve(self, model=None):
        path = checkpoint_action_stats(model or self.bundle, "arm", self.output)
        self.assertEqual(path.parent, self.output)
        return json.loads(path.read_text(encoding="utf-8"))

    def test_inline_normalization(self):
        values = {"center": [[1.0, 2.0]], "scale": [[2.0, 3.0]], "mask": [[True, False]]}
        self.configure(values)
        self.assertEqual(self.resolve(), values)

    def test_descriptor_and_bounds_resolve_from_bundle(self):
        (self.bundle / "settings").mkdir()
        (self.bundle / "data").mkdir()
        bounds = self.bundle / "data" / "bounds.json"
        bounds.write_text("{}", encoding="utf-8")
        settings = {"file": "data/bounds.json", "embodiment": "arm", "epsilon": 0.001}
        (self.bundle / "settings" / "stats.json").write_text(
            json.dumps(settings), encoding="utf-8"
        )
        self.configure("settings/stats.json")
        self.assertEqual(self.resolve(), {**settings, "file": str(bounds.resolve())})

    def test_missing_checkpoint_statistics(self):
        with self.assertRaises(ValueError) as exc:
            self.resolve()
        self.assertIn(str(self.bundle), str(exc.exception))
        self.assertEqual(list(self.output.iterdir()), [])

    def test_archived_weight_uses_parent_of_ckpts(self):
        config = self.bundle / "config.yaml"
        config.touch()
        weights = self.bundle / "ckpts" / "step-2000.safetensors"
        weights.parent.mkdir()
        weights.touch()
        values = {"center": [1.0], "scale": [2.0], "mask": [True]}
        with patch("policy.policies.motubrain2.checkpoint_stats.read_training_stats",
                   return_value=values) as read:
            self.assertEqual(self.resolve(weights), values)
            read.assert_called_once_with(config, "arm")
