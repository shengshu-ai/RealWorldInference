import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from policy.policies.motubrain2.checkpoint_stats import read_training_stats


def training_source(embodiment, center):
    normalizer = {
        "center": center,
        "scale": np.ones_like(center),
        "mask": center > 0,
    }
    action_profile = {
        "_normalizer": {"normalizers": {embodiment: normalizer}},
        "normalization": {"eps": 0.001, "clip": [-1, 1]},
    }
    return {"dataset": {"config": {"adapter": {"action_profile": action_profile}}}}


class TrainingStatsTest(unittest.TestCase):
    def read_sources(self, sources):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(yaml.dump({"data": {"dataloader": {"sources": sources}}}))
            return read_training_stats(path, "test_arm")

    def test_stepwise_stats_preserve_values_mask_and_training_epsilon(self):
        center = np.array([[0, 1, 2], [-1, 3, 4]], order="F", dtype=">f4")
        source = training_source("test_arm", center)
        stats = self.read_sources({"first": source, "identical": source})
        self.assertEqual(stats, {
            "center": center.tolist(),
            "scale": np.ones_like(center).tolist(),
            "mask": (center > 0).tolist(),
            "epsilon": 0.001,
        })

    def test_per_dimension_stats_select_the_requested_embodiment(self):
        source = training_source("test_arm", np.array([2.0, -0.5]))
        other = training_source("other_arm", np.array([41.0]))
        self.assertEqual(self.read_sources({"other": other, "selected": source})["center"], [2.0, -0.5])
        with self.assertRaisesRegex(ValueError, "no embedded training normalizer"):
            self.read_sources({"other": other})

    def test_conflicting_training_sources_require_explicit_override(self):
        first = training_source("test_arm", np.array([2.0]))
        second = training_source("test_arm", np.array([0.5]))
        with self.assertRaisesRegex(ValueError, "training sources disagree"):
            self.read_sources({"first": first, "second": second})
