"""Reset a RoboTwin task and render an observation without any policy server.

Usage::

    cd "$ROBOTWIN_DIR" && python -m controllers.simulation.robotwin.reset_smoke \
        --task beat_block_hammer [--num-episodes 1] [--max-seed-attempts N]
"""

from __future__ import annotations

import argparse
import time
from typing import List, Optional

import numpy as np

from controllers import simulation
from controllers.simulation.common.worker import parse_overrides
from utils.logging_utils import setup_logger

logger = setup_logger("RoboTwinResetSmoke")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--max-seed-attempts", type=int, default=None,
                        help="Cap on expert seeds per reset (default: unlimited).")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="Override a config.yaml field.")
    args = parser.parse_args(argv)
    if args.num_episodes < 1:
        parser.error("--num-episodes must be >= 1")
    if args.max_seed_attempts is not None and args.max_seed_attempts < 1:
        parser.error("--max-seed-attempts must be >= 1")

    overrides = parse_overrides(args.overrides)
    if args.max_seed_attempts is not None:
        overrides["expert_max_seed_attempts"] = args.max_seed_attempts
    controller = simulation.get_controller("robotwin", **overrides)
    controller.start()
    controller.set_task(args.task)
    try:
        for episode in range(args.num_episodes):
            started_at = time.monotonic()
            logger.info("Reset start: task=%s episode=%d max_seed_attempts=%s",
                        args.task, episode, args.max_seed_attempts or "unlimited")
            controller.reset()
            observation = controller.get_observation()
            if observation is None:
                raise RuntimeError("controller returned no observation after reset")
            if not observation.images:
                raise RuntimeError("controller returned no rendered images after reset")
            image_summary = {
                name: {
                    "shape": tuple(np.asarray(image).shape),
                    "dtype": str(np.asarray(image).dtype),
                    "range": (int(np.asarray(image).min()), int(np.asarray(image).max())),
                }
                for name, image in observation.images.items()
            }
            logger.info("Observation ready: images=%s state_shape=%s instruction=%r",
                        image_summary, tuple(np.asarray(observation.state).shape),
                        observation.instruction)
            logger.info("Reset passed: task=%s episode=%d elapsed=%.1fs",
                        args.task, episode, time.monotonic() - started_at)
    finally:
        controller.stop()


if __name__ == "__main__":
    main()
