"""Serve Motubrain 2.0 on loopback for an SSH-forwarded slave or a simulator.

A released model selects its robot profile through ``sampling.json`` (the ``io_contract`` field). For
legacy assets, an explicit ``--profile`` reads
the embodiment from the profile's ``rwi`` section (see
``policy/policies/motubrain2/profile.py``): ``policy/profiles/astribot_pt3.json``
for the Astribot S1, ``policy/profiles/robocasa365.json`` for RoboCasa365,
``policy/profiles/robotwin.json`` for RoboTwin 2.0 (copied next to the released
``rw_n2_q1.json``) and ``policy/profiles/robodojo.json`` for RoboDojo (with
``--sampler consistency --steps 4`` and its released ``action_stats.json`` as
``--action-stats``). Quantile statistics exports with only global bounds are
converted to Motubrain's ``center``/``scale`` form at startup; files Motubrain
already reads are passed through unchanged.
"""

import argparse
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from motubrain2.inference.policy import RawPolicy
from motubrain2.data.raw import add_raw_options

from policy.direct_server import DirectPolicyServer
from policy.policies.motubrain2.io_contract import find_contract, load_contract
from policy.policies.motubrain2.policy import Motubrain2Policy
from policy.policies.motubrain2.profile import adapter_config, missing_normalization_file
from policy.policies.motubrain2.stats import checkpoint_action_stats, prepare_action_stats
from policy.runtime import PolicyRuntime
from utils.logging_utils import setup_logger

logger = setup_logger("PolicyServer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True,
        help="Archived checkpoint safetensors file or native Motubrain bundle",
    )
    parser.add_argument(
        "--calibration", type=Path, default=None,
        help="Override the bundled Astribot S1 head-camera calibration JSON",
    )
    parser.add_argument(
        "--action-stats-embodiment", default=None,
        help="Embodiment key to use when an --action-stats export holds several",
    )
    parser.add_argument("--io-contract", type=Path, help="Release sampling.json with embedded io_contract (default: discover next to the weights)")
    parser.add_argument("--mxfp8", action="store_true", help="Use the standalone model-mxfp8.safetensors weights")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--policy-id", default="motubrain2-astribot-direct")
    parser.add_argument("--sampler", choices=("euler", "consistency"),
                        help="Override the checkpoint sampler")
    parser.add_argument("--steps", type=int, help="Override the checkpoint sampling steps")
    add_raw_options(parser)
    # Native inference needs an explicit selection; a one-embodiment release
    # already carries that selection. Keep the two CLI options mutually exclusive.
    for group in parser._mutually_exclusive_groups:
        if {action.dest for action in group._group_actions} == {"profile", "embodiment"}:
            group.required = False
    parser.set_defaults(
        video_shift=None,
        action_shift=None,
        bf16=True,
        seed=42,
        increment_seed=True,
        compile=False,
        multistream="off",
        async_io=False,
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    contract = None
    try:
        path = args.io_contract or find_contract(args.model)
        if path is not None:
            contract = load_contract(args.model, args.embodiment, args.profile, contract_path=path,
                                     mxfp8=args.mxfp8, action_stats=args.action_stats)
            args.model = contract.bundle_dir
            args.embodiment = None  # RawPolicy accepts the selected external profile.
            args.profile = contract.profile
            if args.action_stats_embodiment and args.action_stats_embodiment != contract.embodiment:
                raise ValueError("--action-stats-embodiment conflicts with the checkpoint I/O contract")
            args.action_stats = None  # The selected profile already binds the verified statistics.
            logger.info("Verified %s for %s using %s", contract.weight, contract.embodiment, contract.contract_path)
        else:
            if args.profile is None:
                raise ValueError("Missing sampling.json. Download the complete model snapshot or pass "
                                 "--profile for an older checkpoint.")
            logger.warning("No sampling.json found for %s. Using %s without checkpoint verification.",
                           args.model, args.profile)
            if args.sampler is None:
                args.sampler = "consistency"
            if args.steps is None:
                args.steps = 4
            args.video_shift, args.action_shift = 6.0, 1.0
        profile_path = args.profile
        config = adapter_config(profile_path)
    except ValueError as exc:
        parser.error(str(exc))
    # Motubrain reads the statistics at construction time. Keep converted files
    # private to this launch and remove them before the server accepts requests.
    with TemporaryDirectory(prefix="rwi-action-stats-") as temporary:
        if contract is None:
            try:
                if args.action_stats:
                    stats, converted = prepare_action_stats(
                        args.action_stats, embodiment=args.action_stats_embodiment, directory=temporary)
                    if converted:
                        logger.info("Converted quantile statistics from %s", args.action_stats)
                    args.action_stats = str(stats)
                elif config.checkpoint_stats_embodiment:
                    args.action_stats = str(checkpoint_action_stats(
                        args.model, config.checkpoint_stats_embodiment, Path(temporary)))
                    logger.info("Loaded %s action statistics from checkpoint %s",
                                config.checkpoint_stats_embodiment, args.model)
                elif config.requires_action_stats:
                    parser.error(f"--action-stats is required by profile {profile_path}")
                else:
                    missing = missing_normalization_file(profile_path)
                    if missing is not None:
                        parser.error(f"profile {profile_path} reads missing statistics {missing}; "
                                     f"copy the profile next to {missing.name} or pass --action-stats")
            except ValueError as exc:
                parser.error(f"{exc}. Use --action-stats PATH to supply an explicit override.")
        logger.info("Loading %s from %s", args.policy_id, args.model)
        raw_policy = RawPolicy.from_options(args)
        if contract is not None:
            contract.check_codec(raw_policy.processor.actions, raw_policy.processor.action_steps)

    policy = Motubrain2Policy(raw_policy=raw_policy, profile=profile_path,
                              calibration_path=args.calibration)
    try:
        server = DirectPolicyServer(PolicyRuntime(policy), host="127.0.0.1", port=args.port)
        asyncio.run(server.serve())
    except KeyboardInterrupt:
        pass
    finally:
        policy.close()


if __name__ == "__main__":
    main()
