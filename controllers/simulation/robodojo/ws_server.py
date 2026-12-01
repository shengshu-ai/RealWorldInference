"""Serve RoboDojo's XPolicyLab WebSocket protocol and forward to RWI policy servers.

Usage::

    python -m controllers.simulation.robodojo.ws_server \
        --policy-url ws://127.0.0.1:8765 --port 19000 --action-type joint

With ``--num-envs N > 1`` pass N policy URLs (comma separated or repeated
``--policy-url``), one per environment: each RWI policy server accepts a
single active session.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, List, Optional, Tuple

_RWI_ROOT = Path(__file__).resolve().parents[3]
if str(_RWI_ROOT) not in sys.path:
    sys.path.insert(0, str(_RWI_ROOT))

from controllers.simulation.robodojo.bridge import (  # noqa: E402
    RoboDojoBatchBridge,
    RoboDojoBridge,
)
from utils.logging_utils import setup_logger  # noqa: E402

logger = setup_logger("RoboDojoBridge")

# run_eval.sh waits for this line in the bridge log.
READY_LINE = "RoboDojo bridge listening"


def _add_xpolicylab_to_path(robodojo_root: Optional[str]) -> Path:
    if not robodojo_root:
        raise RuntimeError("set ROBODOJO_ROOT or pass --robodojo-root (RoboDojo checkout)")
    configured = Path(robodojo_root).expanduser()
    if configured.name == "XPolicyLab":
        xpolicy_root, root = configured, configured.parent
    else:
        xpolicy_root, root = configured / "XPolicyLab", configured

    model_server = xpolicy_root / "client_server" / "ws" / "model_server.py"
    if not model_server.is_file():
        raise FileNotFoundError(f"XPolicyLab PolicyServer not found at {model_server}")

    # model_server imports both ``client_server`` and ``XPolicyLab`` as
    # top-level packages: the XPolicyLab directory and its parent.
    for path in (xpolicy_root, root):
        text = str(path.resolve())
        if text not in sys.path:
            sys.path.insert(0, text)
    return xpolicy_root


def load_policy_server(robodojo_root: Optional[str]) -> Tuple[Any, Any]:
    """Import XPolicyLab's ``PolicyServer`` and ``PolicyServerConfig``."""
    xpolicy_root = _add_xpolicylab_to_path(robodojo_root)
    try:
        module = importlib.import_module("client_server.ws.model_server")
    except ImportError as exc:
        raise ImportError(
            f"Cannot import XPolicyLab WebSocket server from {xpolicy_root} "
            f"(missing {getattr(exc, 'name', None) or exc}). Install its server "
            "dependencies: pip install msgpack msgpack-numpy websockets pydantic h5py"
        ) from exc
    return module.PolicyServer, module.PolicyServerConfig


def _json_mapping(value: str) -> dict:
    try:
        result = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON view mapping: {exc}") from exc
    if not isinstance(result, dict):
        raise argparse.ArgumentTypeError("view mapping JSON must decode to an object")
    return result


def split_policy_urls(values: Optional[List[str]]) -> List[str]:
    urls: List[str] = []
    for value in values or []:
        urls.extend(part.strip() for part in value.split(",") if part.strip())
    return urls


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--policy-url", action="append", required=True,
        help="RWI policy server URL (ws://host:port); one per env when --num-envs > 1",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=19000)
    parser.add_argument("--action-type", choices=("ee", "joint"), default="ee")
    parser.add_argument("--env-cfg", default="arx_x5")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument(
        "--view-map-json", type=_json_mapping, default=None,
        help='RoboDojo camera -> policy view JSON, e.g. \'{"cam_head":"cam_high"}\'',
    )
    parser.add_argument(
        "--robodojo-root", default=os.environ.get("ROBODOJO_ROOT"),
        help="RoboDojo checkout containing XPolicyLab/ (default: $ROBODOJO_ROOT)",
    )
    return parser


def build_model(args: argparse.Namespace, stack: ExitStack) -> Any:
    """Create the XPolicyLab model object (single bridge or batch bridge)."""
    if args.num_envs < 1:
        raise ValueError("--num-envs must be positive")
    urls = split_policy_urls(args.policy_url)
    if len(urls) != args.num_envs:
        raise ValueError(
            f"--num-envs {args.num_envs} needs exactly {args.num_envs} policy URL(s), "
            f"got {len(urls)}: each RWI policy server serves one session at a time"
        )
    if len(set(urls)) != len(urls):
        raise ValueError("policy URLs must be distinct")
    bridges = []
    for url in urls:
        bridge = RoboDojoBridge(
            url, action_type=args.action_type, env_cfg=args.env_cfg,
            view_map=args.view_map_json,
        )
        stack.callback(bridge.close)
        bridges.append(bridge)
    return bridges[0] if args.num_envs == 1 else RoboDojoBatchBridge(bridges)


async def _serve(args: argparse.Namespace) -> None:
    policy_server_cls, policy_server_config_cls = load_policy_server(args.robodojo_root)
    with ExitStack() as stack:
        model = build_model(args, stack)
        server = policy_server_cls(
            model, policy_server_config_cls(host=args.host, port=args.port),
        )
        try:
            await server.start()
            logger.info(
                "%s on ws://%s:%s action_type=%s num_envs=%d -> %s",
                READY_LINE, args.host, args.port, args.action_type, args.num_envs,
                ", ".join(split_policy_urls(args.policy_url)),
            )
            await server.serve_forever()
        finally:
            await server.stop()


def main(argv: Optional[List[str]] = None) -> None:
    # XPolicyLab logs through the stdlib root configuration.
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    try:
        asyncio.run(_serve(args))
    except KeyboardInterrupt:
        logger.info("RoboDojo bridge stopped")


if __name__ == "__main__":
    main()
