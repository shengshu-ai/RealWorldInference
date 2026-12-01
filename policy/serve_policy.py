"""Serve any BasePolicy subclass over the direct WebSocket protocol.

Usage (from the repository root, or with it on ``PYTHONPATH``)::

    python -m policy.serve_policy \\
        --policy-path /path/to/my_code \\
        --policy my_pkg.policy:MyPolicy \\
        --policy-kwargs '{"checkpoint": "/path/to/ckpt", "device": "cuda:0"}' \\
        --port 8765

The policy is constructed (and its model loaded) before the port is opened, so
an open port means the server is ready. The README section "Serving your own
policy" documents the full contract; in short:

* Lifecycle: one WebSocket session per episode. On ``hello`` the server calls
  ``set_session_id``, ``reset``, ``set_instruction`` and ``get_wire_config``;
  for every request it calls ``update_obs(observation)`` then ``get_action()``.
  The ``hello`` instruction overwrites ``observation.instruction``.
  ``close()`` runs once at shutdown (Ctrl+C or SIGTERM).
* Observation: ``images[view]`` is ``uint8`` RGB ``[T, H, W, 3]`` (``T = 1``
  with the default ``video_length``), ``state`` a 1-D ``float32`` vector, and
  ``kwargs`` holds ``obs_step``, ``obs_send_timestamp`` and simulator extras.
* Action: ``Action(action=array)`` with a numeric ``[N, D]`` chunk or one
  ``[D]`` row. Torch-like tensors are converted to NumPy; non-numeric actions
  are rejected.
* WireConfig (``utils.message``): ``video_length`` (1, N or -1),
  ``video_action_rate``, ``image_format`` (``jpeg``, ``png`` or ``raw``) and
  ``jpeg_quality``; a simulator's ``executor.observation`` config overrides it.
* Limits: one active session at a time (a second client gets a retryable
  "busy" error), ``--handshake-timeout`` / ``--frame-timeout`` (30 s each) and
  64 MiB observation frames (``MAX_FRAME_BYTES`` in ``policy.direct_server``).
  Observations are unpickled: keep the default ``--host 127.0.0.1`` and use an
  SSH tunnel.

A minimal policy that returns the current state as a 10-step chunk (it holds
the RoboTwin robot still)::

    import numpy as np

    from policy.policies.base_policy import BasePolicy
    from utils.message import Action, WireConfig


    class HoldPolicy(BasePolicy):
        def __init__(self, chunk_size=10):  # BasePolicy.__init__ is abstract
            self.chunk_size = int(chunk_size)
            self.obs = None

        def reset(self):  # start of every session (episode)
            self.obs = None

        def get_wire_config(self):  # optional; these are the defaults
            return WireConfig(video_length=1, image_format="jpeg")

        def update_obs(self, observation):  # get_action() gets no arguments: keep it
            self.obs = observation

        def get_action(self):
            state = np.asarray(self.obs.state, dtype=np.float32)  # [D]
            return Action(action=np.tile(state, (self.chunk_size, 1)))  # [N, D]
"""

import argparse
import asyncio
import importlib
import inspect
import ipaddress
import json
import signal
import sys
from pathlib import Path

import yaml

from policy.direct_server import DirectPolicyServer
from policy.policies.base_policy import BasePolicy
from policy.runtime import PolicyRuntime
from utils.logging_utils import setup_logger

logger = setup_logger("ServePolicy")


class PolicyLoadError(Exception):
    """The --policy spec or its keyword arguments cannot be resolved."""


def add_policy_paths(paths) -> None:
    """Prepend directories to ``sys.path``, keeping the given order."""
    resolved = []
    for raw in paths or ():
        path = Path(raw).expanduser().resolve()
        if not path.is_dir():
            raise PolicyLoadError(f"--policy-path {raw!r} is not a directory")
        resolved.append(str(path))
    for path in reversed(resolved):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    if resolved:
        importlib.invalidate_caches()


def load_policy_class(spec: str) -> type:
    """Resolve ``MODULE:CLASS`` to a BasePolicy subclass."""
    module_name, sep, class_name = (spec or "").partition(":")
    module_name, class_name = module_name.strip(), class_name.strip()
    if not sep or not module_name or not class_name or ":" in class_name:
        raise PolicyLoadError(
            f"--policy must look like 'package.module:ClassName', got {spec!r}"
        )
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name and (module_name == exc.name or module_name.startswith(exc.name + ".")):
            raise PolicyLoadError(
                f"cannot find module {module_name!r} ({exc}); add the directory "
                "that contains it with --policy-path"
            ) from exc
        raise PolicyLoadError(
            f"importing {module_name!r} failed: {exc} (install it in the policy environment)"
        ) from exc
    cls = module
    for part in class_name.split("."):
        try:
            cls = getattr(cls, part)
        except AttributeError as exc:
            raise PolicyLoadError(
                f"module {module_name!r} has no attribute {class_name!r}"
            ) from exc
    if not isinstance(cls, type) or not issubclass(cls, BasePolicy):
        raise PolicyLoadError(
            f"{spec!r} is not a subclass of policy.policies.base_policy.BasePolicy"
        )
    if inspect.isabstract(cls):
        missing = ", ".join(sorted(cls.__abstractmethods__))
        raise PolicyLoadError(f"{spec!r} is abstract; implement: {missing}")
    return cls


def load_policy_kwargs(inline: str = None, file: str = None) -> dict:
    """Merge kwargs from a JSON/YAML file and inline JSON (inline wins)."""
    kwargs = {}
    if file:
        path = Path(file).expanduser()
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise PolicyLoadError(f"cannot read --policy-kwargs-file {file!r}: {exc}") from exc
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise PolicyLoadError(f"--policy-kwargs-file {file!r} must contain a mapping")
        kwargs.update(data)
    if inline:
        try:
            data = json.loads(inline)
        except ValueError as exc:
            raise PolicyLoadError(f"--policy-kwargs is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise PolicyLoadError("--policy-kwargs must be a JSON object")
        kwargs.update(data)
    for key in kwargs:
        if not isinstance(key, str):
            raise PolicyLoadError(f"policy kwargs keys must be strings, got {key!r}")
    return kwargs


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve any BasePolicy subclass over the direct WebSocket protocol.",
    )
    parser.add_argument(
        "--policy", required=True, metavar="MODULE:CLASS",
        help="BasePolicy subclass to serve, e.g. my_pkg.policy:MyPolicy",
    )
    parser.add_argument(
        "--policy-path", action="append", default=[], metavar="DIR",
        help="Directory prepended to sys.path before importing (repeatable)",
    )
    parser.add_argument(
        "--policy-kwargs", metavar="JSON",
        help="JSON object passed to the policy constructor; overrides the file",
    )
    parser.add_argument(
        "--policy-kwargs-file", metavar="PATH",
        help="JSON or YAML file with constructor keyword arguments",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--handshake-timeout", type=float, default=30.0,
        help="Seconds to wait for a client hello (default: 30)",
    )
    parser.add_argument(
        "--frame-timeout", type=float, default=30.0,
        help="Seconds to wait for an observation frame or a send (default: 30)",
    )
    return parser


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


async def _serve_until_signalled(server: DirectPolicyServer) -> None:
    task = asyncio.ensure_future(server.serve())
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, task.cancel)
        except (NotImplementedError, RuntimeError):
            pass
    try:
        await task
    except asyncio.CancelledError:
        logger.info("Shutting down.")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.handshake_timeout <= 0 or args.frame_timeout <= 0:
        parser.error("timeouts must be positive")

    try:
        add_policy_paths(args.policy_path)
        policy_cls = load_policy_class(args.policy)
        kwargs = load_policy_kwargs(args.policy_kwargs, args.policy_kwargs_file)
    except PolicyLoadError as exc:
        logger.error("%s", exc)
        return 2

    if not is_loopback(args.host):
        logger.warning(
            "Binding to non-loopback host %s. Observation frames are unpickled, so "
            "anyone who can reach this port can execute code on this machine. "
            "Prefer --host 127.0.0.1 with an SSH tunnel.", args.host,
        )

    # SIGTERM (sent by run_eval.sh cleanup) behaves like Ctrl+C, so close() runs.
    signal.signal(signal.SIGTERM, _raise_interrupt)
    # Load the model before listening: an open port is the readiness signal.
    logger.info("Loading %s with kwargs %s", args.policy, sorted(kwargs))
    try:
        policy = policy_cls(**kwargs)
    except KeyboardInterrupt:
        logger.info("Interrupted while loading, exiting.")
        return 130
    except Exception:
        logger.exception("Constructing %s failed", args.policy)
        return 1

    try:
        server = DirectPolicyServer(
            PolicyRuntime(policy), host=args.host, port=args.port,
            handshake_timeout=args.handshake_timeout, frame_timeout=args.frame_timeout,
        )
        asyncio.run(_serve_until_signalled(server))
    except KeyboardInterrupt:
        logger.info("Interrupted, exiting.")
    except OSError as exc:
        logger.error("Cannot serve on %s:%s: %s", args.host, args.port, exc)
        return 1
    finally:
        try:
            policy.close()
        except Exception:
            logger.exception("policy.close() failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
