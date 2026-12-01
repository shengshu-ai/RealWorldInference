"""Convert quantile action statistics into a Motubrain 2.0 ``--action-stats`` file.

Training pipelines often store canonical action bounds as::

    {"<embodiment>": {"action_norm": {"global": {"q99": {"action_min": [...],
                                                         "action_max": [...]}}}}}

Motubrain 2.0 reads its ``file`` form only when it also contains ``stepwise``
bounds, so this tool writes the equivalent ``center``/``scale`` override
(``center = (max + min) / 2``, ``scale = (max - min) / 2``), which maps the
bounds to [-1, 1] exactly like quantile normalization::

    python -m policy.policies.motubrain2.stats \\
        --stats /path/to/checkpoint_dir/stats.json --embodiment arx_x5 \\
        --output /path/to/checkpoint_dir/motubrain_action_stats.json

``python -m policy.policy_server --action-stats`` also accepts such a file
directly and converts it at startup (see ``prepare_action_stats``); this tool
remains useful to inspect or ship the converted file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def convert(
    stats: Dict[str, Any],
    embodiment: str,
    *,
    quantile: str = "q99",
    scope: str = "global",
    epsilon: float = 1e-6,
    clip: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Return a Motubrain normalization override built from quantile bounds."""
    try:
        bounds = stats[embodiment]["action_norm"][scope][quantile]
        low, high = bounds["action_min"], bounds["action_max"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"stats has no {embodiment}.action_norm.{scope}.{quantile}.action_min/action_max"
        ) from exc
    if (not isinstance(low, list) or not isinstance(high, list)
            or len(low) != len(high) or not low):
        raise ValueError("action_min and action_max must be equal-length lists")
    if any(isinstance(v, list) for v in low + high):
        raise ValueError("only per-dimension [D] bounds are supported, not per-step bounds")
    if not all(math.isfinite(v) for v in low + high):
        raise ValueError("action bounds must be finite")
    if any(hi < lo for lo, hi in zip(low, high)):
        raise ValueError("action_max must not be below action_min")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    result: Dict[str, Any] = {
        "center": [(lo + hi) / 2 for lo, hi in zip(low, high)],
        "scale": [(hi - lo) / 2 for lo, hi in zip(low, high)],
        "epsilon": epsilon,
    }
    if "mask" in bounds:
        result["mask"] = bounds["mask"]
    if clip is not None:
        if len(clip) != 2 or not clip[0] <= clip[1]:
            raise ValueError("clip must be [minimum, maximum]")
        result["clip"] = list(clip)
    return result


def _is_quantile_export(data: Any) -> bool:
    """True for ``{embodiment: {"action_norm": {...}}}`` files (no Motubrain settings keys)."""
    return (
        isinstance(data, dict)
        and bool(data)
        and not ({"center", "scale", "file"} & set(data))
        and all(isinstance(v, dict) and isinstance(v.get("action_norm"), dict)
                for v in data.values())
    )


def checkpoint_action_stats(model: Path, embodiment: str, directory: Path) -> Path:
    """Prepare a Motubrain override from the selected checkpoint, inside directory."""
    root = model if model.is_dir() else model.parent
    if not model.is_dir() and root.name == "ckpts":
        root = root.parent
    yaml_path = next((root / name for name in ("config.yaml", "config.yml")
                      if (root / name).is_file()), None)
    if yaml_path is not None:
        from .checkpoint_stats import read_training_stats

        settings = read_training_stats(yaml_path, embodiment)
    else:
        # Native bundles keep each embodiment's raw profile and assets together.
        config = root / "config.json"
        try:
            profile = json.loads(config.read_text(encoding="utf-8"))["embodiments"][embodiment]
            settings = profile["action"]["normalization"]
            if isinstance(settings, str):
                settings = json.loads((root / settings).read_text(encoding="utf-8"))
            if not isinstance(settings, dict) or not ({"center", "scale"} <= settings.keys()
                                                       or "file" in settings):
                raise ValueError("expected normalization constants or a statistics file")
            if "file" in settings:
                # Motubrain resolves nested filenames relative to the external RWI profile.
                bounds = (root / settings["file"]).resolve()
                if not bounds.is_file():
                    raise ValueError(f"missing normalization bounds: {bounds}")
                settings["file"] = str(bounds)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"cannot read {embodiment} normalization from {config}: {exc}") from exc
    output = directory / "checkpoint-action-stats.json"
    output.write_text(json.dumps(settings, allow_nan=False), encoding="utf-8")
    return output


def prepare_action_stats(
    path: os.PathLike | str,
    *,
    embodiment: Optional[str] = None,
    quantile: str = "q99",
    directory: Optional[str] = None,
) -> Tuple[Path, bool]:
    """Return a path Motubrain's ``--action-stats`` can read, converting if needed.

    Files Motubrain already reads (a ``center``/``scale`` override or a settings
    object with ``file``) are returned unchanged with ``False``. A quantile export
    with only global bounds is converted into a temporary ``center``/``scale``
    file, returned with ``True``; the caller removes it. An export that also has
    ``stepwise`` bounds is rejected: it belongs in the profile's
    ``action.normalization`` (``{"file": ..., "embodiment": ...}``), because its
    per-step bounds are needed for relative action fields.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read action statistics {path}: {exc}") from exc
    if not _is_quantile_export(data):
        return path, False
    if embodiment is None:
        if len(data) != 1:
            raise ValueError(
                f"{path} holds statistics for {sorted(data)}; choose one with "
                "--action-stats-embodiment"
            )
        embodiment = next(iter(data))
    if embodiment not in data:
        raise ValueError(f"{path} has no statistics for embodiment {embodiment!r}")
    if "stepwise" in data[embodiment]["action_norm"]:
        raise ValueError(
            f"{path} has per-step bounds; reference it from the profile's "
            f'action.normalization as {{"file": "{path.name}", "embodiment": '
            f'"{embodiment}"}} instead of --action-stats'
        )
    override = convert(data, embodiment, quantile=quantile)
    handle, name = tempfile.mkstemp(prefix="motubrain-action-stats-", suffix=".json",
                                    dir=directory)
    with os.fdopen(handle, "w", encoding="utf-8") as f:
        json.dump(override, f)
    return Path(name), True


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stats", type=Path, required=True, help="Quantile stats JSON.")
    parser.add_argument("--embodiment", required=True, help="Top-level key, e.g. arx_x5.")
    parser.add_argument("--quantile", default="q99")
    parser.add_argument("--scope", default="global", choices=("global",))
    parser.add_argument("--epsilon", type=float, default=1e-6,
                        help="Dimensions whose scale is below this stay unnormalized.")
    parser.add_argument("--clip", type=float, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        override = convert(
            json.loads(args.stats.read_text(encoding="utf-8")), args.embodiment,
            quantile=args.quantile, scope=args.scope, epsilon=args.epsilon, clip=args.clip,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(override, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(override['center'])} dimensions)")


if __name__ == "__main__":
    main()
