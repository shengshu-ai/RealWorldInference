"""RWI-side settings of a Motubrain 2.0 profile, read without torch or motubrain2.

A profile JSON is shared by two readers. Motubrain 2.0 (``--profile``) reads the
model fields (``views``, ``latent_frames``, ``action_steps``, ``action``, ...).
RealWorldInference reads its own ``rwi`` section, which describes how robot or
simulator observations map onto the model:

.. code-block:: json

    "rwi": {
      "state_dim": 25,
      "action_dim": 25,
      "state_reference": true,
      "prompt_template": "Instruction: {instruction}",
      "camera_extrinsic": "astribot_head",
      "history": "single",
      "requires_action_stats": true,
      "wire_config": {"video_action_rate": 2, "video_length": 1, "image_format": "raw"}
    }

Motubrain 2.0 reads only the keys it knows from the same file, so the ``rwi``
section does not reach it. Camera names come from ``views[].source``, falling
back to ``views[].name`` exactly as Motubrain's ``prepare_views`` does, and are
not repeated in the ``rwi`` section. ``action_steps`` is the top-level model
field. ``rwi.checkpoint_stats_embodiment`` optionally selects the training
normalizer to read when no explicit statistics file is supplied.
``history`` is ``single`` (one current frame per view) or ``sparse``
(Motubrain's ``sparse_history``: the adapter keeps every frame of the episode
and selects the memory frames itself). ``state_reference`` passes
``observation.state`` to Motubrain as the reference pose for relative action
fields; it needs ``state_dim == action_dim``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from utils.message import WireConfig

RWI_SECTION = "rwi"

# Where the camera-to-base transform for the model comes from.
CAMERA_EXTRINSIC_SOURCES = (
    "astribot_head",  # computed from Astribot joint_state and a calibration file
    "observation",    # observation.kwargs["camera_extrinsic"] (e.g. RoboTwin eef)
    "none",           # the model takes no camera transform
)
# "single": exactly one current frame per view; "sparse": Motubrain sparse history.
HISTORY_MODES = ("single", "sparse")

BUNDLED_PROFILES = Path(__file__).resolve().parents[2] / "profiles"
DEFAULT_PROFILE = BUNDLED_PROFILES / "astribot_pt3.json"

ProfileSource = Union[str, os.PathLike, Mapping[str, Any]]


@dataclass(frozen=True)
class AdapterConfig:
    """How RWI observations and actions map onto one Motubrain 2.0 profile."""

    cameras: Tuple[str, ...]
    state_dim: int
    action_dim: int
    state_reference: bool
    action_steps: int
    prompt_template: str
    camera_extrinsic: str
    history: str
    requires_action_stats: bool
    wire_config: WireConfig
    checkpoint_stats_embodiment: Optional[str] = None

    def prompt(self, instruction: Optional[str]) -> str:
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Motubrain inference requires a task instruction")
        return self.prompt_template.format(instruction=instruction.strip())


def load_profile(source: ProfileSource) -> Dict[str, Any]:
    """Return the profile as a dict from a path or an already parsed mapping."""
    if isinstance(source, Mapping):
        return dict(source)
    path = Path(source)
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Motubrain profile not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Motubrain profile is not valid JSON: {path}: {exc}") from exc
    if not isinstance(profile, dict):
        raise ValueError(f"Motubrain profile must be a JSON object: {path}")
    return profile


def missing_normalization_file(path: Union[str, os.PathLike]) -> Optional[Path]:
    """Return the statistics file named by ``action.normalization.file`` if it is absent.

    Motubrain resolves that file relative to the profile's directory, so a profile
    that names one (RoboTwin's ``rw_n2_q1.json``) must sit beside the released
    statistics. Returns ``None`` when the profile names no file or the file exists.
    """
    path = Path(path)
    normalization = load_profile(path).get("action", {}).get("normalization")
    if not isinstance(normalization, dict) or "file" not in normalization:
        return None
    stats = path.parent / normalization["file"]
    return None if stats.is_file() else stats


def _require_int(section: Mapping[str, Any], key: str, where: str) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{where}.{key} must be a positive integer, got {value!r}")
    return value


def adapter_config(source: ProfileSource) -> AdapterConfig:
    """Parse and validate the ``rwi`` section of a profile."""
    profile = load_profile(source)
    section = profile.get(RWI_SECTION)
    if not isinstance(section, dict):
        raise ValueError(
            f"Motubrain profile has no '{RWI_SECTION}' section; add one that describes "
            "state_dim, action_dim, prompt_template, camera_extrinsic, history and "
            "wire_config (see policy/policies/motubrain2/profile.py)"
        )
    known = {"state_dim", "action_dim", "state_reference", "prompt_template",
             "camera_extrinsic", "history", "requires_action_stats", "wire_config",
             "checkpoint_stats_embodiment"}
    unknown = sorted(set(section) - known)
    if unknown:
        raise ValueError(f"Unknown keys in profile '{RWI_SECTION}' section: {', '.join(unknown)}")

    views = profile.get("views")
    if not isinstance(views, list) or not views:
        raise ValueError("Motubrain profile needs a non-empty 'views' list")
    cameras = []
    for index, view in enumerate(views):
        source_name = view.get("source", view.get("name")) if isinstance(view, dict) else None
        if not isinstance(source_name, str) or not source_name:
            raise ValueError(f"views[{index}] needs a 'name' (or 'source') observation key")
        cameras.append(source_name)
    if len(set(cameras)) != len(cameras):
        raise ValueError(f"views[].source must be unique, got {cameras}")

    where = RWI_SECTION
    template = section.get("prompt_template")
    if not isinstance(template, str) or "{instruction}" not in template:
        raise ValueError(f"{where}.prompt_template must be a string containing '{{instruction}}'")
    try:
        template.format(instruction="")
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"{where}.prompt_template has an invalid placeholder: {exc}") from exc

    camera_extrinsic = section.get("camera_extrinsic")
    if camera_extrinsic not in CAMERA_EXTRINSIC_SOURCES:
        raise ValueError(
            f"{where}.camera_extrinsic must be one of {CAMERA_EXTRINSIC_SOURCES}, "
            f"got {camera_extrinsic!r}"
        )
    history = section.get("history")
    if history not in HISTORY_MODES:
        raise ValueError(f"{where}.history must be one of {HISTORY_MODES}, got {history!r}")
    requires_stats = section.get("requires_action_stats", True)
    if not isinstance(requires_stats, bool):
        raise ValueError(f"{where}.requires_action_stats must be true or false")
    stats_embodiment = section.get("checkpoint_stats_embodiment")
    if stats_embodiment is not None and (
        not isinstance(stats_embodiment, str) or not stats_embodiment.strip()
    ):
        raise ValueError(f"{where}.checkpoint_stats_embodiment must be a nonempty string")
    state_reference = section.get("state_reference")
    if not isinstance(state_reference, bool):
        raise ValueError(f"{where}.state_reference must be true or false")
    has_sparse = profile.get("sparse_history") is not None
    if (history == "sparse") != has_sparse:
        raise ValueError(
            f"{where}.history 'sparse' must be used exactly when the profile sets sparse_history"
        )
    if history == "sparse" and profile.get("observed_frames", 1) != 1:
        raise ValueError("sparse history requires observed_frames == 1")

    wire = section.get("wire_config")
    if not isinstance(wire, dict):
        raise ValueError(f"{where}.wire_config must be an object of WireConfig fields")
    unknown_wire = sorted(set(wire) - set(WireConfig().to_dict()))
    if unknown_wire:
        raise ValueError(f"Unknown WireConfig fields in {where}.wire_config: {', '.join(unknown_wire)}")
    wire_config = WireConfig.from_dict(wire)
    if wire_config.image_format not in ("raw", "png", "jpeg"):
        raise ValueError(f"{where}.wire_config.image_format must be raw, png or jpeg")
    if history == "single" and wire_config.video_length != 1:
        raise ValueError(f"history 'single' requires {where}.wire_config.video_length == 1")
    if history == "sparse" and wire_config.video_length != -1:
        # The adapter must see every stored frame to rebuild the episode timeline.
        raise ValueError(f"history 'sparse' requires {where}.wire_config.video_length == -1")

    state_dim = _require_int(section, "state_dim", where)
    action_dim = _require_int(section, "action_dim", where)
    if state_reference and state_dim != action_dim:
        raise ValueError(f"{where}.state_reference needs state_dim == action_dim")
    return AdapterConfig(
        cameras=tuple(cameras),
        state_dim=state_dim,
        action_dim=action_dim,
        state_reference=state_reference,
        action_steps=_require_int(profile, "action_steps", "profile"),
        prompt_template=template,
        camera_extrinsic=camera_extrinsic,
        history=history,
        requires_action_stats=requires_stats,
        checkpoint_stats_embodiment=stats_embodiment,
        wire_config=wire_config,
    )
