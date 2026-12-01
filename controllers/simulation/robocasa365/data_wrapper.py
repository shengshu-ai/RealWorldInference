"""Conversions between robosuite RoboCasa365 data and RealWorldInference messages.

Cameras keep RoboCasa's own naming (one wrist camera, two third-person views):

    robot0_agentview_left_image   -> cam_agentview_left
    robot0_agentview_right_image  -> cam_agentview_right
    robot0_eye_in_hand_image      -> cam_eye_in_hand

Images are ``uint8 [H, W, 3]``; robosuite renders them bottom-up, so they are
flipped vertically by default (``flip_images``).

``state`` has two layouts (``proprio``):

- ``base_relative`` (default) mirrors robocasa's official GR00T mapping
  (``robocasa/wrappers/gym_wrapper.py``), 16 dims::

      [gripper_qpos(2), base_to_eef_pos(3), base_to_eef_quat(4),
       base_pos(3), base_quat(4)]

- ``absolute`` is the world-frame layout, 9 dims::

      [gripper_qpos(2), eef_pos(3), eef_quat(4)]

Actions: PandaOmron runs HYBRID_MOBILE_BASE with a 12-dim env action. Two
policy layouts are accepted (``action_layout``):

- ``ario_groot`` (default): the 12-dim ARIO GR00T layout
  ``[base_motion(4), control_mode(1), eef_pos(3), eef_rot(3), gripper_close(1)]``
  routed through the robot's ``create_action_vector`` so every part lands at
  the live controller's index, exactly like the official GR00T evaluation.
- ``env``: the raw env order
  ``[eef_pos(3), eef_rot(3), gripper(1), base_motion(4), control_mode(1)]``.
  A 7-dim manipulation-only action is padded with ``base_and_mode_action``,
  whose last element must stay < 0 to keep the arm (not the base) active.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

from utils.message import Action, Observation

# robosuite camera observable -> RealWorldInference image key. These names are
# the policy input contract and must match what the policy was trained with.
VIEW_MAP = {
    "robot0_agentview_left_image": "cam_agentview_left",
    "robot0_agentview_right_image": "cam_agentview_right",
    "robot0_eye_in_hand_image": "cam_eye_in_hand",
}

# robosuite camera names passed to create_env, in VIEW_MAP order.
CAMERA_NAMES = tuple(key[: -len("_image")] for key in VIEW_MAP)

# Proprio observable order per state layout.
PROPRIO_KEYS = {
    "base_relative": (
        "robot0_gripper_qpos",
        "robot0_base_to_eef_pos",
        "robot0_base_to_eef_quat",
        "robot0_base_pos",
        "robot0_base_quat",
    ),
    "absolute": (
        "robot0_gripper_qpos",
        "robot0_eef_pos",
        "robot0_eef_quat",
    ),
}

ACTION_LAYOUTS = ("ario_groot", "env")
ARIO_ACTION_DIM = 12

# ARIO GR00T action slices (PandaOmron modality). base_motion is itself
# [base_xyz(3), torso(1)].
ARIO_SLICES = {
    "base_motion": slice(0, 4),
    "control_mode": slice(4, 5),
    "eef_pos": slice(5, 8),
    "eef_rot": slice(8, 11),
    "gripper_close": slice(11, 12),
}


def _maybe_flip(img: np.ndarray, flip: bool) -> np.ndarray:
    if not flip:
        return img
    # np.flipud returns a view; copy so downstream encoders get contiguous data.
    return np.ascontiguousarray(np.flipud(img))


class ObservationWrapper:
    @staticmethod
    def wrap(raw_obs: dict, flip_images: bool = True,
             proprio: str = "base_relative") -> Observation:
        """Convert a robosuite observation dict into an Observation."""
        if proprio not in PROPRIO_KEYS:
            raise ValueError(
                f"proprio must be one of {sorted(PROPRIO_KEYS)}, got {proprio!r}"
            )

        images: Dict[str, np.ndarray] = {}
        for rc_key, out_key in VIEW_MAP.items():
            if rc_key in raw_obs:
                img = np.asarray(raw_obs[rc_key], dtype=np.uint8)
                images[out_key] = _maybe_flip(img, flip_images)

        keys = PROPRIO_KEYS[proprio]
        missing = [k for k in keys if k not in raw_obs]
        if missing:
            available = sorted(k for k in raw_obs if not k.endswith("_image"))
            raise KeyError(
                f"proprio={proprio!r} needs {missing}, absent from the observation; "
                f"available low-dim keys: {available}"
            )
        state = np.concatenate(
            [np.asarray(raw_obs[k], dtype=np.float32).reshape(-1) for k in keys]
        )
        return Observation(images=images, state=state)


class ActionWrapper:
    """Convert a policy Action into a raw robosuite action array."""

    @staticmethod
    def ario_to_env(a: np.ndarray,
                    create_action_vector: Callable[[dict], np.ndarray]) -> np.ndarray:
        """Map a 12-dim ARIO GR00T action onto the raw robosuite env layout.

        Builds the same named part dict as robocasa's ``gym_wrapper.unmap_action``
        and lets ``create_action_vector`` place each part at the live
        controller's offset, so no torso/base/gripper ordering is assumed.

        The binary dims (gripper_close, control_mode) use robosuite's signed
        convention (gripper: -1 open, +1 close; control_mode: < 0 arm, > 0
        base). They are thresholded at 0 to a clean {-1, +1}.
        """
        if a.shape[0] != ARIO_ACTION_DIM:
            raise ValueError(
                f"action_layout='ario_groot' expects a {ARIO_ACTION_DIM}-dim policy "
                f"action, got {a.shape[0]} dims"
            )
        base_motion = a[ARIO_SLICES["base_motion"]]
        gripper = 1.0 if a[ARIO_SLICES["gripper_close"]][0] >= 0.0 else -1.0
        base_mode = 1.0 if a[ARIO_SLICES["control_mode"]][0] >= 0.0 else -1.0
        action_dict = {
            # OSC_POSE arm controller: 6-dim delta [pos(3), rot(3)].
            "right": np.concatenate(
                [a[ARIO_SLICES["eef_pos"]], a[ARIO_SLICES["eef_rot"]]]
            ).astype(np.float32),
            "right_gripper": np.array([gripper], dtype=np.float32),
            "base": base_motion[0:3].astype(np.float32),
            "torso": base_motion[3:4].astype(np.float32),
            "base_mode": base_mode,
        }
        return np.asarray(create_action_vector(action_dict), dtype=np.float32).reshape(-1)

    @staticmethod
    def unwrap(action: Action, env_action_dim: int,
               base_and_mode_action: np.ndarray,
               action_layout: str = "ario_groot",
               vec_factory: Optional[Callable[[dict], np.ndarray]] = None) -> np.ndarray:
        """Convert a policy Action into the env's raw action array.

        ``vec_factory`` is ``env.robots[0].create_action_vector`` and is required
        for ``action_layout='ario_groot'``.
        """
        a = np.asarray(action.action, dtype=np.float32).reshape(-1)

        if action_layout == "ario_groot":
            if vec_factory is None:
                raise ValueError(
                    "action_layout='ario_groot' requires vec_factory="
                    "env.robots[0].create_action_vector"
                )
            mapped = ActionWrapper.ario_to_env(a, vec_factory)
            if mapped.shape[0] != env_action_dim:
                raise ValueError(
                    f"mapped ARIO action has {mapped.shape[0]} dims but the env "
                    f"expects {env_action_dim}"
                )
            return mapped

        if action_layout != "env":
            raise ValueError(
                f"action_layout must be one of {ACTION_LAYOUTS}, got {action_layout!r}"
            )

        if a.shape[0] == env_action_dim:
            return a
        pad = np.asarray(base_and_mode_action, dtype=np.float32).reshape(-1)
        if a.shape[0] + pad.shape[0] == env_action_dim:
            return np.concatenate([a, pad])
        raise ValueError(
            f"cannot map a {a.shape[0]}-dim policy action to the env's "
            f"{env_action_dim}-dim action space "
            f"(base_and_mode_action has {pad.shape[0]} dims)"
        )
