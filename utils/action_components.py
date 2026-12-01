"""Composable action representation (numpy/scipy version for hardware boundary)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
from scipy.spatial.transform import Rotation as R

ROT_DIM = {"rot6d": 6, "rvec": 3, "rpy": 3, "xyzw": 4, "wxyz": 4}


@dataclass(frozen=True)
class EEF:
    repr: str = "absolute"
    rot: str = "rot6d"
    output_rot: str | None = None

    @property
    def input_dim(self) -> int:
        return 3 + ROT_DIM[self.rot]

    @property
    def output_dim(self) -> int:
        return 3 + ROT_DIM[self.output_rot or self.rot]


@dataclass(frozen=True)
class Qpos:
    repr: str = "absolute"
    dim: int = 7

    @property
    def input_dim(self) -> int:
        return self.dim

    @property
    def output_dim(self) -> int:
        return self.dim


Component = Union[EEF, Qpos]


def EEFGripper(repr="absolute", rot="rot6d", **kw) -> tuple[EEF, Qpos]:
    return (EEF(repr=repr, rot=rot, **kw), Qpos(repr="absolute", dim=1))


def derive_layout(
    layout: tuple,
) -> tuple[int, list[tuple[int, int]], list[int], list[tuple[int, int]]]:
    """Scan an action-space layout tuple and derive structural metadata.

    The layout is a tuple of ``EEF`` / ``Qpos`` components, where ``EEFGripper``
    contributes a nested ``(EEF, Qpos(dim=1))`` tuple that is flattened in place.
    Components are concatenated in declaration order; this function walks the
    flattened sequence, tracks the running offset in ``input_dim`` units, and
    extracts:

    * Total input dimension.
    * Quaternion segments — ``(start, 4)`` ranges for each ``EEF`` whose rot
      format is ``xyzw`` / ``wxyz`` (these channels must skip low-pass filters
      and need re-normalization downstream).
    * Gripper indices — positions of every 1-D ``Qpos`` slot, which is the
      convention ``EEFGripper`` uses for grippers and the heuristic Profile
      classes rely on when ``qpos_gripper_indices`` is left ``None``.
    * XYZ segments — ``(start, 3)`` ranges for the translational part of each
      ``EEF`` (always the first 3 channels of an EEF block).

    Args:
        layout: Tuple of ``EEF`` / ``Qpos`` components (or tuples thereof).

    Returns:
        ``(dim, quat_segments, gripper_indices, xyz_segments)``.

    Raises:
        TypeError: If an element is neither ``EEF`` nor ``Qpos`` after
            flattening.
    """
    flat: list = []
    for c in layout:
        if isinstance(c, tuple):
            flat.extend(c)
        else:
            flat.append(c)

    dim = 0
    quat_segments: list[tuple[int, int]] = []
    gripper_indices: list[int] = []
    xyz_segments: list[tuple[int, int]] = []

    for c in flat:
        if isinstance(c, EEF):
            xyz_segments.append((dim, 3))
            if c.rot in ("xyzw", "wxyz"):
                quat_segments.append((dim + 3, 4))
            dim += c.input_dim
        elif isinstance(c, Qpos):
            if c.dim == 1:
                gripper_indices.append(dim)
            dim += c.input_dim
        else:
            raise TypeError(
                f"unknown layout component: {type(c).__name__}; "
                "expected EEF or Qpos"
            )

    return dim, quat_segments, gripper_indices, xyz_segments


def _rot_to_mat(x, fmt):
    x = np.asarray(x, dtype=np.float64)
    if fmt == "rot6d":
        a1, a2 = x[..., :3], x[..., 3:6]
        b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
        dot = np.sum(b1 * a2, axis=-1, keepdims=True)
        b2 = a2 - dot * b1
        b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-8)
        b3 = np.cross(b1, b2)
        return np.stack([b1, b2, b3], axis=-1)
    if fmt == "rvec":
        return R.from_rotvec(x.reshape(-1, 3)).as_matrix().reshape(*x.shape[:-1], 3, 3)
    if fmt == "rpy":
        return R.from_euler("xyz", x.reshape(-1, 3)).as_matrix().reshape(*x.shape[:-1], 3, 3)
    if fmt == "xyzw":
        return R.from_quat(x.reshape(-1, 4)).as_matrix().reshape(*x.shape[:-1], 3, 3)
    if fmt == "wxyz":
        q = x[..., [1, 2, 3, 0]]
        return R.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*x.shape[:-1], 3, 3)
    raise ValueError(f"unknown rot fmt: {fmt}")


def _mat_to_rot(M, fmt):
    M = np.asarray(M, dtype=np.float64)
    if fmt == "rot6d":
        return np.concatenate([M[..., :, 0], M[..., :, 1]], axis=-1)
    flat = M.reshape(-1, 3, 3)
    r = R.from_matrix(flat)
    if fmt == "rvec":
        return r.as_rotvec().reshape(*M.shape[:-2], 3)
    if fmt == "rpy":
        return r.as_euler("xyz").reshape(*M.shape[:-2], 3)
    if fmt == "xyzw":
        return r.as_quat().reshape(*M.shape[:-2], 4)
    if fmt == "wxyz":
        q = r.as_quat()[:, [3, 0, 1, 2]]
        return q.reshape(*M.shape[:-2], 4)
    raise ValueError(f"unknown rot fmt: {fmt}")


def _transform_eef(action, ref, c):
    t_xyz = action[..., :3]
    t_R = _rot_to_mat(action[..., 3:], c.rot)
    if c.repr == "relative":
        r_xyz = ref[..., :3]
        r_R = _rot_to_mat(ref[..., 3:], c.rot)
        t_xyz = t_xyz - r_xyz
        t_R = np.einsum("...ki,...kj->...ij", r_R, t_R)
    out_rot = c.output_rot or c.rot
    return np.concatenate([t_xyz, _mat_to_rot(t_R, out_rot)], axis=-1)


def _inverse_eef(action, ref, c):
    out_rot = c.output_rot or c.rot
    t_xyz = action[..., :3]
    t_R = _rot_to_mat(action[..., 3:], out_rot)
    if c.repr == "relative":
        r_xyz = ref[..., :3]
        r_R = _rot_to_mat(ref[..., 3:], c.rot)
        t_xyz = t_xyz + r_xyz
        t_R = np.einsum("...ik,...kj->...ij", r_R, t_R)
    return np.concatenate([t_xyz, _mat_to_rot(t_R, c.rot)], axis=-1)


class ActionProcessor:
    def __init__(self, *components):
        self.components = []
        for c in components:
            if isinstance(c, tuple):
                self.components.extend(c)
            else:
                self.components.append(c)
        self._all_absolute = all(c.repr == "absolute" for c in self.components)

    @property
    def input_dim(self):
        return sum(c.input_dim for c in self.components)

    @property
    def output_dim(self):
        return sum(c.output_dim for c in self.components)

    def _get_ref(self, action, ref):
        if ref is not None:
            return ref
        if not self._all_absolute:
            raise ValueError("ref is required when any component uses relative repr")
        return np.zeros((*action.shape[:-1], self.input_dim), dtype=action.dtype)

    def forward(self, action, ref=None):
        ref = self._get_ref(action, ref)
        results = []
        in_off = ref_off = 0
        for c in self.components:
            a_slice = action[..., in_off:in_off + c.input_dim]
            r_slice = ref[..., ref_off:ref_off + c.input_dim]
            if isinstance(c, EEF):
                results.append(_transform_eef(a_slice, r_slice, c))
            else:
                results.append(a_slice - r_slice if c.repr == "relative" else a_slice)
            in_off += c.input_dim
            ref_off += c.input_dim
        return np.concatenate(results, axis=-1)

    def backward(self, action, ref=None):
        ref = self._get_ref(action, ref)
        results = []
        out_off = ref_off = 0
        for c in self.components:
            a_slice = action[..., out_off:out_off + c.output_dim]
            r_slice = ref[..., ref_off:ref_off + c.input_dim]
            if isinstance(c, EEF):
                results.append(_inverse_eef(a_slice, r_slice, c))
            else:
                results.append(a_slice + r_slice if c.repr == "relative" else a_slice)
            out_off += c.output_dim
            ref_off += c.input_dim
        return np.concatenate(results, axis=-1)

    def inverse(self, action, ref=None):
        """Deprecated alias for backward()."""
        return self.backward(action, ref)
