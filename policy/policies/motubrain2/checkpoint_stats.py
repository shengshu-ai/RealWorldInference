"""Read per-embodiment action statistics embedded in a training checkpoint YAML."""

import base64
import math
from pathlib import Path

import numpy as np
import yaml


def _array(record: dict, field: str) -> np.ndarray:
    """Decode NumPy's archived (version, shape, dtype, Fortran order, bytes) state."""
    version, dimensions, descriptor, fortran, encoded = record[field]["state"]
    shape = tuple(int(dimension) for dimension in dimensions)
    if version != "1" or len(shape) not in (1, 2) or min(shape) < 1:
        raise ValueError(f"invalid {field} array version or shape {shape}")
    kind = descriptor["args"][0]
    byteorder = descriptor["state"][1]
    allowed = {"b1"} if field == "mask" else {"f2", "f4", "f8"}
    if kind not in allowed or byteorder not in ("<", ">", "=", "|"):
        raise ValueError(f"unsupported {field} dtype {byteorder}{kind}")
    if fortran not in ("true", "false"):
        raise ValueError(f"invalid {field} array order")
    dtype = np.dtype(kind).newbyteorder(byteorder)
    raw = base64.b64decode("".join(encoded.split()), validate=True)
    if len(raw) != math.prod(shape) * dtype.itemsize:
        raise ValueError(f"{field} byte count does not match shape {shape} and dtype {dtype}")
    return np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if fortran == "true" else "C")


def read_training_stats(path: Path, embodiment: str) -> dict:
    """Read the selected training normalizer without importing serialized Python classes."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            # BaseLoader reduces even Python object tags to plain mappings, lists and strings.
            config = yaml.load(stream, Loader=yaml.BaseLoader)
        sources = config["data"]["dataloader"]["sources"]
        result = None
        for source, settings in sources.items():
            profile = settings["dataset"]["config"].get("adapter", {}).get("action_profile", {})
            normalizers = profile.get("_normalizer", {}).get("normalizers", {})
            if embodiment not in normalizers:
                continue
            normalizer = normalizers[embodiment]
            center, scale, mask = (_array(normalizer, field) for field in ("center", "scale", "mask"))
            if center.shape != scale.shape or center.shape != mask.shape:
                raise ValueError(f"{source}: center, scale and mask shapes differ")
            if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale < 0).any():
                raise ValueError(f"{source}: invalid action center or scale")
            values = {"center": center.tolist(), "scale": scale.tolist(), "mask": mask.tolist()}
            epsilon = profile.get("normalization", {}).get("eps")
            if epsilon is not None:
                values["epsilon"] = float(epsilon)
                if not math.isfinite(values["epsilon"]) or values["epsilon"] <= 0:
                    raise ValueError(f"{source}: expected positive finite normalization epsilon")
            if result is not None and values != result:
                raise ValueError(f"training sources disagree on {embodiment} action statistics")
            result = values
        if result is None:
            raise ValueError(f"no embedded training normalizer for {embodiment}")
        return result
    except (OSError, yaml.YAMLError, AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"cannot read {embodiment} training statistics from {path}: {exc}") from exc
