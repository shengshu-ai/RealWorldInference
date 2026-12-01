"""Verify a local Motubrain release against its training-time robot I/O contract."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .profile import adapter_config


@dataclass(frozen=True)
class VerifiedContract:
    contract_path: Path
    embodiment: str
    weight: Path
    bundle_dir: Path
    profile: Path
    stats: Path | None
    model_dim: int
    mask: list[bool]
    wire_state_dim: int
    wire_action_dim: int
    action_steps: int
    prompt_template: str

    def check_codec(self, codec, steps: int) -> None:
        if steps != self.action_steps or codec.wire_dim != self.wire_action_dim:
            raise ValueError("loaded policy action horizon or controller width differs from the I/O contract")
        actual = codec.valid_mask(steps).tolist()
        if len(actual) != steps or any(len(row) != self.model_dim for row in actual):
            raise ValueError("loaded model action mask shape differs from the I/O contract")
        for row in actual:
            if row != self.mask:
                extra = [i for i, bit in enumerate(row) if bit and not self.mask[i]]
                missing = [i for i, bit in enumerate(row) if not bit and self.mask[i]]
                raise ValueError(
                    f"{self.embodiment} model_action_mask mismatch: extra={extra}, missing={missing}"
                )


def find_contract(model: Path) -> Path | None:
    """Search the snapshot and its symlink targets without losing the HF snapshots directory."""
    selected = Path(model).absolute()
    seen = set()
    while selected not in seen:
        seen.add(selected)
        directory = selected if selected.is_dir() else selected.parent
        for root in (directory, *directory.parents):
            candidate = root / "sampling.json"
            if candidate.exists() or candidate.is_symlink():
                return candidate
        if not selected.is_symlink():
            break
        selected = Path(os.path.abspath(selected.parent / selected.readlink()))
    return None


def _relative(value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("expected a relative artifact path in the I/O contract")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"invalid release-relative artifact path {value!r}")
    return path


def _digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _verify(path: Path, sha: str) -> None:
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError(f"invalid SHA-256 for {path}")
    if _digest(path) != sha:
        raise ValueError(f"SHA-256 mismatch for {path}")


def _integer(obj, key):
    value = obj[key]
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer in the I/O contract")
    return value


def load_contract(
    model: Path,
    embodiment: str | None = None,
    profile: Path | None = None,
    *,
    contract_path: Path | None = None,
    mxfp8: bool = False,
    action_stats: Path | None = None,
) -> VerifiedContract:
    """Check the selected weight bytes and the profile actually presented to a backend."""
    from motubrain2.data.robot import RobotActionProfile

    model = Path(model).absolute()
    discovered = find_contract(model)
    contract_path = Path(contract_path).absolute() if contract_path is not None else discovered
    if contract_path is None:
        raise ValueError(f"missing sampling.json for {model}; download the complete pinned model snapshot")
    if discovered is not None and contract_path != discovered:
        if contract_path.read_bytes() != discovered.read_bytes():
            raise ValueError(f"explicit I/O contract conflicts with the model snapshot at {discovered}")
    root = contract_path.parent
    try:
        sampling = json.loads(contract_path.read_text())
        if not isinstance(sampling, dict) or not isinstance(sampling.get("io_contract"), dict):
            raise ValueError(f"expected an io_contract object in the sampling configuration at {contract_path}")
        data = sampling["io_contract"]
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("unsupported I/O contract schema_version")
        name = "model-mxfp8.safetensors" if mxfp8 else "model.safetensors"
        weight = model / name if model.is_dir() else model
        entries = data["embodiments"]
        if not isinstance(entries, dict) or not entries:
            raise ValueError("the I/O contract must declare at least one embodiment")
        if embodiment is None:
            if len(entries) == 1:
                embodiment = next(iter(entries))
            elif profile is not None:
                given = _digest(Path(profile))
                matches = [
                    k for k, entry in entries.items() if entry.get("profile", {}).get("sha256") == given
                ]
                if len(matches) == 1:
                    embodiment = matches[0]
        if embodiment not in entries:
            raise ValueError(f"select a contract embodiment from {sorted(entries)}; got {embodiment!r}")
        entry = entries[embodiment]
        if entry.get("runner", "rwi") != "rwi":
            raise ValueError(f"{embodiment} requires {entry['runner']!r}, not the RWI Motubrain robot runner")
        model_dim = _integer(data, "model_dim")
        mask = entry["model_action_mask"]
        if not isinstance(mask, list) or len(mask) != model_dim or not all(type(bit) is bool for bit in mask):
            raise ValueError(f"model_action_mask must be an array of {model_dim} booleans")
        profile_asset = entry["profile"]
        release_profile = root / _relative(profile_asset["path"])
        chosen_profile = Path(profile).absolute() if profile is not None else release_profile
        _verify(chosen_profile, profile_asset["sha256"])
        spec = json.loads(chosen_profile.read_text())
        config = adapter_config(spec)
        template = entry["prompt_template"]
        if not isinstance(template, str) or template.count("{instruction}") != 1 or any(
            char in template.replace("{instruction}", "") for char in "{}"
        ):
            raise ValueError("contract prompt_template must use one literal {instruction} slot")
        if template != config.prompt_template:
            raise ValueError("profile prompt_template differs from the checkpoint I/O contract")
        example = entry["prompt_example"]
        if config.prompt(example["instruction"]) != example["rendered"]:
            raise ValueError("prompt_example does not reproduce the contracted encoder text")
        action = spec["action"]
        norm = action.get("normalization")
        ref = norm if isinstance(norm, str) else (norm.get("file") if isinstance(norm, dict) else None)
        stats_asset = entry["action_stats"]
        stats = None
        if stats_asset is None:
            if config.requires_action_stats and not (
                isinstance(norm, dict) and {"center", "scale"} <= norm.keys()
            ):
                raise ValueError("RWI requires action normalization, but the contract has no statistics")
            if action_stats is not None or ref is not None:
                raise ValueError("the I/O contract does not authorize external action statistics")
        else:
            stats = root / _relative(stats_asset["path"])
            if not isinstance(ref, str) or Path(ref).is_absolute():
                raise ValueError("contract profile must reference its action statistics with a relative path")
            effective_stats = chosen_profile.parent / ref
            _verify(effective_stats, stats_asset["sha256"])
            if not stats.samefile(effective_stats):
                _verify(stats, stats_asset["sha256"])
            if isinstance(norm, str) and "file" in json.loads(effective_stats.read_text()):
                raise ValueError(
                    "contract statistics must bind the actual bounds, not an unchecked indirection"
                )
            if action_stats is not None and not Path(action_stats).samefile(effective_stats):
                _verify(Path(action_stats), stats_asset["sha256"])
        weight_hashes = data["weights"]
        if not isinstance(weight_hashes, dict) or not weight_hashes:
            raise ValueError("the I/O contract must declare its weight files")
        # Preserve snapshot-relative file identity even when a weight symlinks to an HF content-addressed blob.
        candidates = [(root / _relative(k), v) for k, v in weight_hashes.items() if Path(k).name == name]
        matched = [(path, sha) for path, sha in candidates if path.is_file() and path.samefile(weight)]
        if len(matched) == 1:
            released, sha = matched[0]
        elif not matched and len(candidates) == 1 and weight.name == name:
            released, sha = weight, candidates[0][1]  # Accept copied weights after checking their bytes.
        else:
            raise ValueError(f"no unique {name} in the I/O contract for selected weight {weight}")
        bundle_dir = model if model.is_dir() else released.parent
        contract = VerifiedContract(
            contract_path,
            embodiment,
            weight,
            bundle_dir,
            chosen_profile,
            stats,
            model_dim,
            mask,
            _integer(entry, "wire_state_dim"),
            _integer(entry, "wire_action_dim"),
            _integer(entry, "action_steps"),
            template,
        )
        if (config.state_dim, config.action_dim) != (
            contract.wire_state_dim,
            contract.wire_action_dim,
        ):
            raise ValueError("RWI profile state/action width differs from the I/O contract")
        codec = RobotActionProfile(action, model_dim, base_dir=chosen_profile.parent)
        contract.check_codec(codec, config.action_steps)
        _verify(weight, sha)
        return contract
    except (KeyError, TypeError, OSError, AttributeError) as exc:
        raise ValueError(f"invalid model I/O contract {contract_path}: {exc}") from exc
