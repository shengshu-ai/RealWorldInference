"""Preflight the files consumed by a Motubrain external backend before serving."""

import argparse
import json
from pathlib import Path

from policy.policies.motubrain2.io_contract import _digest, _relative, load_contract
from policy.policies.motubrain2.profile import adapter_config


def check_service(backend, model, settings, contract_path=None, embodiment=None):
    if settings.get("embodiment") is not None or settings.get("action_stats") is not None:
        raise ValueError("select the release profile in the backend config and use its bound statistics")
    mxfp8 = settings.get("mxfp8", False)
    if type(mxfp8) is not bool:
        raise ValueError("mxfp8 must be a JSON boolean")
    default = model / "policy"
    if backend == "sglang" and not default.is_dir():
        default = model
    bundle = Path(settings.get("bundle") or default)
    profile = Path(settings.get("profile") or model / "profile.json")
    verified = load_contract(bundle, embodiment, profile, contract_path=contract_path, mxfp8=mxfp8)
    if verified.wire_state_dim != verified.wire_action_dim:
        raise ValueError(f"{backend} expects state and action to share a controller width")
    if backend == "vllm":
        # The robot WebSocket endpoint uses these four handshake fields.
        meta = settings.get("motubrain2_metadata")
        if not isinstance(meta, dict):
            raise ValueError("vLLM robot serving requires motubrain2_metadata")
        fields = json.loads(profile.read_text())["action"]["fields"]
        action_space = "joint_position"
        if any(field["kind"].startswith("eef_") for field in fields):
            has_joints = any(f["kind"] == "relative" or (f["kind"] == "linear" and "gripper" not in f["name"])
                             for f in fields)
            action_space = "cartesian_pose_xyzw_joint_position_gripper" if has_joints else "cartesian_pose_xyzw_gripper"
        expected = {"action_dim": verified.wire_action_dim, "action_horizon": verified.action_steps,
                    "camera_sources": list(adapter_config(profile).cameras), "action_space": action_space}
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(f"backend metadata {key} differs from the release profile")
    return verified


def check_lerobot(model, contract_path, embodiment=None, mxfp8=False):
    from lerobot.policies.motubrain2.reference.actions import RobotActionProfile

    cfg = json.loads((model / "config.json").read_text())
    if not cfg.get("controller_profile"):
        raise ValueError("this preflight requires a LeRobot controller-profile export")
    verified = load_contract(model / "mxfp8" if mxfp8 else model, embodiment,
                             contract_path=contract_path, mxfp8=mxfp8)
    root = model / "assets" / "controller"
    action = json.loads((root / _relative(cfg["controller_profile"])).read_text())
    profile = json.loads(verified.profile.read_text())
    if action != profile["action"]:
        raise ValueError("exported controller profile differs from the release action codec")
    if cfg["architecture"]["action_dim"] != verified.model_dim:
        raise ValueError("LeRobot architecture action_dim differs from the checkpoint")
    codec = RobotActionProfile(action, verified.model_dim, base_dir=root)
    verified.check_codec(codec, cfg["chunk_size"])
    for ref in set(codec.stats_files):
        if verified.stats is None or _digest(root / _relative(ref)) != _digest(verified.stats):
            raise ValueError("LeRobot controller statistics differ from the release")
    expected_keys = {v["name"]: "observation.images." + v.get("source", v["name"]) for v in profile["views"]}
    if list(cfg["camera_keys"].items()) != list(expected_keys.items()):
        raise ValueError("LeRobot camera names or order differ from the release")
    views = profile["views"]
    if not cfg.get("reference_inference") or cfg.get("inference_camera_areas") != {v["name"]: v["area"] for v in views}:
        raise ValueError("LeRobot image preprocessing or per-camera pixel budgets differ from the release")
    names = cfg["architecture"]["view_embed_names"]
    if any(names.index(v["name"]) != v["view_id"] for v in views):
        raise ValueError("LeRobot camera embedding indices differ from the release")
    mapping = cfg["geometry_layer_map"]
    layers = [mapping[key] for key in sorted(mapping, key=int)]
    if layers != profile.get("geometry_layers", []) or (layers and cfg["geometry_image_size"] != profile["geometry_size"]):
        raise ValueError("LeRobot geometry layers or input size differ from the release")
    history = profile.get("sparse_history")
    frames = {"causal_5_to_2": 4, "causal_9_to_3": 8}[history["encoding"]] if history else 0
    if cfg["memory_frames"] != frames or (history and
        (cfg.get("memory_frame_stride") or cfg["memory_stride"] * cfg["video_action_freq"]) != history["frame_stride"]):
        raise ValueError("LeRobot observation history differs from the release")
    if (cfg["input_features"]["observation.state"]["shape"] != [verified.wire_state_dim]
            or cfg["output_features"]["action"]["shape"] != [verified.wire_action_dim]):
        raise ValueError("LeRobot state or action shape differs from the release")
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("sglang", "vllm", "lerobot"))
    parser.add_argument("--model", type=Path, required=True, help="Serving root or LeRobot export")
    parser.add_argument("--config", type=Path, help="The same config file passed to the server")
    parser.add_argument("--contract", type=Path, help="sampling.json with embedded io_contract from the pinned release")
    parser.add_argument("--embodiment")
    parser.add_argument("--mxfp8", action="store_true", help="Match the LeRobot load option or SGLang CLI override")
    parser.add_argument("--instruction", help="Write the final prompt for a direct backend request to stdout")
    args = parser.parse_args()
    try:
        if args.backend == "lerobot":
            if args.config or not args.contract:
                parser.error("LeRobot requires --contract and reads the export's own config")
            verified = check_lerobot(args.model, args.contract, args.embodiment, args.mxfp8)
        else:
            if not args.config or (args.backend == "vllm" and args.mxfp8):
                parser.error("pass --config containing the server's weight precision")
            if args.backend == "sglang":
                settings = json.loads(args.config.read_text())
                if args.mxfp8:
                    settings["mxfp8"] = True
            else:
                from vllm_omni.config.stage_config import load_deploy_config

                stages = load_deploy_config(args.config).stages
                if len(stages) != 1:
                    raise ValueError("expected one Motubrain diffusion stage")
                settings = stages[0].engine_extras["model_config"]
            verified = check_service(args.backend, args.model, settings, args.contract, args.embodiment)
        if args.instruction is None:
            print(f"Verified {verified.embodiment} against {verified.contract_path}")
        else:
            print(adapter_config(verified.profile).prompt(args.instruction), end="")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
