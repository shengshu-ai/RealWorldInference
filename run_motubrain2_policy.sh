#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Usage:
  NEW_CHECKPOINT_PATH=/path/to/checkpoint.safetensors ./run_motubrain2_policy.sh

Required assets:
  NEW_CHECKPOINT_PATH                   Archived checkpoint or native bundle directory
  MOTUBRAIN2_WAN_VAE                    Wan VAE model path
  MOTUBRAIN2_TEXT_ENCODER               T5Gemma encoder and tokenizer path
  MOTUBRAIN2_DA3                        DA3 model path

Optional settings:
  MOTUBRAIN2_EMBODIMENT                 Contract embodiment key (default astribot_s1)
  MOTUBRAIN2_MXFP8                      Set to 1 to serve model-mxfp8.safetensors
  MOTUBRAIN2_IO_CONTRACT                Release sampling.json containing io_contract (default: discover it next to weights)
  MOTUBRAIN2_ACTION_STATS_PATH          Optional file with the contract statistics digest
  RWI_ASTRIBOT_HEAD_CAMERA_CALIB_PATH   Override the bundled head-camera calibration
  MOTUBRAIN2_WAN_CONFIG      Required for original Wan .pth weights
  MOTUBRAIN2_WAN_SUBFOLDER   VAE subfolder inside a Diffusers snapshot
  MOTUBRAIN2_DA3_CONFIG      Config JSON for a standalone DA3 .safetensors file
  MOTUBRAIN2_REPO            Motubrain-2.0 checkout (default sibling)
  POLICY_PYTHON              Python with the public dependencies (default python3)
  POLICY_GPU                 Visible GPU (default 1)
  MOTUBRAIN2_POLICY_PORT     Loopback port (default 8765)
  MOTUBRAIN2_POLICY_ID       Log identifier
HELP
    exit 0
fi
if (( $# != 0 )); then
    printf '%s\n' 'Use the environment overrides listed by --help.' >&2
    exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
checkpoint="${NEW_CHECKPOINT_PATH:?Set NEW_CHECKPOINT_PATH to the checkpoint or bundle}"
motubrain_repo="${MOTUBRAIN2_REPO:-$root/../Motubrain-2.0}"
if [[ ! -r "$checkpoint" || ! -f "$motubrain_repo/motubrain2/inference/rtc.py" ]]; then
    printf '%s\n' 'Check the checkpoint and Motubrain-2.0 checkout paths.' >&2
    exit 2
fi

set -- "${POLICY_PYTHON:-python3}" -m policy.policy_server \
    --model "$checkpoint" \
    --embodiment "${MOTUBRAIN2_EMBODIMENT:-astribot_s1}" \
    --wan "${MOTUBRAIN2_WAN_VAE:?Set MOTUBRAIN2_WAN_VAE}" \
    --text-encoder "${MOTUBRAIN2_TEXT_ENCODER:?Set MOTUBRAIN2_TEXT_ENCODER}" \
    --da3 "${MOTUBRAIN2_DA3:?Set MOTUBRAIN2_DA3}" \
    --port "${MOTUBRAIN2_POLICY_PORT:-8765}" \
    --policy-id "${MOTUBRAIN2_POLICY_ID:-motubrain2-astribot-direct}" \
    --device cuda:0
case "${MOTUBRAIN2_MXFP8:-0}" in
    0) ;;
    1) set -- "$@" --mxfp8 ;;
    *) echo "MOTUBRAIN2_MXFP8 must be 0 or 1" >&2; exit 2 ;;
esac
if [[ -n "${MOTUBRAIN2_IO_CONTRACT:-}" ]]; then
    set -- "$@" --io-contract "$MOTUBRAIN2_IO_CONTRACT"
fi
if [[ -n "${MOTUBRAIN2_ACTION_STATS_PATH:-}" ]]; then
    set -- "$@" --action-stats "$MOTUBRAIN2_ACTION_STATS_PATH"
fi
if [[ -n "${RWI_ASTRIBOT_HEAD_CAMERA_CALIB_PATH:-}" ]]; then
    set -- "$@" --calibration "$RWI_ASTRIBOT_HEAD_CAMERA_CALIB_PATH"
fi
if [[ -n "${MOTUBRAIN2_WAN_CONFIG:-}" ]]; then
    set -- "$@" --wan-config "$MOTUBRAIN2_WAN_CONFIG"
fi
if [[ -n "${MOTUBRAIN2_WAN_SUBFOLDER:-}" ]]; then
    set -- "$@" --wan-subfolder "$MOTUBRAIN2_WAN_SUBFOLDER"
fi
if [[ -n "${MOTUBRAIN2_DA3_CONFIG:-}" ]]; then
    set -- "$@" --da3-config "$MOTUBRAIN2_DA3_CONFIG"
fi

motubrain_repo="$(cd -- "$motubrain_repo" && pwd)"
export CUDA_VISIBLE_DEVICES="${POLICY_GPU:-1}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$root:$motubrain_repo"
exec "$@"
