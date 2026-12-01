#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"

case "${1:-}" in
    astribot_s1/eef_rtc|piper/qpos_sync_pt3)
        if [[ $# -eq 1 ]]; then
            exec "${PYTHON:-python3}" -u -m slave.agent --config "$root/configs/robots/$1.py"
        fi
        ;;
esac
printf '%s\n' 'Usage: RWI_INSTRUCTION="..." ./run_slave.sh {astribot_s1/eef_rtc|piper/qpos_sync_pt3}' >&2
exit 2
