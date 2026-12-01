#!/usr/bin/env bash
# Prepare the environment of an Isaac Sim 5.1 / RoboDojo client process.
#
# Source this file and call isaac51_apply_runtime, or execute it to only run the
# checks. Everything is driven by environment variables:
#
#   ROBODOJO_SIM_ENV         Isaac Sim 5.1 conda env prefix (required; must contain bin/python)
#   ISAAC51_STATE_ROOT       writable root for XDG/Kit/Omniverse caches and TMPDIR
#                            (default: ${TMPDIR:-/tmp}/robodojo-isaac51)
#   ISAAC51_STATE_NAME       per-process subdirectory (default: $HOSTNAME)
#   ISAAC51_REQUIRE_DRI      1 = fail when /dev/dri/renderD* is missing (default: 0)
#   ISAAC51_EXPECTED_DRIVER  if set, every visible GPU must report this NVIDIA driver
#   ISAAC_GRAPHICS_BUNDLE    optional directory with nvidia_icd_egl.json (and GL libs)
#                            for containers without a host Vulkan ICD
#   ISAAC_GL_LIBS            optional directory with libGL.so.1 / libX11.so.6
#                            (default: $ISAAC_GRAPHICS_BUNDLE)
#   ISAAC_EXTRA_LIB_PATH     optional ':'-separated dirs prepended to LD_LIBRARY_PATH
isaac51_apply_runtime() {
    local sim_env gfx gl_libs state_root state_name state isaac_root version lib_path candidate
    local -a kit_paths=()

    sim_env="${ROBODOJO_SIM_ENV:?Set ROBODOJO_SIM_ENV to the Isaac Sim 5.1 conda env prefix}"
    gfx="${ISAAC_GRAPHICS_BUNDLE:-}"
    gl_libs="${ISAAC_GL_LIBS:-${gfx}}"
    state_root="${ISAAC51_STATE_ROOT:-${TMPDIR:-/tmp}/robodojo-isaac51}"
    state_name="${ISAAC51_STATE_NAME:-${HOSTNAME:-local}}"
    state="${state_root}/${state_name}"
    isaac_root="${sim_env}/lib/python3.11/site-packages/isaacsim"

    if [[ "${ISAAC51_REQUIRE_DRI:-0}" == "1" ]] && ! compgen -G "/dev/dri/renderD*" >/dev/null; then
        echo "ERROR: /dev/dri/renderD* is missing; expose the GPU render nodes to this process." >&2
        return 42
    fi

    if [[ -n "${ISAAC51_EXPECTED_DRIVER:-}" ]]; then
        local drivers driver
        drivers="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)" || return 1
        while IFS= read -r driver; do
            [[ "${driver}" == "${ISAAC51_EXPECTED_DRIVER}" ]] || {
                echo "ERROR: expected NVIDIA driver ${ISAAC51_EXPECTED_DRIVER}, found ${driver}." >&2
                return 1
            }
        done <<< "${drivers}"
    fi

    [[ -x "${sim_env}/bin/python" ]] || {
        echo "ERROR: Isaac Sim 5.1 python is missing: ${sim_env}/bin/python" >&2
        return 1
    }
    [[ -r "${isaac_root}/VERSION" ]] || {
        echo "ERROR: Isaac Sim install is incomplete: ${isaac_root}/VERSION" >&2
        return 1
    }
    version="$(tr -d '\n' < "${isaac_root}/VERSION")"
    [[ "${version}" == 5.1* ]] || {
        echo "ERROR: expected Isaac Sim 5.1, found ${version} in ${sim_env}" >&2
        return 1
    }
    if [[ -n "${gfx}" ]]; then
        [[ -r "${gfx}/nvidia_icd_egl.json" ]] || {
            echo "ERROR: EGL ICD is missing: ${gfx}/nvidia_icd_egl.json" >&2
            return 1
        }
        export ISAAC_GRAPHICS_BUNDLE="${gfx}"
        export VK_ICD_FILENAMES="${gfx}/nvidia_icd_egl.json"
    fi
    if [[ -n "${gl_libs}" ]]; then
        [[ -r "${gl_libs}/libX11.so.6" && -r "${gl_libs}/libGL.so.1" ]] || {
            echo "ERROR: GL/X11 bundle is incomplete: ${gl_libs}" >&2
            return 1
        }
        export ISAAC_GL_LIBS="${gl_libs}"
    fi

    for candidate in "${isaac_root}"/extscache/omni.gpu_foundation-*/bin/deps; do
        [[ -d "${candidate}" ]] && kit_paths+=("${candidate}")
    done
    for candidate in "${isaac_root}"/extscache/omni.usd.libs-*/bin; do
        [[ -d "${candidate}" ]] && kit_paths+=("${candidate}")
    done

    mkdir -p \
        "${state}/xdg-cache" "${state}/xdg-config" "${state}/xdg-data" "${state}/xdg-state" \
        "${state}/kit-cache" "${state}/omni-user" "${state}/omni-data" \
        "${state}/omni-config" "${state}/omni-cache" "${state}/runtime" "${state}/tmp" \
        "${state}/portable-root"
    chmod 700 "${state}/runtime" 2>/dev/null || true

    export ROBODOJO_SIM_ENV="${sim_env}"
    export ISAAC51_STATE="${state}"
    export ISAAC51_PORTABLE_ROOT="${state}/portable-root"
    export XDG_CACHE_HOME="${state}/xdg-cache"
    export XDG_CONFIG_HOME="${state}/xdg-config"
    export XDG_DATA_HOME="${state}/xdg-data"
    export XDG_STATE_HOME="${state}/xdg-state"
    export XDG_RUNTIME_DIR="${state}/runtime"
    export KIT_CACHE_PATH="${state}/kit-cache"
    export OMNI_USER_PATH="${state}/omni-user"
    export OMNI_DATA_PATH="${state}/omni-data"
    export OMNI_CONFIG_PATH="${state}/omni-config"
    export OMNI_CACHE_PATH="${state}/omni-cache"
    export TMPDIR="${state}/tmp"
    export PYTHONNOUSERSITE=1
    export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
    export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
    export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-all}"
    export __GLX_VENDOR_LIBRARY_NAME="${__GLX_VENDOR_LIBRARY_NAME:-nvidia}"

    lib_path="${ISAAC_EXTRA_LIB_PATH:-}"
    for candidate in "${gfx}" "${gl_libs}" "${kit_paths[@]}"; do
        [[ -n "${candidate}" ]] && lib_path+="${lib_path:+:}${candidate}"
    done
    if [[ -n "${lib_path}" ]]; then
        export LD_LIBRARY_PATH="${lib_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi

    echo "[isaac51] version=${version}"
    echo "[isaac51] python=${sim_env}/bin/python"
    echo "[isaac51] graphics=${gfx:-system}"
    echo "[isaac51] state=${state}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    isaac51_apply_runtime
fi
