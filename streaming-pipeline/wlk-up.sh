#!/usr/bin/env bash
set -euo pipefail

# Ignore inherited Docker Desktop/Windows context config.
unset DOCKER_CONTEXT
unset DOCKER_CONFIG
unset DOCKER_TLS_VERIFY
unset DOCKER_CERT_PATH
unset DOCKER_API_VERSION
# Use the local WSL engine socket directly.
export DOCKER_HOST="unix:///var/run/docker.sock"
# Use an isolated CLI config so stale Windows Desktop contexts are ignored.
export DOCKER_CONFIG="${DOCKER_CONFIG_WSL:-/tmp/docker-config-wsl}"
mkdir -p "${DOCKER_CONFIG}"
if [ ! -f "${DOCKER_CONFIG}/config.json" ]; then
    printf '{}' > "${DOCKER_CONFIG}/config.json"
fi

DOCKER_BIN="docker"
if [ -x "/mnt/wsl/docker-desktop/cli-tools/usr/bin/docker" ]; then
    DOCKER_BIN="/mnt/wsl/docker-desktop/cli-tools/usr/bin/docker"
fi

docker_cmd() {
    "${DOCKER_BIN}" "$@"
}

print_cmd() {
    local first=1
    for arg in "$@"; do
        if [ "${first}" -eq 1 ]; then
            printf '%q' "${arg}"
            first=0
        else
            printf ' %q' "${arg}"
        fi
    done
    printf '\n'
}

docker_cmd context use default >/dev/null 2>&1 || true

ACTION="${1:-start}"
if [ "${ACTION}" = "run" ]; then
    shift || true

    # Keep old behavior when no args are passed.
    if [ "$#" -eq 0 ]; then
        set -- --pcm-input --host 0.0.0.0 --port 8675 --model large-v3 --lan en
    fi

    CONTAINER_NAME="wlk-server"
    WLK_ARGS=()
    while [ "$#" -gt 0 ]; do
        if [ "$1" = "--container-name" ] && [ "$#" -ge 2 ]; then
            CONTAINER_NAME="$2"
            shift 2
            continue
        fi
        WLK_ARGS+=("$1")
        shift
    done

    PORT="8675"
    IDX=0
    while [ "${IDX}" -lt "${#WLK_ARGS[@]}" ]; do
        if [ "${WLK_ARGS[$IDX]}" = "--port" ] && [ $((IDX + 1)) -lt "${#WLK_ARGS[@]}" ]; then
            PORT="${WLK_ARGS[$((IDX + 1))]}"
            break
        fi
        IDX=$((IDX + 1))
    done

    # "run" means "ensure this named container is available".
    # If the container already exists, prefer "docker start" so Docker reuses the
    # existing container definition instead of failing on a duplicate name or
    # creating a second lifecycle path to reason about.
    if docker_cmd container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
        RUNNING="$(docker_cmd inspect -f '{{.State.Running}}' "${CONTAINER_NAME}")"
        if [ "${RUNNING}" = "true" ]; then
            echo "Container ${CONTAINER_NAME} already running."
        else
            echo "Container ${CONTAINER_NAME} already exists; starting it instead of creating a new one..."
            print_cmd "${DOCKER_BIN}" start -a "${CONTAINER_NAME}"
            docker_cmd start -a "${CONTAINER_NAME}"
        fi
    else
        echo "Creating and starting ${CONTAINER_NAME} on port ${PORT}..."
        print_cmd "${DOCKER_BIN}" run --name "${CONTAINER_NAME}" -p "${PORT}:${PORT}" wlk "${WLK_ARGS[@]}"
        docker_cmd run --name "${CONTAINER_NAME}" -p "${PORT}:${PORT}" wlk "${WLK_ARGS[@]}"
    fi
elif [ "${ACTION}" = "start" ]; then
    CONTAINER_NAME="${2:-wlk-server}"
    echo "Starting existing ${CONTAINER_NAME}..."
    print_cmd "${DOCKER_BIN}" start -a "${CONTAINER_NAME}"
    docker_cmd start -a "${CONTAINER_NAME}"
elif [ "${ACTION}" = "stop" ]; then
    CONTAINER_NAME="${2:-wlk-server}"
    echo "Stopping ${CONTAINER_NAME}..."
    print_cmd "${DOCKER_BIN}" stop "${CONTAINER_NAME}"
    docker_cmd stop "${CONTAINER_NAME}" >/dev/null 2>&1 || true
else
    echo "Usage: $0 [run [--container-name NAME] [wlk-args...]] | [start [NAME]] | [stop [NAME]]" >&2
    exit 1
fi
