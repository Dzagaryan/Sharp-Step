#!/usr/bin/env bash
set -euo pipefail

docker_local() {
    env -u DOCKER_HOST -u DOCKER_CONTEXT docker --host unix:///var/run/docker.sock "$@"
}

case "${1:-status}" in
    status)
        status=0
        nvidia-smi || status=1
        if docker_local ps -a --filter name=isaac-lab --format '{{.Names}}\t{{.Status}}'; then
            docker_local image ls --filter 'reference=isaac-lab-base*' \
                --format '{{.Repository}}:{{.Tag}}\t{{.ID}}' || status=1
        else
            status=1
        fi
        exit "$status"
        ;;
    gpu)
        if [[ $# -ne 2 || "$2" == -* ]]; then
            printf 'Usage: %s gpu LOCAL_IMAGE\n' "$0" >&2
            exit 2
        fi
        image_id=$(docker_local image inspect --format '{{.Id}}' "$2")
        docker_local run --rm --pull=never --network=none --gpus device=0 \
            --entrypoint nvidia-smi "$image_id" -L
        ;;
    *)
        printf 'Usage: %s [status | gpu LOCAL_IMAGE]\n' "$0" >&2
        exit 2
        ;;
esac
