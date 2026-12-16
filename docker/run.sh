#!/usr/bin/env bash
# Run the demo in Docker. Takes the same options as run_demo.sh:
#
#   ./docker/run.sh --robots 6 --algo cbs              # Isaac Sim window + fleet monitor
#   ./docker/run.sh --robots 8 --algo tpts --mock      # mock sim, no GPU needed
#   ./docker/run.sh shell                              # a shell in the container
#   ./docker/run.sh exec python3 experiments/benchmark.py plot
#
# Image: amr-simulator:isaac if it exists, else amr-simulator:mock (set AMR_IMAGE to choose). Build them with
# ./install.sh. out/, logs/ and results/ are shared with the host; Isaac Sim's caches persist in docker volumes
# (amr-isaac-*), so only the first start compiles shaders.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
die() { echo "[docker/run] $*" >&2; exit 2; }

IMAGE="${AMR_IMAGE:-}"
if [[ -z "$IMAGE" ]]; then
    for candidate in amr-simulator:isaac amr-simulator:mock; do
        if docker image inspect "$candidate" >/dev/null 2>&1; then IMAGE=$candidate; break; fi
    done
    [[ -n "$IMAGE" ]] || die "no amr-simulator image found: run ./install.sh first"
fi
FLAVOR="$(docker image inspect -f '{{index .Config.Labels "amr_simulator.flavor"}}' "$IMAGE")"

case "${1:-}" in
    shell) shift; CMD=(bash "$@") ;;
    exec) shift; [[ $# -gt 0 ]] || die "exec needs a command"; CMD=("$@") ;;
    *) CMD=(./run_demo.sh --no-build "$@") ;;
esac

# windows: wanted unless the demo runs with --no-gui and (--mock or --headless)
want_x=true
if [[ "${1:-}" != shell && "${1:-}" != exec ]]; then
    gui=true; sim_window=true
    for a in "$@"; do
        case "$a" in --no-gui) gui=false ;; --headless|--mock) sim_window=false ;; esac
    done
    [[ "$gui" == false && "$sim_window" == false ]] && want_x=false
fi
if [[ "$FLAVOR" == mock && "${1:-}" != shell && "${1:-}" != exec && " $* " != *" --mock "* ]]; then
    die "image $IMAGE has no Isaac Sim: add --mock, or build the full image with ./install.sh"
fi

# containers share the host network, so two demos on the same ROS domain would talk to each other
if [[ "${1:-}" != shell && "${1:-}" != exec ]]; then
    running="$(docker ps --filter label=amr_simulator.flavor --filter name=amr-simulator-demo --format '{{.Names}}')"
    [[ -z "$running" ]] || die "a demo container is already running ($running); stop it first"
    NAME="amr-simulator-demo-$$"
else
    NAME="amr-simulator-$$"
fi
ARGS=(--rm --init --network host --ipc host --name "$NAME")
[[ -t 0 && -t 1 ]] && ARGS+=(-it)

# outputs on the host: the container user writes through the host user's group (setgid dirs, umask 002)
for d in out logs results; do
    mkdir -p "$ROOT/$d"
    chmod g+rwxs "$ROOT/$d"
    find "$ROOT/$d" -mindepth 1 -maxdepth 2 -type d -user "$(id -u)" -exec chmod g+rwxs {} + 2>/dev/null || true
    ARGS+=(-v "$ROOT/$d:/opt/amr_simulator/$d")
done
ARGS+=(--group-add "$(id -g)")
[[ -n "${ROS_DOMAIN_ID:-}" ]] && ARGS+=(-e "ROS_DOMAIN_ID=$ROS_DOMAIN_ID")

if [[ "$FLAVOR" == isaac ]]; then
    eula_mark="${XDG_CONFIG_HOME:-$HOME/.config}/amr_simulator/isaac_sim_eula_accepted"
    if [[ "${ACCEPT_EULA:-}" != Y && ! -f "$eula_mark" ]]; then
        die "the Isaac Sim licence is not accepted yet: run ./install.sh, or set ACCEPT_EULA=Y"
    fi
    ARGS+=(--gpus all -e ACCEPT_EULA=Y)
    ARGS+=(-v amr-isaac-kit-cache:/isaac-sim/kit/cache -v amr-isaac-cache:/isaac-sim/.cache
           -v amr-isaac-compute-cache:/isaac-sim/.nv/ComputeCache -v amr-isaac-ov-data:/isaac-sim/.local/share/ov/data
           -v amr-isaac-logs:/isaac-sim/.nvidia-omniverse/logs)
fi

XHOST_OPENED=false
if [[ "$want_x" == true ]]; then
    if [[ -n "${DISPLAY:-}" && -d /tmp/.X11-unix ]]; then
        ARGS+=(-e "DISPLAY=$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
        # the container user is not a host user, so it cannot read the X cookie: allow local connections while we run
        if command -v xhost >/dev/null && ! xhost | grep -q "^LOCAL:"; then
            xhost +local: >/dev/null && XHOST_OPENED=true
        fi
    else
        echo "[docker/run] warning: no X display: windows cannot open (use --headless --no-gui)" >&2
    fi
fi
cleanup() { [[ "$XHOST_OPENED" == true ]] && xhost -local: >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker run "${ARGS[@]}" "$IMAGE" "${CMD[@]}"
