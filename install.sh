#!/usr/bin/env bash
# Check the system and set up the AMR swarm demo.
#
#   ./install.sh               Docker image with Isaac Sim (needs an NVIDIA RTX GPU): amr-simulator:isaac
#   ./install.sh --mock-only   small Docker image with the mock sim only (no GPU needed): amr-simulator:mock
#   ./install.sh --native      no Docker: check the host's ROS 2 Lyrical / Isaac Sim install and build the workspace
#   ./install.sh --check       only run the checks of the chosen mode, change nothing
#
# Nothing here uses sudo: when something is missing, the script prints the command that installs it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ISAAC_BASE="${ISAAC_BASE_IMAGE:-nvcr.io/nvidia/isaac-sim:6.3.0}"
MIN_DRIVER=570.169          # the Isaac Sim 6.3 container's MIN_DRIVER_VERSION (the pulled image is checked too)
TESTED_DRIVER=595.58.03     # the driver Isaac Sim 6.3 was tested on (its requirements page)
MIN_VRAM_GB=8; REC_VRAM_GB=16; MIN_RAM_GB=16; REC_RAM_GB=32; MIN_DISK_GB=70
MODE=isaac; CHECK_ONLY=false
for a in "$@"; do
    case "$a" in
        --mock-only) MODE=mock ;;
        --native) MODE=native ;;
        --check) CHECK_ONLY=true ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "unknown option $a (see --help)" >&2; exit 2 ;;
    esac
done

FAILED=0
ok()   { printf '  \033[32mok\033[0m    %s\n' "$*"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$*"; }
fail() { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; FAILED=1; }
hint() { printf '        %s\n' "$@"; }
version_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]; }

check_platform() {
    [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] && ok "Linux x86_64" || fail "needs Linux on x86_64 (found $(uname -s) $(uname -m))"
    local cores ram
    cores=$(nproc); ram=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
    if (( ram >= REC_RAM_GB )); then ok "${ram} GB RAM, ${cores} CPU threads"
    elif (( ram >= MIN_RAM_GB )); then warn "${ram} GB RAM: ${REC_RAM_GB} GB or more recommended for Isaac Sim with many robots"
    else fail "${ram} GB RAM: Isaac Sim needs at least ${MIN_RAM_GB} GB"; fi
}

check_gpu() {
    if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
        fail "no NVIDIA driver (nvidia-smi): install one, e.g. sudo ubuntu-drivers install"; return
    fi
    local name driver vram
    IFS=, read -r name driver vram < <(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits | head -n1)
    name=$(echo "$name" | xargs); driver=$(echo "$driver" | xargs); vram=$(( ($(echo "$vram" | xargs) + 512) / 1024 ))
    HOST_DRIVER="$driver"
    if ! version_ge "$driver" "$MIN_DRIVER"; then fail "NVIDIA driver $driver is older than $MIN_DRIVER, which Isaac Sim needs"
    elif version_ge "$driver" "$TESTED_DRIVER"; then ok "NVIDIA driver $driver"
    else warn "NVIDIA driver $driver: Isaac Sim 6.3 was tested with $TESTED_DRIVER or newer"; fi
    if [[ "$name" =~ RTX|L4|L40|A10|A40|A6000|Ada|Blackwell ]]; then ok "GPU $name (${vram} GB)"
    else warn "GPU $name: Isaac Sim needs an RTX-class GPU (ray tracing cores); it may not start"; fi
    if (( vram < MIN_VRAM_GB )); then fail "${vram} GB of GPU memory: Isaac Sim needs at least ${MIN_VRAM_GB} GB"
    elif (( vram < REC_VRAM_GB )); then warn "${vram} GB of GPU memory: ${REC_VRAM_GB} GB recommended"; fi
}

check_docker() {
    if ! command -v docker >/dev/null; then
        fail "Docker is not installed"; hint "see https://docs.docker.com/engine/install/ubuntu/"; return 1
    fi
    if ! docker info >/dev/null 2>&1; then
        fail "cannot talk to the Docker daemon (is it running, and are you in the docker group?)"
        hint "sudo usermod -aG docker \$USER   # then log out and back in"; return 1
    fi
    ok "Docker $(docker version -f '{{.Server.Version}}')"
    local root free
    root=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
    free=$(df -P -BG "$root" 2>/dev/null | awk 'NR==2 {gsub("G","",$4); print $4}')
    if [[ "$MODE" == isaac ]] && ! docker image inspect "$ISAAC_BASE" >/dev/null 2>&1 && [[ -n "$free" ]] && (( free < MIN_DISK_GB )); then
        fail "${free} GB free under $root: the Isaac Sim image and its caches need about ${MIN_DISK_GB} GB"
    elif [[ -n "$free" ]]; then ok "${free} GB free for Docker images"; fi
}

check_nvidia_docker() {
    if docker info -f '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia || command -v nvidia-ctk >/dev/null; then
        ok "NVIDIA Container Toolkit"
    else
        fail "NVIDIA Container Toolkit is missing (Docker cannot use the GPU)"
        hint "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html" \
             "then: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
    fi
}

check_display() {
    if [[ -n "${DISPLAY:-}" ]]; then
        command -v xhost >/dev/null && ok "X display $DISPLAY" \
            || warn "xhost not found: windows from the container may be refused (sudo apt install x11-xserver-utils)"
    else
        warn "no X display: run the demo with --headless --no-gui (outputs and logs still work)"
    fi
}

check_native() {
    local codename=""
    [[ -f /etc/os-release ]] && codename=$(. /etc/os-release && echo "${VERSION_CODENAME:-}")
    [[ "$codename" == resolute ]] && ok "Ubuntu 26.04" || fail "native install needs Ubuntu 26.04 (ROS 2 Lyrical); use Docker instead"
    if [[ -f /opt/ros/lyrical/setup.bash ]]; then ok "ROS 2 Lyrical"
    else fail "ROS 2 Lyrical not found in /opt/ros/lyrical"; hint "https://docs.ros.org/en/lyrical/Installation/Ubuntu-Install-Debs.html"; fi
    local pkgs=(ros-lyrical-ros-base ros-lyrical-rosidl-default-generators python3-colcon-common-extensions python3-numpy
                python3-yaml python3-pyqt5 python3-matplotlib python3-pytest) missing=()
    for p in "${pkgs[@]}"; do dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p"); done
    if (( ${#missing[@]} == 0 )); then ok "apt packages"
    else fail "missing apt packages: ${missing[*]}"; hint "sudo apt install ${missing[*]}"; fi
    local isaac="${ISAACSIM_PATH:-$HOME/isaacsim}"
    if [[ -x "$isaac/python.sh" ]]; then
        local v; v=$(cut -d+ -f1 "$isaac/VERSION" 2>/dev/null || echo "?")
        [[ "$v" == 6.3* ]] && ok "Isaac Sim $v at $isaac" || warn "Isaac Sim $v at $isaac: the demo is developed against 6.3"
        [[ -d "$isaac/exts/isaacsim.ros2.core/lyrical/rclpy" ]] \
            || fail "Isaac Sim at $isaac has no bundled ROS 2 Lyrical (needs 6.3 or newer)"
    else
        warn "Isaac Sim not found at $isaac (set ISAACSIM_PATH): only --mock runs will work"
        hint "Isaac Sim 6.3 for Linux: https://docs.isaacsim.omniverse.nvidia.com/ (Installation > Workstation)," \
             "unpack it to ~/isaacsim and run its post_install.sh"
    fi
}

accept_eula() {
    local mark="${XDG_CONFIG_HOME:-$HOME/.config}/amr_simulator/isaac_sim_eula_accepted"
    [[ -f "$mark" ]] && return 0
    echo
    echo "Isaac Sim 6.3 is licensed under the NVIDIA Omniverse License Agreement:"
    echo "  https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html"
    echo "and its NVIDIA-provided assets under the NVIDIA Isaac Sim Asset License (the container's license.sh shows both)."
    local answer="${ACCEPT_EULA:-}"
    if [[ -z "$answer" && -t 0 ]]; then read -r -p "Do you accept them? [y/N] " answer; fi
    if [[ "$answer" =~ ^[Yy] ]]; then
        mkdir -p "$(dirname "$mark")"; date -Iseconds >"$mark"; echo "  accepted (recorded in $mark)"
    else
        echo "  not accepted: docker/run.sh will refuse to start Isaac Sim (the mock image needs no licence)"; exit 1
    fi
}

echo "== checking the system for the '$MODE' set-up"
check_platform
case "$MODE" in
    isaac) check_gpu; check_docker && check_nvidia_docker; check_display ;;
    mock) check_docker || true; check_display ;;
    native) check_native; check_gpu; check_display ;;
esac
if (( FAILED )); then echo "== some checks failed: fix them and run ./install.sh again"; exit 1; fi
$CHECK_ONLY && { echo "== all required checks passed"; exit 0; }

case "$MODE" in
    isaac)
        accept_eula
        if ! docker image inspect "$ISAAC_BASE" >/dev/null 2>&1; then
            echo "== pulling $ISAAC_BASE (about 62 GB unpacked, once)"
            docker pull "$ISAAC_BASE" || { echo "pull failed: if NGC asks for a login, see https://org.ngc.nvidia.com/setup/api-key and 'docker login nvcr.io'"; exit 1; }
        fi
        echo "== GPU access from a container"
        min=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$ISAAC_BASE" \
              | sed -n 's/^MIN_DRIVER_VERSION=//p')
        if [[ -n "$min" && -n "${HOST_DRIVER:-}" ]] && ! version_ge "$HOST_DRIVER" "$min"; then
            echo "NVIDIA driver $HOST_DRIVER is older than $min, which $ISAAC_BASE needs"; exit 1
        fi
        docker run --rm --gpus all --entrypoint nvidia-smi "$ISAAC_BASE" -L || { echo "the container cannot see the GPU (NVIDIA Container Toolkit set-up)"; exit 1; }
        echo "== building amr-simulator:isaac"
        docker build -f docker/Dockerfile --build-arg BASE_IMAGE="$ISAAC_BASE" -t amr-simulator:isaac . ;;
    mock)
        echo "== building amr-simulator:mock"
        docker build -f docker/Dockerfile --build-arg BASE_IMAGE=ros:lyrical-ros-base --build-arg APP_USER=ubuntu \
            --build-arg FLAVOR=mock -t amr-simulator:mock . ;;
    native)
        echo "== building the workspace"
        set +u; source /opt/ros/lyrical/setup.bash; set -u
        mkdir -p logs
        colcon build --symlink-install >logs/build.log 2>&1 || { tail -n 30 logs/build.log; echo "build failed (logs/build.log)"; exit 1; }
        touch install/.run_demo_built
        if [[ -x "${ISAACSIM_PATH:-$HOME/isaacsim}/python.sh" ]]; then sim/isaac_python.sh --build-only; fi
        python3 -m pytest -p no:cacheprovider ;;
esac

echo
echo "== done. Try:"
case "$MODE" in
    isaac) echo "  ./docker/run.sh --robots 6 --algo cbs" ;;
    mock) echo "  ./docker/run.sh --robots 6 --algo cbs --mock" ;;
    native) echo "  ./run_demo.sh --robots 6 --algo cbs" ;;
esac
