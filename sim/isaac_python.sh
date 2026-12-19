#!/usr/bin/env bash
# Run a script with Isaac Sim's Python and the ROS 2 Lyrical that Isaac Sim bundles:
#
#   sim/isaac_python.sh sim/run_sim.py --robots 6 [--headless] ...
#   sim/isaac_python.sh --build-only        # only (re)build install_isaac/
#
# Why: Ubuntu 26.04's ROS 2 Lyrical (/opt/ros/lyrical) is built for the system Python 3.14, and Kit's Python is 3.12, so
# Kit cannot import the system rclpy. The Kit process therefore gets no system ROS at all. It uses the Python 3.12 rclpy
# and ROS libraries in isaacsim.ros2.core/lyrical, plus a Python 3.12 build of amr_swarm_interfaces in install_isaac/.
# That build is made here when missing or older than its sources or than Isaac Sim. The fleet keeps using the system
# build in install/. Both are made from the same .msg files, so the two sides talk over DDS as usual.
#
# The overlay compiles against /opt/ros/lyrical (headers and CMake files: the bundled tree is runtime only) and
# generates the Python bindings with Kit's Python and the bundled Python 3.12 rosidl generators. At run time the C
# libraries resolve to the bundled ROS libraries (same distro, so ABI compatible).
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACSIM="${ISAACSIM_PATH:-$HOME/isaacsim}"
DISTRO=lyrical
ROS_PREFIX="/opt/ros/$DISTRO"
BUNDLED="$ISAACSIM/exts/isaacsim.ros2.core/$DISTRO"
OVERLAY="$WS/install_isaac"
die() { echo "[isaac_python] $*" >&2; exit 2; }

[[ -x "$ISAACSIM/python.sh" ]] || die "Isaac Sim not found at $ISAACSIM (set ISAACSIM_PATH)"
[[ -d "$BUNDLED/rclpy" ]] || die "no bundled ROS 2 $DISTRO in $BUNDLED (needs Isaac Sim 6.3 or newer)"
KIT_PY="$ISAACSIM/kit/python/bin/python3"
PYVER="$(basename "$(ls -d "$ISAACSIM"/kit/python/include/python3.* | head -n 1)")"  # e.g. python3.12

# keep only the entries of a ':' list that do not point into a ROS install or this workspace's builds
strip_ros() { tr ':' '\n' <<<"${1:-}" | grep -vE "^$|^/opt/ros/|^$WS/install" | paste -sd: - || true; }

build_overlay() {
    [[ -f "$ROS_PREFIX/setup.bash" ]] || die "ROS 2 $DISTRO not found in $ROS_PREFIX (its headers are needed to build)"
    local numpy_dir="" d  # Kit's numpy (with its C headers, needed by the Python bindings)
    for d in "$ISAACSIM"/extscache/omni.kit.pip_archive-*/pip_prebundle; do
        [[ -f "$d/numpy/_core/include/numpy/ndarrayobject.h" ]] && { numpy_dir="$d"; break; }
    done
    [[ -n "$numpy_dir" ]] || die "numpy for Kit's Python not found under $ISAACSIM/extscache"
    echo "[isaac_python] building amr_swarm_interfaces for Kit's $PYVER (install_isaac/) ..."
    mkdir -p "$WS/logs"
    rm -rf "$WS/build_isaac" "$OVERLAY"
    # A clean environment: no system ROS Python on the path. The generators run with Kit's Python and the bundled
    # Python 3.12 rosidl packages; catkin_pkg (pure Python, needed by ament_cmake) comes from the system dist-packages,
    # last on the path.
    env -i HOME="$HOME" PATH=/usr/bin:/bin ROS_DISTRO="$DISTRO" \
        AMENT_PREFIX_PATH="$ROS_PREFIX" CMAKE_PREFIX_PATH="$ROS_PREFIX" \
        PYTHONPATH="$BUNDLED/rclpy:$numpy_dir:/usr/lib/python3/dist-packages" \
        LD_LIBRARY_PATH="$ISAACSIM/kit/python/lib:$ROS_PREFIX/lib:$ROS_PREFIX/lib/x86_64-linux-gnu" \
        bash -c '
            set -e
            cmake -S "$1/src/amr_swarm_interfaces" -B "$1/build_isaac" -DCMAKE_INSTALL_PREFIX="$2" -DBUILD_TESTING=OFF \
                -DPython3_EXECUTABLE="$3" -DPython3_ROOT_DIR="$(dirname "$(dirname "$3")")" \
                -DPython3_FIND_STRATEGY=LOCATION -DPython3_NumPy_INCLUDE_DIR="$4/numpy/_core/include"
            cmake --build "$1/build_isaac" -j"$(nproc)"
            cmake --install "$1/build_isaac"' _ "$WS" "$OVERLAY" "$KIT_PY" "$numpy_dir" \
        >"$WS/logs/build_isaac.log" 2>&1 \
        || { tail -n 30 "$WS/logs/build_isaac.log"; die "overlay build failed (logs/build_isaac.log)"; }
    touch "$OVERLAY/COLCON_IGNORE" "$WS/build_isaac/COLCON_IGNORE"  # they hold copies of package.xml
    touch "$OVERLAY/.built"
}

STAMP="$OVERLAY/.built"
if [[ ! -f "$STAMP" || "$ISAACSIM/VERSION" -nt "$STAMP" ]] || \
   [[ -n "$(find "$WS/src/amr_swarm_interfaces" -type f -newer "$STAMP" -print -quit)" ]]; then
    build_overlay
fi
[[ "${1:-}" == --build-only ]] && exit 0

# ---- the Kit process: bundled ROS 2 + the overlay, nothing from /opt/ros
unset COLCON_PREFIX_PATH CMAKE_PREFIX_PATH ROS_PACKAGE_PATH
export ROS_DISTRO="$DISTRO" ROS_VERSION=2 ROS_PYTHON_VERSION=3
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export AMENT_PREFIX_PATH="$OVERLAY:$BUNDLED"
LD_LIBRARY_PATH="$OVERLAY/lib:$BUNDLED/lib:$(strip_ros "${LD_LIBRARY_PATH:-}")"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH%:}"
PYTHONPATH="$OVERLAY/lib/$PYVER/site-packages:$BUNDLED/rclpy:$(strip_ros "${PYTHONPATH:-}")"
export PYTHONPATH="${PYTHONPATH%:}"
exec "$ISAACSIM/python.sh" "$@"
