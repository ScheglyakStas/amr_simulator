#!/usr/bin/env bash
# Container entry point: ROS 2 + workspace environment, then the given command (default: ./run_demo.sh --help).
set -eo pipefail
umask 0002  # files written to the bind-mounted out/, logs/, results/ stay group-writable for the host user

# Isaac Sim's licence must be accepted explicitly (ACCEPT_EULA=Y, passed by docker/run.sh once accepted)
if [[ -x /isaac-sim/license.sh ]]; then
    /isaac-sim/license.sh >/dev/null || { /isaac-sim/license.sh; exit 1; }
fi

source /opt/ros/lyrical/setup.bash
source /opt/amr_simulator/install/setup.bash
cd /opt/amr_simulator
exec "$@"
