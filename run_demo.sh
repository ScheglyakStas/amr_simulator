#!/usr/bin/env bash
# Start the whole AMR swarm demo: Isaac Sim (or the mock sim) and the ROS 2 side (manager, robot agents, CBS planner,
# fleet monitor window). Ctrl+C, closing the Isaac Sim window or the end of a --duration run stops everything.
#
#   ./run_demo.sh [options]
#
#   --robots N            number of robots, 1..24 (default 4; the grid's number of home/offload pairs)
#   --algo A              cbs (centralized) | tpts | cbba (distributed) | solo (test)   (default cbs)
#   --mock                kinematic mock sim instead of Isaac Sim (no GPU needed)
#   --rate R              mock sim real-time factor (default 1.0; 0 = as fast as possible)
#   --headless            Isaac Sim without its window
#   --no-gui              no fleet monitor window
#   --show-grid           debug: draw the navigation grid on the floor in Isaac Sim
#   --seed S              order generator seed (default 1)
#   --order-interval S    mean time between orders [s sim time] (default 20)
#   --max-open M          cap on waiting orders (default: number of robots)
#   --home-clearance K    no orders within K cells of any robot's start cell (default 4)
#   --step-time T         duration of one grid step [s] (default 3.0)
#   --duration S          stop after S seconds of sim time and print the summary (default: run until Ctrl+C)
#   --cbs-w W             CBS suboptimality bound (default 1.2)
#   --cbs-budget S        CBS time budget per planning round [s] (default 1.0)
#   --cbba-bundle B       CBBA bundle size (default 2)
#   --comm-range R        CBBA communication range [m] (default 0 = unlimited)
#   --run-name NAME       output folder name (default: <time>_<algo>_<N>)
#   --domain ID           ROS_DOMAIN_ID (default: the current one, else 42)
#   --no-build            do not rebuild the workspace even if sources changed
#   --monitor-shots DIR   save fleet monitor window captures to DIR (checks; with QT_QPA_PLATFORM=offscreen too)
#
# Logs: logs/<run-name>/{sim,ros}.log. Metrics: out/runs/<run-name>/{orders.csv,summary.json}.
# ROS networking: the demo's processes use local discovery only (LOCALHOST, no discovery server).
set -euo pipefail
set -m  # job control: the sim and the launch get their own process groups, so each can be stopped as a whole

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WS"
export ISAACSIM_PATH="${ISAACSIM_PATH:-$HOME/isaacsim}"  # also read by sim/isaac_python.sh
ISAACSIM="$ISAACSIM_PATH"

ROBOTS=4; ALGO=cbs; MOCK=false; RATE=1.0; HEADLESS=false; GUI=true; SHOW_GRID=false; BUILD=true
SEED=1; ORDER_INTERVAL=20.0; MAX_OPEN=0; STEP_TIME=3.0; DURATION=0; CBS_W=1.2; CBS_BUDGET=1.0
CBBA_BUNDLE=2; COMM_RANGE=0.0; RUN_NAME=""; MONITOR_SHOTS=""; HOME_CLEARANCE=4
die() { echo "[run_demo] $*" >&2; exit 2; }
need() { [[ $# -ge 2 && -n "$2" ]] || die "$1 needs a value"; }
while [[ $# -gt 0 ]]; do
    case "$1" in
        --robots) need "$@"; ROBOTS="$2"; shift ;;
        --algo) need "$@"; ALGO="$2"; shift ;;
        --mock) MOCK=true ;;
        --rate) need "$@"; RATE="$2"; shift ;;
        --headless) HEADLESS=true ;;
        --no-gui) GUI=false ;;
        --show-grid) SHOW_GRID=true ;;
        --seed) need "$@"; SEED="$2"; shift ;;
        --order-interval) need "$@"; ORDER_INTERVAL="$2"; shift ;;
        --max-open|--max-orders) need "$@"; MAX_OPEN="$2"; shift ;;
        --home-clearance) need "$@"; HOME_CLEARANCE="$2"; shift ;;
        --step-time) need "$@"; STEP_TIME="$2"; shift ;;
        --duration) need "$@"; DURATION="$2"; shift ;;
        --cbs-w) need "$@"; CBS_W="$2"; shift ;;
        --cbs-budget) need "$@"; CBS_BUDGET="$2"; shift ;;
        --cbba-bundle) need "$@"; CBBA_BUNDLE="$2"; shift ;;
        --comm-range) need "$@"; COMM_RANGE="$2"; shift ;;
        --run-name) need "$@"; RUN_NAME="$2"; shift ;;
        --domain) need "$@"; export ROS_DOMAIN_ID="$2"; shift ;;
        --no-build) BUILD=false ;;
        --monitor-shots) need "$@"; MONITOR_SHOTS="$2"; shift ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
    shift
done

# ---- checks
[[ "$ROBOTS" =~ ^[0-9]+$ ]] || die "--robots must be a number"
[[ "$HOME_CLEARANCE" =~ ^[0-9]+$ ]] || die "--home-clearance must be a whole number of cells"
MAX_ROBOTS=24
if [[ -f out/grid_stats.json ]]; then
    MAX_ROBOTS=$(python3 -c "import json; print(json.load(open('out/grid_stats.json')).get('max_robots', 24))")
fi
(( ROBOTS >= 1 && ROBOTS <= MAX_ROBOTS )) || die "--robots must be 1..$MAX_ROBOTS (one home and one offload cell each)"
case "$ALGO" in cbs|tpts|cbba|solo) ;; *) die "--algo must be cbs, tpts, cbba or solo" ;; esac
if [[ "$MOCK" == false && ! -x "$ISAACSIM/python.sh" ]]; then
    die "Isaac Sim not found at $ISAACSIM (set ISAACSIM_PATH, or use --mock)"
fi
if pgrep -f "sim/run_sim.py|lib/amr_swarm/(robot_agent|warehouse_manager|mock_sim)" >/dev/null; then
    die "a demo is already running (pids: $(pgrep -f 'sim/run_sim.py|lib/amr_swarm/' | tr '\n' ' ')); stop it first"
fi
if [[ -z "${DISPLAY:-}" ]] && { [[ "$GUI" == true ]] || [[ "$MOCK" == false && "$HEADLESS" == false ]]; }; then
    echo "[run_demo] warning: no DISPLAY: the windows cannot open (use --headless --no-gui)"
fi

# ---- ROS 2 environment (local discovery for every process started here)
if [[ -z "${ROS_DISTRO:-}" ]]; then
    set +u; source /opt/ros/lyrical/setup.bash; set -u
fi
unset ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"

# ---- build when the sources are newer than the last build
STAMP=install/.run_demo_built
if [[ "$BUILD" == true ]]; then
    if [[ ! -f install/setup.bash || ! -f "$STAMP" ]] || \
       [[ -n "$(find src -type f -newer "$STAMP" -not -path '*/__pycache__/*' -print -quit)" ]]; then
        echo "[run_demo] building the workspace ..."
        mkdir -p logs
        colcon build --symlink-install >logs/build.log 2>&1 || { tail -n 40 logs/build.log; die "build failed (logs/build.log)"; }
        touch "$STAMP"
    fi
    # Isaac Sim imports the interfaces with its own Python: a separate build (see sim/isaac_python.sh)
    if [[ "$MOCK" == false ]]; then sim/isaac_python.sh --build-only || die "interface build for Isaac Sim failed"; fi
fi
set +u; source install/setup.bash; set -u

RUN_NAME="${RUN_NAME:-$(date +%Y%m%d-%H%M%S)_${ALGO}_${ROBOTS}}"
LOGS="logs/$RUN_NAME"
mkdir -p "$LOGS"
echo "[run_demo] $ROBOTS robots, algo $ALGO, $([[ $MOCK == true ]] && echo "mock sim (rate $RATE)" || echo "Isaac Sim"), "\
"ROS_DOMAIN_ID=$ROS_DOMAIN_ID, logs in $LOGS/"

# ---- stopping (always: Ctrl+C, a crash, the sim window closed, the run over)
SIM_PID=""; LAUNCH_PID=""; TAIL_PID=""
stop_group() {  # stop_group PID NAME TIMEOUT_S SIGNAL_TARGET(group|leader)
    local pid=$1 name=$2 timeout=$3 target=$4
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || return 0
    echo "[run_demo] stopping $name"
    if [[ "$target" == leader ]]; then kill -INT "$pid" 2>/dev/null || true; else kill -INT -- "-$pid" 2>/dev/null || true; fi
    for _ in $(seq 1 $((timeout * 5))); do kill -0 -- "-$pid" 2>/dev/null || return 0; sleep 0.2; done
    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-$pid" 2>/dev/null || true
}
cleanup() {
    trap '' INT TERM
    # the launch forwards SIGINT to its nodes (signalling the whole group as well would interrupt their cleanup)
    stop_group "$LAUNCH_PID" "the fleet" 20 leader
    # Isaac Sim: python.sh runs Kit as a child, so the signal has to go to the whole group
    stop_group "$SIM_PID" "the simulator" 30 group
    [[ -n "$TAIL_PID" ]] && kill -- "-$TAIL_PID" 2>/dev/null || true  # the whole tail | grep | sed pipeline
    if grep -q "run summary" "$LOGS/ros.log" 2>/dev/null; then
        echo
        grep -A7 "run summary" "$LOGS/ros.log" | tail -n 8 | sed -E 's/^\[[^]]*\] (\[[^]]*\] )?//'
    fi
    echo "[run_demo] logs: $LOGS/   metrics: out/runs/$RUN_NAME/"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# ---- simulator
if [[ "$MOCK" == false ]]; then
    SIM_ARGS=(--robots "$ROBOTS")
    [[ "$HEADLESS" == true ]] && SIM_ARGS+=(--headless)
    [[ "$SHOW_GRID" == true ]] && SIM_ARGS+=(--show-grid)
    sim/isaac_python.sh sim/run_sim.py "${SIM_ARGS[@]}" >"$LOGS/sim.log" 2>&1 &
    SIM_PID=$!
    disown  # we track it ourselves; no job-control messages
    echo "[run_demo] Isaac Sim starting (pid $SIM_PID); waiting for the warehouse grid ..."
    t0=$SECONDS
    until grep -q "published /warehouse/grid" "$LOGS/sim.log" 2>/dev/null; do
        if ! kill -0 "$SIM_PID" 2>/dev/null; then
            echo "[run_demo] Isaac Sim exited during start-up:"; grep -E "ERROR|Error|Traceback|run_sim\]" "$LOGS/sim.log" | tail -n 15
            exit 1
        fi
        (( SECONDS - t0 > 900 )) && { echo "[run_demo] Isaac Sim did not get ready in 15 min"; exit 1; }
        if (( (SECONDS - t0) % 20 == 19 )); then
            echo "[run_demo]   ... $((SECONDS - t0)) s: $(grep '\[run_sim\]' "$LOGS/sim.log" | tail -n 1 | cut -c1-110)"
        fi
        sleep 1
    done
    echo "[run_demo] Isaac Sim ready after $((SECONDS - t0)) s"
elif [[ ! -f out/grid.json || ! -f out/fine_map.npz ]]; then
    [[ -x "$ISAACSIM/python.sh" ]] || die "the mock needs out/grid.json, built once by Isaac Sim (sim/run_sim.py --grid-only)"
    echo "[run_demo] building the grid once with Isaac Sim (--grid-only) ..."
    sim/isaac_python.sh sim/run_sim.py --grid-only --headless >"$LOGS/grid.log" 2>&1 || true
    [[ -f out/grid.json ]] || die "grid build failed, see $LOGS/grid.log"
fi

# ---- the fleet (ROS 2 side)
ros2 launch amr_swarm demo.launch.py robots:="$ROBOTS" algo:="$ALGO" mock:="$MOCK" rate:="$RATE" \
    gui:="$GUI" seed:="$SEED" order_interval:="$ORDER_INTERVAL" max_open:="$MAX_OPEN" step_time:="$STEP_TIME" \
    duration:="$DURATION" cbs_w:="$CBS_W" cbs_budget:="$CBS_BUDGET" cbba_bundle:="$CBBA_BUNDLE" \
    comm_range:="$COMM_RANGE" home_clearance:="$HOME_CLEARANCE" run_name:="$RUN_NAME" ${MONITOR_SHOTS:+monitor_shots:="$MONITOR_SHOTS"} \
    >"$LOGS/ros.log" 2>&1 &
LAUNCH_PID=$!
disown  # we track it ourselves; no job-control messages
echo "[run_demo] fleet started (pid $LAUNCH_PID). Ctrl+C stops the demo."
# the manager's story in the terminal: orders, deliveries, kills, errors (everything else is in the logs)
(tail -n +1 -F "$LOGS/ros.log" 2>/dev/null | grep --line-buffered -E \
    "warehouse_manager\].*(epoch|order o|delivered|lost|killed|duration)|KILLED|command (deactivate|activate|kill)|ERROR|Traceback|process has died" \
    | sed -u -E 's/^\[[^]]*\] \[[A-Z]+\] \[[0-9.]+\] \[([a-z_0-9]+)\]: /  \1: /') &
TAIL_PID=$!
disown  # we track it ourselves; no job-control messages

# ---- wait: until Ctrl+C, either side exits, or the --duration run is over
DONE_AT=""
while true; do
    if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then echo "[run_demo] the fleet exited"; break; fi
    if [[ -n "$SIM_PID" ]] && ! kill -0 "$SIM_PID" 2>/dev/null; then echo "[run_demo] Isaac Sim exited"; break; fi
    if [[ -z "$DONE_AT" ]] && grep -q "duration reached" "$LOGS/ros.log" 2>/dev/null; then
        DONE_AT=$SECONDS
        echo "[run_demo] run complete ($DURATION s sim time)"
    fi
    if [[ -n "$DONE_AT" ]] && (( SECONDS - DONE_AT >= 3 )); then break; fi
    sleep 1
done
exit 0
