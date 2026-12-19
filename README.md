# AMR swarm simulator: multi-robot coordination in Isaac Sim

A fleet of Idealworks **iw.hub** robots serves pallet orders in Isaac Sim's `full_warehouse.usd`, driven over ROS 2 Lyrical. You pick one of three coordination algorithms at launch, and it plans the fleet:

| `algo` | Kind | Task allocation | Paths |
|---|---|---|---|
| `cbs` | centralized | Hungarian assignment in a central planner | Conflict-Based Search (bounded-suboptimal focal search); falls back to prioritized planning if a round runs out of time |
| `tpts` | distributed | Token Passing with Task Swaps (Ma et al. 2017): a token carries the tasks and every robot's path | prioritized A* against the token's paths |
| `cbba` | distributed | Consensus-Based Bundle Algorithm (Choi et al. 2009): robots bid and reach consensus | asynchronous decentralized prioritized planning (ADPP, Čáp et al. 2015) |

`solo` runs the robots without any coordination, for comparison.

There is also a **mock sim**: a kinematic simulator that stands in for Isaac Sim. It needs no GPU and runs faster than real time.

## How the demo works

- **Grid.** Robots move on a hidden 1.5 m grid. Each 3 s step they do one action: move one cell forward or back, or turn 90° on the spot. A cell that a wall or rack reaches into is inaccessible. The exception is an overlap of up to 30 cm at the cell's edge, such as goods sticking out of a rack or a rack end guard. Such a cell stays usable, but only in the directions the real geometry allows: a robot may drive along the rack but never face it.
- **Orders.** A pallet appears on a stand in a random free cell, including the aisles between the racks, but never within 4 cells of a robot's start cell. A robot drives under the stand heading north or south and lifts the pallet. It carries the pallet to its own offload stand on the +X wall, lowers it there and drives off.
- **Homes and battery.** Robots start lined up along the −X wall, and that cell is also their charging spot. Every move or turn costs 0.5 % battery. A robot accepts an order only if its battery covers the whole trip and the way home, plus a 10 % reserve. At home it recharges at 1 % per 4 s and can leave before it is full if the next order is affordable.
- **Safety.** Plans are conflict-free. On top of that, each robot checks before every action that the way is physically clear, so a late robot makes the others wait instead of collide.

## Requirements

| Set-up | You need |
|---|---|
| **Docker with Isaac Sim** (recommended) | Linux x86_64; NVIDIA RTX GPU with at least 8 GB (16 GB recommended) and driver ≥ 570.169; 32 GB RAM recommended; Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html); about 70 GB of disk space |
| **Docker, mock sim only** | Linux with Docker. No GPU needed. |
| **Native** (no Docker) | Ubuntu 26.04, ROS 2 Lyrical (with `python3-pyqt5` for the monitor window), Isaac Sim 6.3 unpacked to `~/isaacsim` (or set `ISAACSIM_PATH`), and the same GPU as above. Without Isaac Sim only the mock sim runs. |

The windows (Isaac Sim and the fleet monitor) need a desktop session. Without one, run with `--headless --no-gui`.

Isaac Sim loads the warehouse and robot assets from NVIDIA's asset server, so it needs an internet connection.

## Installation

```bash
./install.sh               # Docker image with Isaac Sim: checks the system, pulls Isaac Sim (~32 GB, once), builds the image
./install.sh --mock-only   # small Docker image with the mock sim only
./install.sh --native      # no Docker: checks your ROS 2 / Isaac Sim install and builds the workspace
./install.sh --check       # only check the system (combine with --mock-only or --native)
```

The script asks you to accept the NVIDIA Isaac Sim license, which is required to run Isaac Sim. It does not use `sudo`: if something is missing, it prints the command that installs it.

## Running

With Docker, use `./docker/run.sh`. With a native install, use `./run_demo.sh`. Both take the same options:

```bash
./docker/run.sh --robots 6 --algo cbs                   # Isaac Sim with its window + the fleet monitor
./docker/run.sh --robots 12 --algo cbba --headless      # no Isaac Sim window
./docker/run.sh --robots 8 --algo tpts --mock --rate 2  # mock sim at 2x real time, no GPU needed
./docker/run.sh --robots 4 --algo tpts --duration 600   # stop after 10 min of sim time and print the summary
```

The demo stops, and prints a run summary, when any of these happens:

- you press Ctrl+C;
- you close the Isaac Sim window;
- a `--duration` run ends.

The terminal shows orders, deliveries and errors. Only one demo can run at a time.

The first Isaac Sim start takes several minutes, because it downloads the assets and compiles the shaders. With Docker, both are kept in Docker volumes (`amr-isaac-*`), so later starts are faster.

| Option | Default | Meaning |
|---|---|---|
| `--robots N` | 4 | number of robots (at most 24: each needs one home and one offload cell) |
| `--algo A` | cbs | `cbs`, `tpts`, `cbba` or `solo` |
| `--mock`, `--rate R` | off, 1.0 | use the mock sim instead of Isaac Sim / its speed relative to real time (0 = as fast as possible) |
| `--headless` / `--no-gui` | off | no Isaac Sim window / no fleet monitor window |
| `--order-interval S` | 20 | mean time between orders [s of sim time] |
| `--max-open M` | robots | maximum number of orders waiting at once |
| `--home-clearance K` | 4 | no orders within K cells of any robot's start cell |
| `--seed S` | 1 | order generator seed (the same seed gives every algorithm the same arrival times) |
| `--duration S` | 0 | stop after S s of sim time (0 = run until stopped) |
| `--step-time T` | 3.0 | duration of one grid step [s] |
| `--cbs-w W`, `--cbs-budget S` | 1.2, 1.0 | CBS suboptimality bound / time budget per planning round [s] |
| `--cbba-bundle B`, `--comm-range R` | 2, 0 | CBBA bundle size / communication range [m] (0 = everyone hears everyone) |
| `--run-name NAME` | `<time>_<algo>_<N>` | name of the log and output folders |
| `--domain ID` | 42 | ROS domain ID, to keep the demo apart from other ROS 2 systems |
| `--show-grid` | off | draw the navigation grid on the floor in Isaac Sim |

`./run_demo.sh --help` lists every option.

## Fleet monitor

The fleet monitor is a separate window that works with both Isaac Sim and the mock sim.

- **Run statistics**: algorithm, time elapsed, pallets delivered (and lost, if any).
- **Robot list**: status (for example "to pickup order 11" or "carrying order 7"), battery and two buttons per robot:
  - **Deactivate** drops the current task and sends the robot home, where it waits. It is greyed out while the robot carries a pallet. **Activate** puts the robot back to work.
  - **Kill** simulates a critical failure. The robot stops at once and stays where it is for the rest of the run, as an obstacle the others avoid. An order it was on its way to fetch goes back to the queue, and a pallet it carries counts as lost.
- **2D map**:
  - Inaccessible cells are darkened, including those blocked by killed robots.
  - Robots are yellow rectangles with their number. A triangle marks the front.
  - Pallets are shown on their stands and on the robots carrying them.
  - Each robot's path to its next waypoint is drawn in the colour of its list entry.
  - The mouse wheel zooms, dragging pans, and a double-click fits the map to the window.

The same commands work from a terminal that has the demo's ROS environment, for example from `./docker/run.sh shell`:

```bash
ros2 service call /r3/command amr_swarm_interfaces/srv/RobotCommand "{command: deactivate}"   # or activate / kill
```

## Outputs

Each run writes to `out/runs/<run-name>/`:

- `summary.json`: deliveries, throughput, lead and wait times, charges, lowest battery, killed and inactive robots, lost orders, collisions (`contacts`), plan conflicts, the moves and turns driven, and the CPU time spent on coordination. It is updated every 30 s and at the end of the run.
- `orders.csv`: one row per delivered order, with its spawn, assignment, pickup and delivery times.
- `timeline.csv`: the same counters every 10 s of sim time, so you can leave the start-up out of a measurement.

The full logs are in `logs/<run-name>/sim.log` and `ros.log`.

## Algorithm comparison

`experiments/README.md` compares the three algorithms: throughput, travel and coordination CPU per order, with 4 to 16 robots and 10 seeds each. The graphs are in `results/`.

## Troubleshooting

- **"the Isaac Sim licence is not accepted yet"**: run `./install.sh` and accept the license, or set `ACCEPT_EULA=Y`.
- **No window appears (Docker)**: `./docker/run.sh` allows local connections to your X display while the demo runs (`xhost +local:`), then removes that permission. If your desktop blocks X clients from containers, run with `--headless --no-gui`.
- **"a demo is already running"**: stop the other demo first. With Docker, `docker ps` shows it as `amr-simulator-demo-<pid>`.
- **The mock sim cannot find `out/grid.json`**: Isaac Sim builds the grid files on every start. They also ship with the repository; restore them with `git checkout out/`.
