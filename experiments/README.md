# Algorithm comparison: CBS vs TPTS vs CBBA

`benchmark.py` runs the three coordination algorithms on the kinematic mock sim and draws the graphs in `results/`.

```bash
cd ~/amr_simulator
source /opt/ros/lyrical/setup.bash && source install/setup.bash
python3 experiments/benchmark.py run     # 3 algorithms x 4, 8, 12, 16 robots x seeds 1..10 = 120 runs, ~2.5 h
python3 experiments/benchmark.py plot    # results/*.png, results/*.csv
```

With the Docker image (see the main README): `./docker/run.sh exec python3 experiments/benchmark.py run` (or `plot`).

`run` skips runs that already finished, so an interrupted suite continues where it stopped. Each run is the full ROS stack from `demo.launch.py` (mock sim, manager, one agent process per robot, the CBS planner) on its own ROS domain. Several runs go in parallel. `--help` lists the options: algorithms, robot counts, seeds, duration, warm-up, rate, load.

## Set-up

| Setting | Value | Why |
|---|---|---|
| Sim | mock, 2x real time | At 4x the robots fell up to a step behind the clock and the mock reported robot-robot contacts. At 2x the lag stays around 0.2 steps. |
| Parallel runs | up to 85 "robots" at once (robots + 1 per run) | Keeps the 16-core machine about half busy. At ~85 % load the lag reached 2 steps and the CPU times grew. |
| Orders | an order about every 1 s while fewer than 2 x N wait | Saturated: every robot always finds work, even CBBA robots holding a bundle of 2, so throughput measures the fleet and not the arrival rate. |
| Duration | 1200 s of sim time, measured over 300-1200 s | Leaves out the start, when all robots leave home at once with full batteries. The window includes charging. |
| Seeds | 1..10 | The seed drives the order locations and arrival times. |
| Everything else | demo defaults | CBS w = 1.2, budget 1 s; CBBA bundle 2, unlimited comms; battery 0.5 % per move / turn, 10 % reserve, 1 % per 4 s charging. |

## Metrics

1. **Throughput** [orders / h]: the fleet's productivity, the headline number for lifelong pickup and delivery.
2. **Travel per order** [moves + turns per delivered order]: how efficient the assignment and the paths are. Detours, swaps and needless trips all add to it. Each move or turn costs 0.5 % battery, so this is also the energy per order.
3. **Coordination CPU per order** [ms]: the computational cost of coordination, the main centralized vs distributed trade-off. It is the CPU time of the agents' strategy callbacks plus all CBS `fleet_planner` callbacks, measured with the per-thread CPU clock and summed over all nodes.

Service time (spawn to delivery) was left out: in a saturated system with a fixed number of waiting orders it follows from the throughput (Little's law), so it adds nothing.

## Files

- `results/throughput.png|csv`, `results/travel_per_delivery.png|csv`, `results/cpu_per_delivery.png|csv`: the mean and standard deviation per algorithm and robot count. The plots show the mean with ±1 std error bars and a band.
- `results/runs.csv`: one row per run, with the three metrics and the counters behind them, plus the checks: contacts, plan conflicts, max lag, blocked robot-steps, and CBS fallbacks to prioritized planning.
- Raw runs: `out/runs/bench/<algo>_n<N>_s<seed>/`. Logs: `logs/bench/`.

## Results (120 runs, 2026-12-15)

| Robots | Throughput [orders / h] CBS / TPTS / CBBA | Travel per order CBS / TPTS / CBBA | CPU per order [ms] CBS / TPTS / CBBA |
|---|---|---|---|
| 4 | 61 ± 7 / 65 ± 6 / 64 ± 4 | 51 ± 5 / 49 ± 5 / 49 ± 3 | 45 ± 12 / 64 ± 7 / 179 ± 22 |
| 8 | 120 ± 12 / 121 ± 9 / 122 ± 6 | 52 ± 5 / 52 ± 4 / 52 ± 3 | 49 ± 9 / 135 ± 23 / 310 ± 28 |
| 12 | 185 ± 10 / 192 ± 8 / 185 ± 5 | 51 ± 3 / 49 ± 2 / 51 ± 1 | 63 ± 13 / 256 ± 67 / 478 ± 20 |
| 16 | 262 ± 18 / 258 ± 11 / 247 ± 19 | 48 ± 3 / 49 ± 2 / 50 ± 4 | 143 ± 116 / 344 ± 114 / 685 ± 87 |

- **Throughput** grows about linearly, ~15-16 orders / h per robot, for all three algorithms. The differences lie within one standard deviation at every fleet size. At this density the fleet is limited by driving and charging, not by coordination. CBBA is lowest at 16 robots (247 vs 262 for CBS), but not significantly with 10 seeds.
- **Travel per order** is flat at ~48-52 moves + turns (~25 % battery) and the same for all three algorithms: the assignment and the paths are about equally efficient.
- **Coordination CPU** is where they differ. CBS stays at 45-63 ms per order up to 12 robots. At 16 robots its mean is 143 ms, with a heavy tail: seed 7 reached 463 ms, when CBS had to give up and fall back to prioritized planning more often (50 fallback rounds at 16 robots over 10 seeds; 8 at 12 robots, 0-1 below). TPTS grows about 5x from 4 to 16 robots and CBBA about 4x, from a much higher base. CBBA is the most expensive at every size: every agent rescores bundles and replans paths (ADPP) on every consensus change.
- **Checks:** 1 contact in 120 runs (TPTS, 16 robots, seed 8: a robot grazed an order stand at t = 170 s, before the measurement window). 42 plan conflicts in 11 runs (31 of them in TPTS). Max lag 2.07 steps (TPTS; the execution guard made a robot wait for another).

## Caveats

- **Same seed, different workload.** The spawn rules skip cells that robots occupy or have planned to use, so order locations diverge between algorithms after the first few orders. The seed fixes the distribution, not the exact sequence.
- **CPU time depends on the machine.** It is measured in Python, under parallel load and with CPU frequency boost, so compare algorithms with each other, not with absolute numbers elsewhere. It excludes middleware (message serialization, DDS). That leaves out part of TPTS's cost, since its token carries every robot's path.
- **Control stalls at 2x.** A robot agent plans on the same thread that runs its motion control. A plan that takes 0.5-1.4 s (TPTS swaps make the robot that lost its task replan several times) pauses control for 1-3 s of sim time at 2x, and the robot overshoots by up to ~1 m before it recovers. This happened in 4 TPTS runs and 1 CBBA run at 12-16 robots (step-end errors of 0.1-1 m; at most 5.2 cm in all other runs). The run with the one contact is among them, but the robot that touched the stand logged no stall just before, so the contact's cause is not established. It does not change the travel metric (moves are counted on the grid), but it can cost those runs a little throughput.
- **Plan conflicts** are momentary disagreements between the plans the robots publish, caught by the manager's monitor (for example a TPTS swap whose victim has not republished yet). The execution guard keeps them from becoming collisions; `contacts` counts actual collisions.
