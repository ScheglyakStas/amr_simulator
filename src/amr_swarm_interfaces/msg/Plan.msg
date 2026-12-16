# A robot's time-indexed plan. actions[i] runs during global step t0 + i; cells/headings hold the states (one more
# than actions); the footprint of step i is fp_cells[sum(fp_len[:i]) : sum(fp_len[:i + 1])].
# After the last action the robot stays in its last cell.
string agent
uint32 plan_id
int64 t0
string order_id        # order served by this plan ("" = none)
string purpose         # DELIVER | HOME | PARK | ...
uint32 round           # planning round that produced it: fleet_planner round (cbs), token version (tpts), 0 = local
float64 priority       # planning priority of the agent (cbba / ADPP: higher plans first; ties: lower robot index)
uint32[] cells
uint8[] headings
uint8[] actions        # amr_swarm.core.actions.Act: WAIT 0, FWD 1, BACK 2, TURN_L 3, TURN_R 4, LIFT_UP 5, LIFT_DOWN 6
uint32[] fp_cells
uint8[] fp_len
