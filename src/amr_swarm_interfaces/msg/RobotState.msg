# Published by every robot agent (5 Hz and on every completed step) on /fleet/state.
builtin_interfaces/Time stamp
string name
uint32 cell            # cell of the robot's current logical state
uint8 heading
int64 progress         # all plan steps < progress are completed (global step index)
int64 executing        # step being executed, -1 if none
float32 lag            # steps behind the global clock
float32 battery        # [%]
string mode            # IDLE | DELIVER | HOME | ... (the purpose of the active plan) or BLOCKED / ERROR
string status          # ACTIVE | DEACTIVATING (driving home to become inactive) | INACTIVE | KILLED
uint32[] blocked_cells # KILLED: cells its body overlaps; they are static obstacles for the rest of the run
string order_id
bool loaded
uint32 plan_id
float64 x              # world pose of the robot origin (drive axle)
float64 y
float64 yaw
float32 tracking_error # distance to the reference pose right now [m]
float32 step_error     # worst position error at a step end so far (vs. the step's end pose) [m]
float32 step_yaw_error # worst heading error at a step end so far [deg]
string message
