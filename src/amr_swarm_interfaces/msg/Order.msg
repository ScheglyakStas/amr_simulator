string id
uint32 cell
string state           # OPEN | ASSIGNED | PICKED | DELIVERED | CLEARED | LOST (its robot was killed)
string robot
float64 t_spawn        # sim time [s]; 0 = not yet
float64 t_assigned
float64 t_picked
float64 t_delivered
