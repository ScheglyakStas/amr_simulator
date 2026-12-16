# Published by whoever changes an order's state: agents (PICKED, DELIVERED, ASSIGNED / UNASSIGNED in the distributed
# algorithms) or the central planner (ASSIGNED / UNASSIGNED).
builtin_interfaces/Time stamp
string order_id
string robot
string event           # ASSIGNED | UNASSIGNED | PICKED | DELIVERED | FAILED
int64 step
