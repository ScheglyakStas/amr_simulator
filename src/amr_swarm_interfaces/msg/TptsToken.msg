# The TPTS token (Ma et al. 2017), broadcast on /tpts/token. Only the holder changes it; it carries the task
# assignment and every agent's current path, so the holder plans against an exact picture of the fleet.
uint64 version         # increases with every publication; older tokens are ignored
string holder
string[] queue         # agents that requested the token, in order
string[] task_ids      # orders known to the token that are not picked yet
uint32[] task_cells
string[] task_agents   # assignee ("" = unassigned)
int64[] task_arrival   # step of the assignee's LIFT_UP at the pickup (-1 = unassigned)
Plan[] paths           # every agent's current plan
