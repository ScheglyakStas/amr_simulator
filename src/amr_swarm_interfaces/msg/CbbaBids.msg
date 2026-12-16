# CBBA consensus message (Choi, Brunet & How 2009), broadcast on /cbba/bids by every agent: its view of the
# winning bids, the winners and the age of its information about every agent.
builtin_interfaces/Time stamp
string sender
string[] task_ids
float64[] bids         # y: winning bid per task
string[] winners       # z: winning agent per task ("" = none)
string[] ts_agents     # s: time of the newest information about each agent [s, sim time]
float64[] ts_times
