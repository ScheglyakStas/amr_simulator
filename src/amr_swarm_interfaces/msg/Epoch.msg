# The global step clock (published once by the manager, transient local). Step k runs from t0 + k * step_time to
# t0 + (k + 1) * step_time in sim time; plans are indexed by step. Also describes the run (for the showcase UI).
float64 t0
float64 step_time
string algo            # cbs | tpts | cbba | solo
uint32 robots
uint32 seed
float64 order_interval # mean time between orders [s sim time]
float64 duration       # run length [s sim time] (0 = open-ended)
