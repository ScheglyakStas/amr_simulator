# The navigation grid of the warehouse, published once (transient local) by the sim.
# Cells are indexed row-major: index = row * cols + col; row 0 is the southmost row (lowest y),
# col 0 the westernmost column (lowest x). Headings: 0 = E (+x), 1 = N (+y), 2 = W (-x), 3 = S (-y).

std_msgs/Header header

float64 cell_size              # [m]
float64 origin_x               # world x of the south-west corner of cell (0, 0) [m]
float64 origin_y               # world y of the south-west corner of cell (0, 0) [m]
uint32 cols
uint32 rows

uint8[] accessible             # per cell: 1 = robots may stand and drive here
uint8[] turn_mask              # per cell: bit 2h = left turn from heading h allowed, bit 2h+1 = right turn
uint8[] motion_mask            # per cell: 1 = may rest along X (E/W), 2 = along Y (N/S), 4 = move to the E
                               # neighbour clear, 8 = move to the N neighbour clear

string[] robot_names           # one entry per robot, e.g. "r0"
uint32[] home_cells            # per robot: start / charging cell (on the -x wall)
uint32[] offload_cells         # per robot: offload stand cell (on the +x wall)
uint8 start_heading            # heading of every robot at its home cell

float64 robot_centre_offset    # robot origin (drive axle) to geometric centre, along the heading [m] (negative = behind)
