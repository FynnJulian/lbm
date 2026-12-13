velocity_set = "D2Q9"         # only one available
collision_operator = "ADE"    # "BGK" or "ADE"
initial_condition = "singlewavex"  # "rest", "gaus", "sincos", "sin", "singlewavex", "singlewavey"
advection_field = "converging"   # advection field type
advection_max_velocity = 0.1

Dimensions = (100, 100)         # (nx, ny) lattice nodes
tau = 0.8                     # BGK relaxation time, must be > 0.5
steps = 100                   # number of time steps
Convergence = False           # convergence-based run not implemented yet
