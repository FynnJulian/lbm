velocity_set = "D2Q9"         # only one available
collision_operator = "ADE"    # "BGK" or "ADE"
initial_condition = "SingleWaveY"
advection_field = "uniform"   # advection field type
advection_max_velocity = 0.1

Dimensions = (50, 50)         # (nx, ny) lattice nodes
tau = 0.8                     # BGK relaxation time, must be > 0.5
steps = 100                   # number of time steps
Convergence = False           # convergence-based run not implemented yet
