velocity_set = "D2Q9"         # only one available
collision_operator = "BGK"    # only one available

Dimensions = (32, 32)         # (nx, ny) lattice nodes
tau = 0.8                     # BGK relaxation time, must be > 0.5
steps = 100                   # number of time steps
Convergence = False           # convergence-based run not implemented yet
