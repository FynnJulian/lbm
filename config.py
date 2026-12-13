import numpy as np

velocity_set = "D2Q9"         # only one available
collision_operator = "ADE"    # "BGK" or "ADE"

Dimensions = (50, 50)         # (nx, ny) lattice nodes
tau = 0.8                     # BGK relaxation time, must be > 0.5
steps = 100                   # number of time steps
Convergence = False           # convergence-based run not implemented yet


# ---------------------------------------------------------------------------
# Prescribed advection velocity field for the ADE
# ---------------------------------------------------------------------------
# advection_velocity has shape (nx, ny, 2), same node layout as f (nx, ny, Q):
#   advection_velocity[x, y] = [u_x, u_y]   in lattice units (dx = dt = 1)
# All fields are periodic and divergence free, and are scaled so that
# max |u| = advection_speed. Keep advection_speed well below c_s = 1/sqrt(3)
# (about 0.577); 0.1 or less is safe.
advection_field = "swirl"     # "swirl", "wave", "shear" or "uniform"
advection_speed = 0.1         # max |u| in lattice units

_nx, _ny = Dimensions
_X, _Y = np.meshgrid(np.arange(_nx), np.arange(_ny), indexing="ij")
_xh, _yh = _X / _nx, _Y / _ny  # normalised coordinates in [0, 1)

if advection_field == "swirl":
    # single vortex in the middle of the box, from the stream function
    # psi = sin^2(pi x) sin^2(pi y);  u_x = d psi/dy,  u_y = -d psi/dx
    _ux = np.sin(np.pi * _xh)**2 * np.sin(2 * np.pi * _yh) * np.pi / _ny
    _uy = -np.sin(2 * np.pi * _xh) * np.sin(np.pi * _yh)**2 * np.pi / _nx
elif advection_field == "wave":
    # uniform drift in x with a sinusoidal transverse component (wavy streamlines)
    wave_number = 2           # number of wavelengths across the box in x
    wave_amplitude = 0.5      # u_y amplitude relative to u_x
    _ux = np.ones((_nx, _ny))
    _uy = wave_amplitude * np.sin(2 * np.pi * wave_number * _xh)
elif advection_field == "shear":
    # two opposing streams (double shear layer): +x in the middle band,
    # -x in the outer band, smooth tanh transitions at y = ny/4 and 3ny/4
    shear_width = _ny / 20    # thickness of the shear layers in nodes
    _ux = np.where(_Y <= _ny / 2,
                   np.tanh((_Y - _ny / 4) / shear_width),
                   np.tanh((3 * _ny / 4 - _Y) / shear_width))
    _uy = np.zeros((_nx, _ny))
elif advection_field == "uniform":
    _ux = np.ones((_nx, _ny))
    _uy = np.zeros((_nx, _ny))
else:
    raise ValueError(f"Unknown advection_field {advection_field!r}")

advection_velocity = np.stack([_ux, _uy], axis=-1)
advection_velocity *= advection_speed / np.linalg.norm(advection_velocity, axis=-1).max()
