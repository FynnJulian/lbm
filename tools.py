import numpy as np


def init_velocity_set(name):
    """Return lattice velocities c (Q, 2) and weights w (Q,)."""
    if name != "D2Q9":
        raise ValueError(f"Unknown velocity set {name!r}, only 'D2Q9' is available")
    c = np.array([[0, 0],
                  [1, 0], [0, 1], [-1, 0], [0, -1],
                  [1, 1], [-1, 1], [-1, -1], [1, -1]])
    w = np.array([4/9] + [1/9] * 4 + [1/36] * 4)
    return c, w


def init_flow_field(dims, c, w, rho0=1.0):
    f = np.empty((*dims, len(c)))
    f[:] = rho0 * w                     # equilibrium at rest
    return f


def bgk_collision(f_node, tau, c, w, u_node=None, dt=1.0, cs2=1/3):
    # u_node is ignored: BGK computes its own velocity from f
    rho = f_node.sum()
    u = (f_node @ c) / rho
    cu = c @ u
    feq = w * rho * (1 + cu/cs2 + cu**2/(2*cs2**2) - (u @ u)/(2*cs2))
    return f_node - dt/tau * (f_node - feq)


def ade_collision(f_node, tau, c, w, u_node, dt=1.0, cs2=1/3):
    """ADE collision at one node; u_node = [u_x, u_y] is the prescribed advection velocity."""
    rho = f_node.sum()                  # transported scalar (concentration)
    cu = c @ u_node
    feq = w * rho * (1 + cu/cs2)
    return f_node - dt/tau * (f_node - feq)


def init_collision_operator(name):
    """Return the collision function selected in config.py."""
    operators = {"BGK": bgk_collision, "ADE": ade_collision}
    if name not in operators:
        raise ValueError(f"Unknown collision operator {name!r}, available: {list(operators)}")
    return operators[name]


def macroscopic(f, c):
    """Density rho (nx, ny) and velocity u (nx, ny, 2) of the whole field."""
    rho = f.sum(axis=-1)
    u = (f @ c) / rho[..., None]
    return rho, u
