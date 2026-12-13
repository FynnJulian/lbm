import numpy as np
from config import advection_velocity


def init_velocity_set(name):
    """Return lattice velocities c (Q, 2) and weights w (Q,)."""
    if name != "D2Q9":
        raise ValueError(f"Unknown velocity set {name!r}, only 'D2Q9' is available")
    c = np.array([[0, 0],
                  [1, 0], [0, 1], [-1, 0], [0, -1],
                  [1, 1], [-1, 1], [-1, -1], [1, -1]])
    w = np.array([4/9] + [1/9] * 4 + [1/36] * 4)
    return c, w


def init_flow_field(dims, c, w, initial_conditon:str, rho0=1.0):
    nx,ny = dims
    f = np.empty((nx, ny, 9))
    match initial_conditon.lower():
        case "rest":
            f = np.empty((*dims, len(c)))
            f[:] = rho0 * w                     # equilibrium at rest
        case "gaus":
            for X, Y in np.ndindex(nx, ny):
                r2 = (X - nx/2)**2 + (Y - ny/2)**2
                rho = 1.0 + 0.05 * np.exp(-r2 / (2*3.0**2))
                f[X, Y] = rho * w
        case "sincos":
            for X, Y in np.ndindex(nx,ny):
                rho = np.sin(X-nx/2)*np.cos(Y-ny/2)+1
                f[X,Y]=rho * w
        case "sin":
            for X, Y in np.ndindex(nx,ny):
                 rho = np.sin(0.02*(X-nx/2))+1
                 f[X,Y]=rho * w
        case "singlewavex":
            for X,Y in np.ndindex(nx,ny):
                rho = 1 + np.exp(-5*(X-nx/2)**2/20)
                f[X,Y]=rho*w
        case "singlewavey":
                    for X,Y in np.ndindex(nx,ny):
                        rho = 1 + np.exp(-5*(Y-ny/2)**2/20)
                        f[X,Y]=rho*w
    return f


def bgk_collision(f_node, tau, c, w, dt=1.0, cs2=1/3):
    rho = f_node.sum()
    u = (f_node @ c) / rho
    cu = c @ u
    feq = w * rho * (1 + cu/cs2 + cu**2/(2*cs2**2) - (u @ u)/(2*cs2))
    return f_node - dt/tau * (f_node - feq)


def ade_collision(f_node, tau, c, w, dt=1.0, cs2=1/3, u_node=advection_velocity):
    u = np.array([u_node, 0])
    rho = f_node.sum()
    # = (f_node @ c) / rho 
    cu = c @ u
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

