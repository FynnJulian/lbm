import numpy as np

from tools import init_velocity_set, init_flow_field, init_collision_operator, macroscopic
from config import velocity_set, collision_operator, Dimensions, tau, steps, Convergence


def run_time_based_simulation(f, collide, c, w, tau, steps):
    nx, ny, Q = f.shape
    for _ in range(steps):
        # 1) collision (local, in place is safe)
        for x, y in np.ndindex(nx, ny):
            f[x, y] = collide(f[x, y], tau, c, w)
        # 2) streaming into a separate array (periodic boundaries)
        f_new = np.empty_like(f)
        for x, y in np.ndindex(nx, ny):
            for i in range(Q):
                f_new[(x + c[i, 0]) % nx, (y + c[i, 1]) % ny, i] = f[x, y, i]
        f = f_new
    return f


if __name__ == "__main__":
    c, w = init_velocity_set(velocity_set)
    f = init_flow_field(Dimensions, c, w)
    collide = init_collision_operator(collision_operator)

    if Convergence:
        raise NotImplementedError("Convergence-based simulation is not implemented yet")

    mass0 = f.sum()
    f = run_time_based_simulation(f, collide, c, w, tau, steps)
    rho, u = macroscopic(f, c)
    print(f"Ran {steps} steps on a {Dimensions[0]}x{Dimensions[1]} grid")
    print(f"Total mass: {mass0:.6f} -> {f.sum():.6f}")
    print(f"Max |u|: {np.linalg.norm(u, axis=-1).max():.3e}")
