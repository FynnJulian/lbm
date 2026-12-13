import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from tools import init_velocity_set, init_flow_field, init_collision_operator, macroscopic
from config import velocity_set, collision_operator, Dimensions, tau, steps, Convergence, advection_velocity


def run_time_based_simulation(f, collide, c, w, tau, steps, u_adv):
    nx, ny, Q = f.shape
    for _ in range(steps):
        for x, y in np.ndindex(nx, ny):
            f[x, y] = collide(f[x, y], tau, c, w, u_adv[x, y])
        f_new = np.empty_like(f)
        for x, y in np.ndindex(nx, ny):
            for i in range(Q):
                f_new[(x + c[i, 0]) % nx, (y + c[i, 1]) % ny, i] = f[x, y, i]
        f = f_new
    return f


if __name__ == "__main__":
    c, w = init_velocity_set(velocity_set)
    f = init_flow_field(Dimensions, c, w)
    nx, ny = Dimensions
    collide = init_collision_operator(collision_operator)
    frames, every = 100, 2
    snaps = []
    mass0 = f.sum()
    
    f = np.empty((nx, ny, 9))
    for X, Y in np.ndindex(nx, ny):
        r2 = (X - nx/2)**2 + (Y - ny/2)**2
        rho = 1.0 + 0.05 * np.exp(-r2 / (2*3.0**2))
        f[X, Y] = rho * w

    for X, Y in np.ndindex(nx,ny):
        rho = np.sin(X-nx/2)*np.cos(Y-ny/2)+1
        f[X,Y]=rho * w

    

    if Convergence:
        raise NotImplementedError("Convergence-based simulation is not implemented yet")



    for _ in range(frames):
        f = run_time_based_simulation(f, collide, c, w, tau, every, advection_velocity)
        snaps.append(f.sum(axis=-1) / 3)        # p = cs^2 * rho

    fig, ax = plt.subplots()
    im = ax.imshow(snaps[0].T, origin="lower", cmap="turbo",
               vmin=min(s.min() for s in snaps), vmax=max(s.max() for s in snaps))
    fig.colorbar(im, label="pressure $p$")
    title = ax.set_title("")

    def update(k):
        im.set_data(snaps[k].T)
        title.set_text(f"step {k*every}")
        return im, title

    anim = FuncAnimation(fig, update, frames=len(snaps), interval=50)
    plt.show()
    
    rho, u = macroscopic(f, c)
    print(f"Ran {steps} steps on a {Dimensions[0]}x{Dimensions[1]} grid")
    print(f"Total mass: {mass0:.6f} -> {f.sum():.6f}")
    print(f"Max |u|: {np.linalg.norm(u, axis=-1).max():.3e}")
