import numpy as np


def init_velocity_set(velocity_set):
    if velocity_set == "D2Q9":
        # Define the D2Q9 velocity set
        c = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
                      [1, 1], [-1, 1], [-1, -1], [1, -1]])
        w = np.array([4/9] + [1/9]*4 + [1/36]*4)
        return c, w
    else:
        raise ValueError("Unsupported velocity set: {}".format(velocity_set))

def init_flow_field(Dimesions, c):
    f = np.zeros((*Dimesions, len(c)))
    for j,k in np.ndindex(Dimesions):
        for i in range(len(c)):
            # Initialize the flow field with zeros
            f[j, k, i] = 0.0
    return f

def init_collision_operator(collision_operator):
    if collision_operator == "BGK":
        # Define the BGK collision operator
        def bgk_collision(f, tau, c, w, u, cs, rho, dt):
            feq = compute_equilibrium_distribution(f, c, w, u, cs, rho)
            return f - (f - feq) * t / tau
        return bgk_collision
    else:
        raise ValueError("Unsupported collision operator: {}".format(collision_operator))
    
def compute_equilibrium_distribution(f, c, w, u, cs, rho):
    c = np.linalg.norm(c)
    feq = w * rho * (1 + u * c / cs**2 + (u * c)**2 / (2 * cs**4) - (u * u) / (2 * cs**2))
    return feq

