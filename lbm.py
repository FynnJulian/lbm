from tools import *
from config import Collsion_operator, velocity_set, Dimensions, Convergence, steps, step_size


"""initialising Simulation"""

c, w = init_velocity_set(velocity_set)
f = init_flow_field(Dimensions, c, w)
collision_operator = init_collision_operator(Collsion_operator, c, w)

time = 0
dt = 1

"""simulation without convergence criterion"""
def run_time_based_simulation(f, collision_operator, c, w, time, steps, dt):
    for step in range(steps):
        f_new = np.array(x, y, i)
        for x,y in f[x, y, :]:
            p = sum(f[x , y, :] , axis=2)
            pu = 0
            for i in range(len(c)):
                pu = pu + c[i] * f[x, y, i]
            u = pu / p
            for i in range(len(c)):
                f_new = collision_operator(f[x, y, i], tao, c[i], w[i], cs, roh, dt)
                step = c[i] * dt 
                f[x + step[0], y + step[1], i] = f_new

        time += dt
    return f, time

"""starting simulation"""
if Convergence == False:
    run_time_based_simulation(f, collision_operator, c, w, time, steps, dt)

