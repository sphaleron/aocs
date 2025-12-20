import numpy as np
from integrator import integrate
import matplotlib.pyplot as plt
import quaternion
import mrp

def quaternion_integrate(t, q0, w0):
    x0 = np.concatenate((q0, w0))
    
    JB = np.diag([100.0, 50.0, 25.0])
    
    control = lambda x, t, u: quaternion.control(x, t, u, JB)
    torque = lambda x, t: np.zeros(3)
    def reg(x):
        q = x[0:4]
        x[0:4] = q / np.linalg.norm(q)
        return x
    
    y = integrate(control, torque, x0, t, reg)

    return y

def mrp_integrate(t, s0, w0):
    x0 = np.concatenate((s0, w0))
    
    JB = np.diag([100.0, 50.0, 25.0])
    
    control = lambda x, t, u: mrp.control(x, t, u, JB)
    torque = lambda x, t: np.zeros(3)
    def reg(x):
        s2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
        if s2 > 1.001:
            x[0:3] = -x[0:3] / s2
        return x
    
    y = integrate(control, torque, x0, t, reg)

    return y

def convert_to_mrp(Q):
    N = Q.shape[0]
    mrps = np.zeros([N, 3])
    for i in range(N):
        mrps[i, :] = quaternion.as_mrp(Q[i, 0:4])
    return mrps

if __name__ == "__main__":
    # w0 = np.array([0, 0.01, 0]) # a)
    # w0 = np.array([0.01, 0.0001, 0.0001]) # b)
    w0 = np.array([0.0001, 0.01, 0.0001]) # c)
    
    T = int(2.5 * 3600)
    T = 1000

    # 1 second time step
    t = np.linspace(0, T, T + 1)
    
    q0 = np.array([0, 0, 0, 1])
    Q = quaternion_integrate(t, q0, w0)
    Qm = convert_to_mrp(Q)
    
    s0 = np.array([0, 0, 0])
    M = mrp_integrate(t, s0, w0)

    plt.figure()

    for i in range(3):
        plt.subplot(3, 1, i + 1)
        plt.plot(t, Qm[:, i])
        plt.plot(t, M[:, i])

    plt.show()