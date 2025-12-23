import numpy as np
from integrator import integrate
import matplotlib.pyplot as plt
import quaternion
import mrp

def quaternion_integrate(t, q0, w0):
    JB = np.diag([100.0, 50.0, 25.0])
    x0 = np.concatenate((w0, q0))
    
    eom = quaternion.EOM(JB)
    control = lambda x, t: np.zeros(3)
    perturbation = lambda x, t: np.zeros(3)
    
    y = integrate(eom.evaluate, control, perturbation, eom.regularize, x0, t)

    return y

def mrp_integrate(t, p0, w0):
    JB = np.diag([100.0, 50.0, 25.0])
    x0 = np.concatenate((w0, p0))
    
    eom = mrp.EOM(JB)
    control = lambda x, t: np.zeros(3)
    perturbation = lambda x, t: np.zeros(3)
    
    y = integrate(eom.evaluate, control, perturbation, eom.regularize, x0, t)

    return y

def convert_to_mrp(Q):
    N = Q.shape[0]
    mrps = np.zeros([N, 3])
    for i in range(N):
        mrps[i, :] = quaternion.as_mrp(Q[i, 3:7])
    return mrps

if __name__ == "__main__":
    # w0 = np.array([0, 0.01, 0]) # a)
    # w0 = np.array([0.01, 0.0001, 0.0001]) # b)
    w0 = np.array([0.0001, 0.01, 0.0001]) # c)
    
    T = int(2.5 * 3600)
    # T = 1000

    # 1 second time step
    t = np.linspace(0, T, T + 1)
    
    q0 = np.array([0, 0, 0, 1])
    Q = quaternion_integrate(t, q0, w0)
    Qm = convert_to_mrp(Q)
    
    p0 = np.array([0, 0, 0])
    M = mrp_integrate(t, p0, w0)

    plt.figure()

    for i in range(3):
        plt.subplot(3, 1, i + 1)
        plt.plot(t, Qm[:, i])
        plt.plot(t, M[:, i + 3])

    plt.show()