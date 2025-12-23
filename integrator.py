import numpy as np

def integrate(E, C, P, R, x0, t):
    """Integrate dx/dt = F
    
    E = E(x, L) equation of motion
    C = C(x, t) control 
    P = P(x, t) perturbations
    R = regularization function
    x0 = initial state at t[0]
    t = time series
    
    Returns x(t) for all time steps"""
    
    d = x0.size
    N = t.size
    y = np.zeros([N, d])

    y[0, :] = x0

    for i in range(1, N):
        yn = y[i - 1, :]
        tn = t[i - 1]

        # Torques evaluated at tn, the current state.
        # Treated as a constant for the whole time step.
        L = C(yn, tn) + P(yn, tn)

        # Time step length
        h = t[i] - tn

        k1 = E(yn, L)
        k2 = E(yn + h * k1 / 2, L)
        k3 = E(yn + h * k2 / 2, L)
        k4 = E(yn + h * k3, L)

        yf = yn + 1/6 * (k1 + 2 * k2 + 2 * k3 + k4) * h

        # Regularize the result
        R(yf)

        y[i, :] = yf

    return y


if __name__ == "__main__":
    pass