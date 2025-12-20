import numpy as np

def integrate(F, u, x0, t, regularize = None):
    """Integrate dx/dt = F
    
    F = F(x, t, u) control law
    u = u(x, t) external torque
    x0 initial state at t[0]
    t = time series
    regularize: optional function for regularizing x
    
    Returns x(t) for all time steps"""
    
    d = x0.size
    N = t.size
    y = np.zeros([N, d])

    y[0, :] = x0

    for i in range(1, N):
        yn = y[i - 1, :]
        tn = t[i - 1]

        # Momentum evaluated at tn, the current state.
        # Assume it can be treated as a constant for the whole time step.
        L = u(yn, tn)

        h = t[i] - tn

        k1 = F(yn, tn, L)
        k2 = F(yn + h * k1 / 2, tn + h / 2, L)
        k3 = F(yn + h * k2 / 2, tn + h / 2, L)
        k4 = F(yn + h * k3, tn + h, L)

        yf = yn + 1/6 * (k1 + 2 * k2 + 2 * k3 + k4) * h

        if regularize:
            yf = regularize(yf)

        y[i, :] = yf

    return y


if __name__ == "__main__":
    pass