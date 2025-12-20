import numpy as np

def integrate(C, u, x0, w0, t):
    """Integrate dx/dt = F
    
    C = control object
    u = u(x, w, t) external torque
    x0 = initial state at t[0]
    w0 = initial angular velocity 
    t = time series
    
    Returns x(t) and w(t) for all time steps"""
    
    d = x0.size
    N = t.size
    y = np.zeros([N, d])
    w = np.zeros([N, 3])

    y[0, :] = x0
    w[0, :] = w0

    for i in range(1, N):
        yn = y[i - 1, :]
        wn = w[i - 1, :]
        tn = t[i - 1]

        # Torques evaluated at tn, the current state.
        # Assume it can be treated as a constant for the whole time step.
        L = u(yn, wn, tn)

        # Time step length
        h = t[i] - tn

        kx1, kw1 = C.evaluate(yn, wn, L)
        kx2, kw2 = C.evaluate(yn + h * kx1 / 2, wn + h * kw1 / 2, L)
        kx3, kw3 = C.evaluate(yn + h * kx2 / 2, wn + h * kw2 / 2, L)
        kx4, kw4 = C.evaluate(yn + h * kx3, wn + h * kw3, L)

        yf = yn + 1/6 * (kx1 + 2 * kx2 + 2 * kx3 + kx4) * h
        wf = wn + 1/6 * (kw1 + 2 * kw2 + 2 * kw3 + kw4) * h

        C.regularize(yf)

        y[i, :] = yf
        w[i, :] = wf

    return y, w


if __name__ == "__main__":
    pass