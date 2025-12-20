import numpy as np

def control(x, t, u, J):
    """MRP control law.
    
    x = [p, w], with p = MRP and w angular velocity
    t = time
    u = external torque
    J = moment of inertia"""
    
    dx = np.zeros_like(x)
    
    p = x[0:3]
    w = x[3:6]
    
    # Kinematic equation
    dx[0:3] = 0.25 * ((1 - np.dot(p, p)) * w + 2 * np.cross(p, w) + 2 * np.dot(p, w) * p)
    
    # Dynamic equation
    Jwdot = -np.cross(w, J @ w) + u
    
    # NOTE: in most cases J is constant in body frame, and it would be
    # better to invert it in the beginning.
    dx[3:6] = np.linalg.solve(J, Jwdot)

    return dx


if __name__ == "__main__":
    pass