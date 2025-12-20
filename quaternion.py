import numpy as np

def dot(q1, q2):
    return np.array([
        q1[3] * q2[0] + q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1],
        q1[3] * q2[1] + q1[1] * q2[3] + q1[2] * q2[0] - q1[0] * q2[2],
        q1[3] * q2[2] + q1[2] * q2[3] + q1[0] * q2[1] - q1[1] * q2[0],
        q1[3] * q2[3] - q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2]
        ])
        
def cross(q1, q2):
    return np.array([
        q1[3] * q2[0] + q1[0] * q2[3] - q1[1] * q2[2] + q1[2] * q2[1],
        q1[3] * q2[1] + q1[1] * q2[3] - q1[2] * q2[0] + q1[0] * q2[2],
        q1[3] * q2[2] + q1[2] * q2[3] - q1[0] * q2[1] + q1[1] * q2[0],
        q1[3] * q2[3] - q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2]
        ])

def omega(x):
    return np.array([
        [    0,  x[2], -x[1], x[0]],
        [-x[2],     0,  x[0], x[1]],
        [ x[1], -x[0],     0, x[2]],
        [-x[0], -x[1], -x[2],    0]
        ])
        
def xi(q):
    return np.array([
        [ q[3], -q[2],  q[1]],
        [ q[2],  q[3], -q[0]],
        [-q[1],  q[0],  q[3]],
        [-q[0], -q[1], -q[2]]
        ])

def as_mrp(q):
    if q[3] >= 0:
        mrp = q[0:3] / (1 + q[3])
    else:
        mrp = -q[0:3] / (1 - q[3])
    
    return mrp

def control(x, t, u, J):
    """Quaternion control law.
    
    x = [q, w], with q = quaternion and w angular velocity
    t = time
    u = external torque
    J = moment of inertia"""
    
    dx = np.zeros_like(x)
    
    q = x[0:4]
    w = x[4:7]
    
    # Kinematic equation
    dx[0:4] = 0.5 * xi(q) @ w
    
    # Dynamic equation
    Jwdot = -np.cross(w, J @ w) + u
    dx[4:7] = np.linalg.solve(J, Jwdot)

    return dx


if __name__ == "__main__":
    print(omega([1, 2, 3]))