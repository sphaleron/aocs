import numpy as np
import eom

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
    # TODO cleanup and comment
    if q[3] >= 0:
        mrp = q[0:3] / (1 + q[3])
    else:
        mrp = -q[0:3] / (1 - q[3])
    
    return mrp

class EOM(eom.EOM):
    def kinematic(self, x):
        """Kinematic equation of motion.
        
        x = [w, q] rotation parametrization with quaternions"""
        w = x[0:3]
        q = x[3:]
        
        xdot = np.zeros(7)
        xdot[3:] = 1/2 * xi(q) @ w
        return xdot
    
    def regularize(self, x):
        """Normalize quaternion to unity."""
        q = x[3:]
        x[3:] = q / np.linalg.norm(q)


if __name__ == "__main__":
    pass