import numpy as np

class Control:
    
    def __init__(self, J):
        self.J = J
        # Throws if J is not invertible
        self.Jinv = np.linalg.inv(J)
    
    def kinematic(self, x, w):
        """Kinematic equation, must be overridden in the derived classes.
        
        x = rotation parametrization
        w = angular velocity"""
        
        return np.zeros_like(x)

    def regularize(self, x):
        pass

    def evaluate(self, x, w, u):
        """Dynamic equation
        
        x = rotation parametrization
        w = angular velocity
        u = external torque"""

        xdot = self.kinematic(x, w)

        Jwdot = -np.cross(w, self.J @ w) + u
        wdot = self.Jinv @ Jwdot

        return xdot, wdot
