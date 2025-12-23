import numpy as np

class EOM:
    """Equations of motion base class.
    
    Rotation parametrization should be describing the (passive) rotation
    from inertial to body frame, and be expressed in body frame."""
    
    def __init__(self, J):
        """Constructor for the EOM object.
        
        J = moment of inertia tensor about center of mass, in body frame"""
        
        self.J = J
        # Precompute the inverse
        self.Jinv = np.linalg.inv(J)
    
    def kinematic(self, x):
        # Kinematic equation, must be overridden in the derived classes.
        # Returns an array sized as x, with the kinematic derivatives filled
        return np.zeros_like(x)

    def regularize(self, x):
        """Normalize the state after an integration time step."""
        pass

    def evaluate(self, x, L):
        """Dynamic equation of motion.
        
        x = rotation parametrization (starting with angular velocity)
        L = sum of external torques in body frame"""
        
        xdot = self.kinematic(x)

        w = x[0:3]

        Jwdot = -np.cross(w, self.J @ w) + L
        xdot[0:3] = self.Jinv @ Jwdot

        return xdot
